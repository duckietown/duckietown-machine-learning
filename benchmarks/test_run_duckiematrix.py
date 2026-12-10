# Copyright (c) 2026 Duckietown contributors

# ruff: noqa: INP001, SLF001
"""Test simulator scoring and coverage without an Engine."""

from __future__ import annotations

import json
import sys
from math import pi
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import numpy as np
import pytest
import run_duckiematrix as publisher

from duckietown_machine_learning.workloads import (
    _matrix_benchmark as benchmark,
)
from duckietown_machine_learning.workloads.__main__ import main as workload

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _lane_point(
    position: NDArray[np.float64],
    _: float,
    /,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return np.array([position[0], 0.0, 0.0]), np.array([1.0, 0.0, 0.0])


def _pose_array(*points: tuple[float, float]) -> NDArray[np.float64]:
    return np.array([(x, y, 0.0, 1.0, 0.0, 0.0, 0.0) for x, y in points])


def test_scores_only_first_episode_and_signed_in_lane_motion() -> None:
    """Exclude reset frames and motion after departure from progress."""
    first = benchmark._Start("forward", (0.0, 0.0, 0.0), (1, 0))
    second = benchmark._Start("reverse", (0.3, 0.0, 0.0), (1, 0))
    lane = Mock()
    lane.closest_curve_point.side_effect = _lane_point
    lane.get_grid_coords.return_value = (0, 0)
    environment = Mock(num_envs=2, _lanes=(lane, lane))
    frames = np.zeros((2, 1, 1, 3), dtype=np.uint8)
    environment.reset.return_value = (
        frames,
        {"pose": _pose_array((0.0, 0.0), (0.3, 0.0))},
    )
    rewards = np.zeros(2, dtype=np.float32)
    inactive = np.array([False, False])
    first_slot = np.array([True, False])
    second_slot = np.array([False, True])
    environment.step.side_effect = [
        (
            frames,
            rewards,
            inactive,
            inactive,
            {
                "pose": _pose_array((0.03, 0.0), (0.28, 0.0)),
                "reset_mask": inactive,
            },
        ),
        (
            frames,
            rewards,
            first_slot,
            inactive,
            {
                "pose": _pose_array((0.35, 0.25), (0.32, 0.12)),
                "reset_mask": inactive,
            },
        ),
        (
            frames,
            rewards,
            inactive,
            second_slot,
            {
                "pose": _pose_array((10.0, 10.0), (0.42, 0.0)),
                "reset_mask": first_slot,
            },
        ),
    ]
    policy = Mock(side_effect=benchmark._straight)
    with (
        patch.object(benchmark, "_check_engine"),
        patch.object(benchmark, "_STARTS", (first, second)),
        patch.object(benchmark, "_HORIZON", 3),
    ):
        episodes = benchmark._evaluate(environment, policy)
    environment.reset.assert_called_once_with(
        seed=17,
        options={
            "poses": [
                {"x": 0.0, "y": 0.0, "yaw": 0.0},
                {"x": 0.3, "y": 0.0, "yaw": 0.0},
            ],
        },
    )
    boundaries = [
        (ep["steps"], ep["departure_tick"], ep["off_road"]) for ep in episodes
    ]
    if boundaries != [(2, 2, True), (3, 2, False)]:
        pytest.fail(f"Wrong evaluation boundaries: {boundaries}")
    np.testing.assert_allclose(
        [ep["signed_progress_m"] for ep in episodes],
        [0.03, -0.02],
    )
    np.testing.assert_allclose(
        [ep["mean_lateral_error_m"] for ep in episodes],
        [0, 0.03],
    )
    commands = environment.step.call_args.args[0]
    np.testing.assert_allclose(commands, [[0.0, 0.0], [0.55, 0.55]])


def test_corner_exit_needs_the_outgoing_straight_and_reference_turn() -> None:
    """Require the correct tile and turn before counting an exit."""
    start = benchmark._Start("corner", (0.0, 0.0, 0.0), (1, 1))
    point = np.zeros(3)
    east = np.array([1.0, 0.0, 0.0])
    north = np.array([0.0, 0.0, 1.0])
    lane = Mock()
    lane.closest_curve_point.side_effect = [
        (point, east),
        (point, north),
        (point, east),
        (point, north),
    ]
    lane.get_grid_coords.side_effect = [
        (1, 0),
        start.exit_tile,
        start.exit_tile,
    ]
    episode = benchmark._LaneEpisode.begin(start, lane, point)
    for expected_exit in (None, None, 3):
        episode.observe(point, off_road=False)
        metrics = episode.metrics()
        if metrics["corner_exit_tick"] != expected_exit:
            pytest.fail(f"Wrong corner exit: {metrics}")
    queries = lane.closest_curve_point.call_args_list
    np.testing.assert_allclose(
        [query.args[1] for query in queries],
        [0, 0, -pi / 2, 0],
    )


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("learner", "contain every registered learner"),
        ("start", "exactly one episode per fixed start"),
        ("labels", "invalid training counts"),
    ],
)
def test_report_rejects_incomplete_or_unmatched_results(
    defect: str,
    message: str,
) -> None:
    """Require registry and start coverage before publishing."""
    snapshot_text = publisher._SNAPSHOT.read_text(encoding="utf-8")
    snapshot: benchmark.LaneBenchmark = json.loads(snapshot_text)
    learners = snapshot["learners"]
    name = next(iter(learners))
    if defect == "learner":
        del learners[name]
    elif defect == "start":
        episodes = learners[name]["episodes"]
        episodes[-1] = episodes[0]
    else:
        learners[name]["expert_labels"] += 1
    with pytest.raises(ValueError, match=message):
        benchmark.render_lane_benchmark(snapshot)


def test_workload_measures_the_default_engine_without_build_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Return complete JSON without Docker or version arguments."""
    snapshot_text = publisher._SNAPSHOT.read_text(encoding="utf-8")
    snapshot: benchmark.LaneBenchmark = json.loads(snapshot_text)
    snapshot["engine_image"] = snapshot["renderer_build"] = None
    with (
        patch.object(
            sys,
            "argv",
            ["workloads", "benchmark", "--duckiematrix", "--output", "-"],
        ),
        patch.object(
            benchmark,
            "measure_lane_benchmark",
            return_value=snapshot,
        ) as measure,
    ):
        workload()
    measure.assert_called_once_with(7501)
    if json.loads(capsys.readouterr().out) != snapshot:
        pytest.fail("The workload did not emit the complete lane snapshot.")
