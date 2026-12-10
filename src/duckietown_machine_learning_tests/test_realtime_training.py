# Copyright (c) 2026 Duckietown contributors

"""Check lane collection and checkpoints from acknowledged exchanges."""

from __future__ import annotations

import sys
from itertools import pairwise
from threading import Condition
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from duckietown_machine_learning.reinforcement_learning._on_policy import (
    _policy_distribution,
)
from duckietown_machine_learning.workloads import _ALGORITHMS, _matrix_learning
from duckietown_machine_learning.workloads.__main__ import main

if TYPE_CHECKING:
    from pathlib import Path

    from tensordict import TensorDict
    from torch import Tensor

    from duckietown_machine_learning.reinforcement_learning.a2c import A2C

pytest.importorskip("duckietown.sdk.robots.duckiebot.realtime")

from duckietown.sdk.utils.jpeg import JPEG

from duckietown_machine_learning.workloads import (
    _realtime_training,
)

_ENTITY = "map_0/vehicle_0"


class _Engine:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.calculator = Mock()
        self.calculator.closest_curve_point.return_value = (
            np.array([0.0, 0.0, 0.2]),
            np.array([1.0, 0.0, 0.0]),
        )
        self.calculator.get_lane_pos2.return_value = Mock(
            dist=0.0,
            angle_rad=0.0,
        )
        self.bad_reply: dict[str, object] = {}
        self.close_fault: str | None = None
        self.condition = Condition()
        self.generation = 0
        self.capture_time = 0.0
        self.repeat_images = True
        self.selected: dict | None = None
        self.x = 0.9
        self.jpeg = JPEG.encode(
            np.full((16, 16, 3), 40, dtype=np.uint8),
        )

    def request(self, data: dict) -> dict:
        with self.condition:
            self.calls.append(data)
            self.condition.notify_all()
        operation = data["operation"]
        if operation == "close":
            return {**data, "fault": self.close_fault}
        measured_at = float(len(self.calls))
        if operation == "reset":
            self.generation += 1
            self.capture_time = measured_at
            pose = data["pose"]
            self.x = pose[0] if pose is not None else 0.9
            self.selected = None
        elif operation == "observe" and not self.repeat_images:
            self.capture_time = measured_at
            self.jpeg = JPEG.encode(
                np.full((16, 16, 3), len(self.calls) % 256, dtype=np.uint8),
            )
        reply = {
            **data,
            "frame": "map_0",
            "measured_at": measured_at,
        }
        if operation == "command":
            applied = self.selected
            if applied is not None:
                self.x += 0.04
            self.selected = {
                "sequence": data["sequence"],
                "started_at": measured_at,
                "pwm": list(data["pwm"]),
                "seconds": 0.5,
            }
            return {
                **reply,
                "pose": [self.x, 0.2, 0.0, 0.0],
                "applied": applied,
                **self.bad_reply,
            }
        return {
            **reply,
            "pose": [self.x, 0.2, 0.0, 0.0],
            "jpeg": self.jpeg,
            "camera_session": self.generation,
            "capture_time": self.capture_time,
            "received_at": self.capture_time + 0.01,
        }

    def commands(self) -> list[dict]:
        return [item for item in self.calls if item["operation"] == "command"]


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Engine:
    """Train locally with deterministic, independently timed replies."""
    server = _Engine()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        _realtime_training.RealtimeDuckiebot,
        "_request",
        lambda _, data: server.request(data),
    )
    monkeypatch.setattr(
        _realtime_training.RealtimeDuckiebot, "map_layers", Mock(),
    )
    monkeypatch.setattr(_realtime_training, "MapInterpreter", Mock())
    monkeypatch.setattr(
        _realtime_training,
        "LanePositionCalculator",
        Mock(return_value=server.calculator),
    )
    monkeypatch.setattr(_realtime_training, "_CONTROL_PERIOD_S", 0.01)
    return server


def _train(algorithm: str, *args: str) -> None:
    if _ALGORITHMS[algorithm].needs_expert:
        args += ("--expert", "lane")
    with patch.object(
        sys,
        "argv",
        [
            "workloads",
            "train",
            algorithm,
            "--run",
            "realtime",
            "--steps",
            "3",
            "--realtime",
            _ENTITY,
            "--seed",
            "5",
            "--reset-pose",
            "1",
            "0.2",
            "0",
            *args,
        ],
    ):
        main()


@pytest.mark.parametrize("algorithm", tuple(_ALGORITHMS))
def test_realtime_training_saves_portable_checkpoint(
    algorithm: str,
    engine: _Engine,
) -> None:
    """Train and reload the same portable format for all learners."""
    _train(
        algorithm,
        "--forward-only",
        "0.1",
        "1",
        "--wheel-calibration",
        "0.1",
        "0.3",
        "0.4",
    )
    path = _matrix_learning._checkpoint("realtime")  # noqa: SLF001
    checkpoint = _matrix_learning._load_learner(  # noqa: SLF001
        path,
        "cpu",
        algorithm=algorithm,
        forward_only=True,
    )
    if checkpoint.limits is None:
        pytest.fail(f"{algorithm} lost the saved forward-only limits")
    np.testing.assert_equal(engine.calls[0]["pose"], (1, 0.2, 0))
    np.testing.assert_equal(engine.calls[-1]["operation"], "close")
    minimum_commands = 4
    if len(engine.commands()) < minimum_commands:
        pytest.fail("Expected a command boundary after each training action.")


def test_realtime_reward_uses_measured_time_and_excludes_reset(
    engine: _Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm the terminal interval and exclude the reset."""
    on_lane = engine.calculator.closest_curve_point.return_value

    def geometry(xyz: np.ndarray, _heading: float) -> tuple:
        return (None, None) if np.isclose(xyz[0], 1.08) else on_lane

    engine.calculator.closest_curve_point.side_effect = geometry
    fit = Mock(return_value=1)
    monkeypatch.setattr(_realtime_training, "_fit_rollout", fit)
    _train("a2c")
    _, rows, _, _ = fit.call_args.args
    torch.testing.assert_close(
        torch.cat([row["rewards"] for row in rows]),
        torch.tensor([0.08, -10.0, 0.08]),
    )
    torch.testing.assert_close(
        torch.cat([row["terminated"] for row in rows]),
        torch.tensor([False, True, False]),
    )
    if not all(row["valid"].item() for row in rows) or engine.generation == 1:
        pytest.fail(
            "The reset did not start a new episode between transitions.",
        )


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"applied": None}, "did not confirm"),
        ({"measured_at": 0.0}, "invalid Realtime pose"),
    ],
)
def test_realtime_does_not_save_unconfirmed_transitions(
    replacement: dict[str, object],
    error: str,
    engine: _Engine,
) -> None:
    """Do not publish a checkpoint after ambiguous feedback."""
    engine.bad_reply = replacement
    with pytest.raises(SystemExit, match=error):
        _train("a2c")
    if _matrix_learning._checkpoint("realtime").exists():  # noqa: SLF001
        pytest.fail("Saved a checkpoint from unconfirmed transitions")
    np.testing.assert_equal(engine.calls[-1]["operation"], "close")


def test_realtime_does_not_save_when_close_reports_a_fault(
    engine: _Engine,
) -> None:
    """Fail even when every action has already produced feedback."""
    engine.close_fault = "Realtime training lease or exchange expired."
    with pytest.raises(SystemExit, match="lease or exchange expired"):
        _train("a2c")
    if _matrix_learning._checkpoint("realtime").exists():  # noqa: SLF001
        pytest.fail("Saved a checkpoint despite a failed training release")


def test_actor_keeps_nonzero_commands_while_optimizer_is_blocked(
    engine: _Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep moving with a blocked optimizer and a repeated image."""

    def slow_update(*_: object) -> int:
        with engine.condition:
            previous = len(engine.commands())
            if not engine.condition.wait_for(
                lambda: len(engine.commands()) >= previous + 3,
                timeout=2,
            ):
                pytest.fail("The optimizer blocked Realtime control.")
            commands = engine.commands()[previous : previous + 3]
        np.testing.assert_array_less(
            0, [command["pwm"] for command in commands],
        )
        np.testing.assert_equal(
            [command["capture_time"] for command in commands],
            [1.0] * 3,
        )
        return 1

    monkeypatch.setattr(_realtime_training, "_fit_demonstrations", slow_update)
    _train("bc")
    np.testing.assert_equal(engine.calls[-1]["operation"], "close")


def test_on_policy_rollouts_retain_behavior_scores(
    engine: _Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check scores and adjacent observations across two rollouts."""
    engine.repeat_images = False
    fit_rollout = _realtime_training._fit_rollout  # noqa: SLF001
    fitted = []

    @torch.no_grad()
    def verify(
        learner: A2C,
        rows: list[TensorDict],
        log_probabilities: list[Tensor],
        values: list[Tensor],
    ) -> None:
        for row, score, value in zip(
            rows, log_probabilities, values, strict=True,
        ):
            observations = row["observations"]
            distribution = _policy_distribution(
                learner._actor, observations,  # noqa: SLF001
            )
            torch.testing.assert_close(
                score, distribution.log_prob(row["actions"]),
            )
            torch.testing.assert_close(
                value, learner._critic(observations).squeeze(-1),  # noqa: SLF001
            )
        for previous, following in pairwise(rows):
            torch.testing.assert_close(
                previous["next_observations"], following["observations"],
            )

    def fit(
        learner: A2C,
        rows: list[TensorDict],
        log_probabilities: list[Tensor],
        values: list[Tensor],
    ) -> int:
        verify(learner, rows, log_probabilities, values)
        fitted.append(len(rows))
        return fit_rollout(learner, rows, log_probabilities, values)

    monkeypatch.setattr(_realtime_training, "_ROLLOUT_LENGTH", 2)
    monkeypatch.setattr(_realtime_training, "_fit_rollout", fit)
    _train("a2c", "--steps", "4")
    np.testing.assert_equal(fitted, [2, 2])
