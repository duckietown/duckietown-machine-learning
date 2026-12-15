"""Test Q-value updates and Duckiematrix transition handling."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest

from duckietown_machine_learning.reinforcement_learning.q_learning import (
    TabularQLearning,
)
from duckietown_machine_learning.workloads._duckiematrix import _Step
from duckietown_machine_learning.workloads.tabular_lane import (
    _evaluate,
    _load,
    _record,
    _save,
    _train,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(("terminated", "expected"), [(False, 4), (True, 1)])
def test_update_applies_discount_except_on_termination(
    *,
    terminated: bool,
    expected: float,
) -> None:
    """Bootstrap at time limits, but not at termination."""
    learner = TabularQLearning(2, 2, learning_rate=0.5, gamma=0.75)
    learner.update(1, 0, reward=16, next_state=1, terminated=True)
    learner.update(0, 1, reward=2, next_state=1, terminated=terminated)
    if learner.action_values(0) != (0, expected) or learner.act(0) != 1:
        pytest.fail("The update did not assign the expected Q-value.")


def test_exploration_is_seeded_and_does_not_change_q_values() -> None:
    """Random actions are reproducible without mutating the policy."""
    first, second = (TabularQLearning(1, 3, seed=7) for _ in range(2))
    actions = [first.act(0, epsilon=1) for _ in range(64)]
    if actions != [second.act(0, epsilon=1) for _ in actions]:
        pytest.fail("A shared seed did not reproduce exploration.")
    if set(actions) != {0, 1, 2} or first.action_values(0) != (0, 0, 0):
        pytest.fail("Exploration did not sample actions without learning.")


def test_resume_greedy_policy_without_overwriting(tmp_path: Path) -> None:
    """Reload a policy and reject attempts to replace the checkpoint."""
    learner = TabularQLearning(2, 2, learning_rate=1)
    learner.update(1, 1, reward=2, next_state=1, terminated=True)
    path = tmp_path / "policy.json"
    _save(path, learner)
    replacement = TabularQLearning(2, 2)
    with pytest.raises(FileExistsError):
        _save(path, replacement)
    _load(path, replacement)
    if replacement.act(1) != 1:
        pytest.fail("The restored policy chose a different action.")
    with pytest.raises(ValueError, match="finite and match"):
        replacement.load_state_dict({"values": [[0, 0], [0, float("nan")]]})
    if replacement.action_values(1) != (0, 2):
        pytest.fail("An invalid restore changed the Q-table.")


def _step(
    reward: float,
    *,
    terminated: bool = False,
    truncated: bool = False,
    reset: bool = False,
) -> _Step:
    return _Step(
        np.empty((1, 0, 0, 3), dtype=np.uint8),
        np.array([reward], dtype=np.float32),
        np.array([terminated]),
        np.array([truncated]),
        np.array([reset]),
    )


def test_matrix_recipe_uses_final_telemetry_and_skips_autoreset() -> None:
    """Update time-limited and terminal steps, but not autoresets."""
    centered = (np.array([[0, 0]], dtype=np.float32), np.array([True]))
    turned = (np.array([[0.08, 0.2]], dtype=np.float32), np.array([True]))
    missing = (np.array([[0, 0]], dtype=np.float32), np.array([False]))
    environments = Mock()
    environments.lane_errors.side_effect = [
        centered,
        turned,
        centered,
        missing,
    ]
    environments.step.side_effect = [
        _step(3, truncated=True),
        _step(99, reset=True),
        _step(-5, terminated=True),
    ]
    learner = Mock(spec=TabularQLearning)
    learner.act.return_value = 1

    expected_updates = 2
    if _train(environments, learner, expected_updates) != expected_updates:
        pytest.fail("A reset-only step counted as an action transition.")
    truncated, terminated = learner.update.call_args_list
    expected_states = 3
    if (
        truncated.args[:3] != (terminated.args[0], 1, 3)
        or len({truncated.args[0], truncated.args[3], terminated.args[3]})
        != expected_states
        or truncated.kwargs != {"terminated": False}
        or terminated.args[1:3] != (1, -5)
        or terminated.kwargs != {"terminated": True}
    ):
        pytest.fail("Incorrect states or flags for a real transition.")


def test_recording_pairs_pre_step_inputs_with_outcomes(tmp_path: Path) -> None:
    """Keep telemetry and frames aligned with each requested action."""
    frame = np.array([[[[255, 0, 0]]]], dtype=np.uint8)
    following = np.array([[[[0, 255, 0]]]], dtype=np.uint8)
    environments = Mock(replica_count=1)
    environments.environment_labels.return_value = [
        {"name": "bot", "port": 7501, "environment": 0},
    ]
    environments.lane_errors.side_effect = [
        (np.array([[0, 0]], dtype=np.float32), np.array([True])),
        (np.array([[0, 0]], dtype=np.float32), np.array([False])),
    ]
    reward, final_reward = 3, -5
    environments.step.side_effect = [
        replace(_step(reward), observations=following),
        _step(final_reward, terminated=True),
    ]
    learner = TabularQLearning(100, 5, learning_rate=1)
    centered, unvisited, missing = 49, 0, 99
    learner.update(centered, 1, reward=3, next_state=centered, terminated=True)
    unvisited_reward = -2
    learner.update(
        unvisited, 4, reward=unvisited_reward, next_state=missing,
        terminated=True,
    )

    path = tmp_path / "lane.zip"
    with _record(path, environments, 7501, learner) as recording:
        _evaluate(environments, learner, frame, recording)

    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        first = json.loads(archive.read("samples/000000.json"))
        second = json.loads(archive.read("samples/000001.json"))
    if manifest["steps"] != [
        {"step": sample["step"], "time_s": sample["time_s"]}
        for sample in (first, second)
    ]:
        pytest.fail("The archive index does not match the recorded samples.")
    if (
        base64.b64decode(first["frame"]["rgb"]) != frame.tobytes()
        or base64.b64decode(second["frame"]["rgb"]) != following.tobytes()
        or first["features"] != [0, 0]
        or second["features"] != [None, None]
    ):
        pytest.fail("The recording did not retain the pre-step observation.")
    requested_wheels = environments.step.call_args_list[0].args[0][0]
    if (
        first["action"] != 1
        or first["action_values"] != [0, 3, 0, 0, 0]
        or first["wheel_requests"] != requested_wheels.tolist()
        or first["outcome"]["reward"] != reward
        or second["outcome"]["episode_return"] != reward + final_reward
        or not second["outcome"]["terminated"]
    ):
        pytest.fail("The recording did not retain the action and outcome.")
    table = manifest["session"]["policy_table"]
    if (
        first["table_state"] != centered
        or second["table_state"] != missing
        or table["values"] != learner.state_dict()["values"]
        or table["values"][unvisited][4] != unvisited_reward
        or table["values"][centered] != first["action_values"]
        or table["model_revision"] != first["model_revision"]
    ):
        pytest.fail("The recording did not retain the policy and row lookup.")
