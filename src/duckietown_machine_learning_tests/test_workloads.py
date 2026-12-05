"""Test shared training and checkpoint execution with batched Gym."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from threading import Barrier
from typing import TYPE_CHECKING
from unittest.mock import Mock, call, patch

import numpy as np
import pytest
import torch
from torch import nn
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer

from duckietown_machine_learning.reinforcement_learning.ddpg import DDPG
from duckietown_machine_learning.workloads import _learning, _matrix_learning
from duckietown_machine_learning.workloads.__main__ import main
from duckietown_machine_learning.workloads._duckiematrix import (
    _EngineGroup,
    _Step,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _frames(*levels: int) -> NDArray[np.uint8]:
    pixels = np.array(levels, dtype=np.uint8)
    frames = pixels.reshape(-1, 1, 1, 1)
    return np.repeat(frames, 3, axis=3)


def _synchronized_engine_step(
    actions: NDArray[np.float32],
    *,
    barrier: Barrier,
) -> tuple[
    NDArray[np.uint8],
    NDArray[np.float32],
    NDArray[np.bool_],
    NDArray[np.bool_],
    dict[str, NDArray[np.bool_]],
]:
    barrier.wait()
    replica_count = len(actions)
    inactive = np.zeros(replica_count, dtype=np.bool_)
    return (
        np.zeros((replica_count, 1, 1, 3), dtype=np.uint8),
        actions[:, 0],
        inactive,
        inactive,
        {"reset_mask": actions[:, 0] < 0},
    )


def test_mixed_engine_sizes_keep_order_and_step_concurrently() -> None:
    """Keep replica rows in Engine order across reset and step."""
    first_engine, second_engine = Mock(num_envs=2), Mock(num_envs=1)
    first_engine.reset.return_value = (_frames(10, 20), {})
    second_engine.reset.return_value = (_frames(30), {})
    barrier = Barrier(2, timeout=5)
    synchronized_step = partial(
        _synchronized_engine_step,
        barrier=barrier,
    )
    first_engine.step.side_effect = second_engine.step.side_effect = (
        synchronized_step
    )
    pose_choices = [{"x": 0.88, "y": 0.177, "yaw": 0.0}]
    actions = np.array([[0.5, 1], [0.25, 0], [-0.25, 0]], dtype=np.float32)
    with ThreadPoolExecutor(max_workers=2) as workers:
        environments = _EngineGroup((first_engine, second_engine), workers)
        initial_observations = environments.reset(7, pose_choices)
        result = environments.step(actions)
    np.testing.assert_array_equal(
        initial_observations[:, 0, 0, 0],
        [10, 20, 30],
    )
    for engine in (first_engine, second_engine):
        engine.reset.assert_called_once_with(
            seed=7,
            options={"pose_choices": pose_choices},
        )
    np.testing.assert_array_equal(
        first_engine.step.call_args.args[0],
        actions[:2],
    )
    np.testing.assert_array_equal(
        second_engine.step.call_args.args[0],
        actions[2:],
    )
    np.testing.assert_array_equal(result.rewards, [0.5, 0.25, -0.25])
    np.testing.assert_array_equal(result.reset_mask, [False, False, True])


def test_collect_keeps_terminal_frames_and_excludes_reset_rows() -> None:
    """Preserve final frames and flags without storing reset rows."""
    environments = Mock(replica_count=2)
    environments.reset.return_value = _frames(10, 20)
    frames = _frames(11, 21)
    rewards = np.array([1, 2], dtype=np.float32)
    terminated = np.array([True, False])
    truncated = np.array([False, False])
    reset_mask = np.array([False, False])
    first_step = _Step(frames, rewards, terminated, truncated, reset_mask)
    frames = _frames(12, 22)
    rewards = np.array([0, 3], dtype=np.float32)
    terminated = np.array([False, False])
    truncated = np.array([False, True])
    reset_mask = np.array([True, False])
    second_step = _Step(frames, rewards, terminated, truncated, reset_mask)
    environments.step.side_effect = [first_step, second_step]
    learner = Mock(spec=DDPG)
    learner.act.return_value = torch.zeros(2, 2)
    storage = LazyTensorStorage(3)
    buffer = TensorDictReplayBuffer(storage=storage, batch_size=4)
    replay = Mock(wraps=buffer)
    task = _matrix_learning._MatrixTask(environments, [], ())  # noqa: SLF001
    with patch.object(
        _learning,
        "TensorDictReplayBuffer",
        return_value=replay,
    ):
        counts = _learning._train(task, learner, 3, 7)  # noqa: SLF001
    if (counts.transitions, counts.updates) != (3, 2):
        pytest.fail("Expected three action transitions and two updates.")
    batch = torch.cat(
        [write.args[0] for write in replay.extend.call_args_list],
    )
    pixels = batch["observations"][:, 0].mul(255)
    pixels = pixels.round()
    levels = pixels.tolist()
    next_pixels = batch["next_observations"][:, 0].mul(255)
    next_pixels = next_pixels.round()
    next_levels = next_pixels.tolist()
    reward_rows = batch["rewards"].tolist()
    terminated_rows = batch["terminated"].tolist()
    truncated_rows = batch["truncated"].tolist()
    transitions = zip(
        levels,
        next_levels,
        reward_rows,
        terminated_rows,
        truncated_rows,
        strict=True,
    )
    rows = list(transitions)
    if rows != [
        (10, 11, 1, True, False),
        (20, 21, 2, False, False),
        (21, 22, 3, False, True),
    ]:
        pytest.fail(f"Wrong replay transitions: {rows}")


def _one_step_engine(*levels: int) -> Mock:
    replica_count = len(levels)
    environment = Mock(replica_count=replica_count)
    environment.reset.return_value = _frames(*levels)
    inactive = np.zeros(replica_count, dtype=np.bool_)
    frames = _frames(*levels)
    rewards = np.ones(replica_count, dtype=np.float32)
    truncated = np.ones(replica_count, dtype=np.bool_)
    environment.step.return_value = _Step(
        frames,
        rewards,
        inactive,
        truncated,
        inactive,
    )
    return environment


def _invoke_workload(*arguments: str) -> None:
    with patch.object(
        sys,
        "argv",
        ["workloads", *arguments, "--device", "cpu"],
    ):
        main()


@pytest.mark.parametrize("algorithm", ["ddpg", "td3"])
def test_matrix_train_execute_share_checkpoint(
    tmp_path: Path,
    algorithm: str,
) -> None:
    """Train with two replicas and execute the saved policy with one."""
    training = _one_step_engine(10, 20)
    execution = _one_step_engine(30)
    path = tmp_path / ".duckietown" / "ml" / "runs" / "lane.pt"
    training_context = nullcontext(training)
    execution_context = nullcontext(execution)
    with (
        patch.object(Path, "home", return_value=tmp_path),
        patch.object(
            _matrix_learning,
            "_environments",
            side_effect=[training_context, execution_context],
        ) as connect,
    ):
        _invoke_workload("train", algorithm, "--run", "lane", "--steps", "2")
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if (
            checkpoint["format"] != "duckiematrix-learner-v1"
            or checkpoint["algorithm"] != algorithm
        ):
            pytest.fail(f"{algorithm} did not save a shared lane checkpoint.")
        _invoke_workload(
            "execute",
            algorithm,
            "--run",
            "lane",
            "--steps",
            "1",
            "--port",
            "8501",
        )
    training_call = call([7501], 128)
    execution_call = call([8501], 1)
    connect.assert_has_calls([training_call, execution_call])
    execution.step.assert_called_once()
    np.testing.assert_equal(execution.step.call_args.args[0].shape, (1, 2))


def _legacy_network(input_size: int, output_size: int) -> nn.Sequential:
    input_layer = nn.Linear(input_size, 64)
    input_activation = nn.ReLU()
    hidden_layer = nn.Linear(64, 64)
    hidden_activation = nn.ReLU()
    output_layer = nn.Linear(64, output_size)
    return nn.Sequential(
        input_layer,
        input_activation,
        hidden_layer,
        hidden_activation,
        output_layer,
    )


def test_execute_preserves_legacy_ddpg_actions(tmp_path: Path) -> None:
    """Load prior ReLU weights without changing their wheel commands."""
    actor = _legacy_network(192, 2)
    with torch.no_grad():
        for layer in actor:
            if isinstance(layer, nn.Linear):
                layer.weight.fill_(1 / layer.in_features)
                layer.bias.fill_(0.25)
    critic_network = _legacy_network(194, 1)
    critic = _learning._Critic(critic_network)  # noqa: SLF001
    learner = DDPG(actor, critic, 2)
    directory = tmp_path / ".duckietown" / "ml" / "runs"
    directory.mkdir(parents=True)
    state = learner.state_dict()
    torch.save(
        {"format": "duckiematrix-ddpg-v1", "learner": state},
        directory / "lane.pt",
    )
    execution = _one_step_engine(128)
    execution_context = nullcontext(execution)
    with (
        patch.object(Path, "home", return_value=tmp_path),
        patch.object(
            _matrix_learning,
            "_environments",
            return_value=execution_context,
        ) as connect,
    ):
        with pytest.raises(SystemExit, match="does not match recipe"):
            _invoke_workload("execute", "td3", "--run", "lane")
        connect.assert_not_called()
        _invoke_workload("execute", "ddpg", "--run", "lane", "--steps", "1")
    observations = torch.full((1, 192), 128 / 255)
    expected_actions = learner.act(observations)
    expected = expected_actions.numpy()
    np.testing.assert_allclose(execution.step.call_args.args[0], expected)
