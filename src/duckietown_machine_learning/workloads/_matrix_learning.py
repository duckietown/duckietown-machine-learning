"""Camera lane-following recipes for Duckiematrix Gym."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn.functional import adaptive_avg_pool2d

from ._duckiematrix import _environments
from ._learning import _evaluate, _make_learner, _Result, _TaskShape, _train

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray
    from torch import Tensor

    from ._duckiematrix import _EngineGroup
    from ._learning import _Learner

type _WheelActions = tuple[tuple[float, float], ...]

_EPISODE_STEPS = 128
_POOL_SIZE = 8
_CHANNELS = 3
_OBSERVATION_DIMENSION = _CHANNELS * _POOL_SIZE**2
_ACTION_DIMENSION = 2
_FORMAT = "duckiematrix-learner-v1"
_LEGACY_FORMAT = "duckiematrix-ddpg-v1"
_TASK = f"db21j-camera-rgb-pool-{_POOL_SIZE}"
_MIN_WHEEL_ACTIONS = 2


@dataclass(frozen=True, slots=True)
class _SimulationRun:
    algorithm: str
    device: str
    run: str
    ports: Sequence[int]
    steps: int
    seed: int
    pose_choices: Sequence[dict[str, float]]


def _wheel_table(value: object) -> _WheelActions:
    if not isinstance(value, (tuple, list)) or len(value) < _MIN_WHEEL_ACTIONS:
        message = "DQN requires at least two explicit --wheel-action pairs"
        raise ValueError(message)
    actions = []
    message = "Each wheel action must be a pair of finite values in [-1, 1]"
    for pair in value:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != _ACTION_DIMENSION
        ):
            raise ValueError(message)
        valid_wheels = (
            isinstance(wheel, (int, float))
            and math.isfinite(wheel)
            and -1 <= wheel <= 1
            for wheel in pair
        )
        if not all(valid_wheels):
            raise ValueError(message)
        left_wheel = float(pair[0])
        right_wheel = float(pair[1])
        actions.append((left_wheel, right_wheel))
    if len(set(actions)) != len(actions):
        message = "Wheel actions must be distinct"
        raise ValueError(message)
    return tuple(actions)


def _task_shape(wheel_actions: _WheelActions) -> _TaskShape:
    return _TaskShape(
        _OBSERVATION_DIMENSION,
        len(wheel_actions) if wheel_actions else _ACTION_DIMENSION,
        discrete=bool(wheel_actions),
    )


def _features(frames: NDArray[np.uint8]) -> Tensor:
    # Pool each RGB channel to a small, fixed feature grid.
    images = torch.from_numpy(frames)
    images = images.permute(0, 3, 1, 2)
    images = images.to(torch.float32)
    pooled_images = adaptive_avg_pool2d(images, (_POOL_SIZE, _POOL_SIZE))
    features = pooled_images.flatten(start_dim=1)
    return features.div_(255)


def _lane_expert(errors: Tensor, in_lane: Tensor) -> Tensor:
    lateral, heading = errors.unbind(-1)
    # Positive error is rightward; a faster right wheel turns left.
    correction = (2.5 * lateral + 0.6 * heading).clamp(-0.3, 0.3)
    actions = torch.stack((0.55 - correction, 0.55 + correction), dim=-1)
    # The reference expert stops when it cannot identify a lane.
    lane_mask = in_lane.unsqueeze(-1)
    return actions.masked_fill(~lane_mask, 0)


class _MatrixTask:
    def __init__(
        self,
        environments: _EngineGroup,
        pose_choices: Sequence[dict[str, float]],
        wheel_actions: _WheelActions,
    ) -> None:
        self._environments = environments
        self._poses = pose_choices
        self._wheel_actions = torch.tensor(wheel_actions, dtype=torch.float32)
        self.replica_count = environments.replica_count
        self.shape = _task_shape(wheel_actions)

    def reset(self, seed: int) -> Tensor:
        frames = self._environments.reset(seed, self._poses)
        return _features(frames)

    def step(
        self,
        actions: Tensor,
        *,
        inactive: Tensor | None = None,
    ) -> _Result:
        commands = (
            self._wheel_actions[actions] if self.shape.discrete else actions
        )
        if inactive is not None:
            inactive_mask = inactive.unsqueeze(-1)
            commands = commands.masked_fill(inactive_mask, 0)
        wheel_commands = commands.numpy()
        result = self._environments.step(wheel_commands)
        observations = _features(result.observations)
        rewards = torch.from_numpy(result.rewards)
        terminated = torch.from_numpy(result.terminated)
        truncated = torch.from_numpy(result.truncated)
        reset_mask = torch.from_numpy(result.reset_mask)
        return _Result(
            observations,
            rewards,
            terminated,
            truncated,
            reset_mask,
        )

    def expert_actions(self, _: Tensor, /) -> Tensor:
        errors, in_lane = self._environments.lane_errors()
        error_tensor = torch.from_numpy(errors)
        lane_mask = torch.from_numpy(in_lane)
        return _lane_expert(error_tensor, lane_mask)


def _checkpoint(run: str) -> Path:
    return Path.home() / ".duckietown" / "ml" / "runs" / f"{run}.pt"


def _write_checkpoint(path: Path, state: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_checkpoint = Path(directory) / "policy.pt"
        torch.save(state, temporary_checkpoint)
        try:
            path.hardlink_to(temporary_checkpoint)
        except FileExistsError as error:
            message = (
                f"Checkpoint {path} already exists. Choose another --run."
            )
            raise SystemExit(message) from error


def train(run: _SimulationRun, wheel_actions: _WheelActions) -> None:
    """Train a lane policy against a locally running Gym Engine."""
    path = _checkpoint(run.run)
    if path.exists():
        message = f"Checkpoint {path} already exists. Choose another --run."
        raise SystemExit(message)
    torch.manual_seed(run.seed)
    with _environments(run.ports, _EPISODE_STEPS) as environments:
        task = _MatrixTask(environments, run.pose_choices, wheel_actions)
        learner = _make_learner(run.algorithm, task.shape, run.device)
        display_name = run.algorithm.upper()
        engine_count = len(run.ports)
        sys.stdout.write(
            f"Training {display_name} on {task.replica_count} "
            f"replicas ({engine_count} Engines) on {run.device}.\n",
        )
        counts = _train(task, learner, run.steps, run.seed)
    learner_state = learner.state_dict()
    _write_checkpoint(
        path,
        {
            "format": _FORMAT,
            "task": _TASK,
            "algorithm": run.algorithm,
            "wheel_actions": wheel_actions,
            "learner": learner_state,
        },
    )
    sys.stdout.write(
        f"Saved {path} after {counts.transitions} transitions "
        f"and {counts.updates} updates.\n",
    )
    if run.algorithm in {"bc", "dagger"}:
        sys.stdout.write(
            f"Expert labels: {counts.transitions} "
            f"({counts.expert_steps} expert actions, "
            f"{counts.learner_steps} learner actions).\n",
        )


def _load_learner(
    path: Path,
    run: _SimulationRun,
) -> tuple[_Learner, _WheelActions]:
    try:
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    except FileNotFoundError as error:
        message = (
            f"Checkpoint {path} not found. Train --run {run.run} here first."
        )
        raise SystemExit(message) from error

    activation: type[nn.Module] = nn.Tanh
    if (
        isinstance(checkpoint, dict)
        and checkpoint.get("format") == _LEGACY_FORMAT
    ):
        # Older lane checkpoints used ReLU with the same RGB features.
        checkpoint = {
            **checkpoint,
            "format": _FORMAT,
            "task": "db21j-camera-rgb-pool-8",
            "algorithm": "ddpg",
        }
        activation = nn.ReLU
    message = f"Checkpoint {path} does not match recipe {run.algorithm!r}."
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("format") != _FORMAT
        or checkpoint.get("task") != _TASK
        or checkpoint.get("algorithm") != run.algorithm
    ):
        raise SystemExit(message)
    learner_state = checkpoint.get("learner")
    if not isinstance(learner_state, dict):
        raise SystemExit(message)
    wheel_actions: _WheelActions = ()
    if run.algorithm == "dqn":
        saved_wheel_actions = checkpoint.get("wheel_actions")
        wheel_actions = _wheel_table(saved_wheel_actions)
    shape = _task_shape(wheel_actions)
    learner = _make_learner(
        run.algorithm,
        shape,
        run.device,
        activation=activation,
    )
    learner.load_state_dict(checkpoint["learner"])
    return learner, wheel_actions


def execute(run: _SimulationRun) -> None:
    """Reload a lane policy and run one episode per replica."""
    path = _checkpoint(run.run)
    learner, wheel_actions = _load_learner(path, run)
    with _environments(run.ports, run.steps) as environments:
        task = _MatrixTask(environments, run.pose_choices, wheel_actions)
        result = _evaluate(task, learner, run.steps, run.seed)
    mean_return = result.returns.mean()
    terminated = result.terminated.sum()
    terminated_count = int(terminated)
    sys.stdout.write(
        f"Executed {path} on {run.device}: {task.replica_count} replicas, "
        f"{result.transitions} transitions, "
        f"mean return {mean_return:.2f} "
        f"({terminated_count} terminated).\n",
    )
