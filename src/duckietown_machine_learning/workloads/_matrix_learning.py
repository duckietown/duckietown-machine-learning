"""Duckiematrix lane-following recipes and observation adapters."""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn.functional import adaptive_avg_pool2d

from duckietown_machine_learning._training import _observe_optimizer
from duckietown_machine_learning.lane_following import (
    ForwardOnlyDrive,
    ForwardOnlyLimits,
)

from . import _ALGORITHMS, _counted
from ._duckiematrix import _environments
from ._learning import _evaluate, _make_learner, _Result, _TaskShape, _train

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy as np
    from numpy.typing import NDArray
    from torch import Tensor

    from duckietown_machine_learning.lane_following import WheelCalibration

    from ._domain_randomization import _EpisodeProfile
    from ._duckiematrix import _EngineGroup
    from ._inspector import _Inspector
    from ._learning import _Learner, _TrainingCounts

type _ActionTable = tuple[tuple[float, float], ...]

_EPISODE_STEPS = 128
_POOL_SIZE = 8
_CHANNELS = 3
_OBSERVATION_DIMENSION = _CHANNELS * _POOL_SIZE**2
_ACTION_DIMENSION = 2
_FORMAT = "duckiematrix-learner-v1"
_LEGACY_FORMAT = "duckiematrix-ddpg-v1"
_FORWARD_FORMAT = "duckietown-forward-lane-v1"
_TASK = f"db21j-camera-rgb-pool-{_POOL_SIZE}"
_MIN_WHEEL_ACTIONS = 2
_FORWARD_ACTIONS = tuple(
    (throttle, turn) for throttle, turn in product((-1.0, 0.0, 1.0), repeat=2)
)
_EXPERT_THROTTLE = 0.55
_EXPERT_TURN_LIMIT = 0.3


@dataclass(frozen=True, slots=True)
class _SimulationRun:
    algorithm: str
    device: str
    run: str
    ports: Sequence[int]
    steps: int
    seed: int
    pose_choices: Sequence[dict[str, float]]
    observation_delay_steps: int | None = None
    episode_profile: _EpisodeProfile | None = None
    episode_record: Path | None = None
    lane_starts: bool = False


@dataclass(frozen=True, slots=True)
class _LanePolicy:
    learner: _Learner
    actions: _ActionTable
    limits: ForwardOnlyLimits | None


def _action_table(value: object) -> _ActionTable:
    if not isinstance(value, (tuple, list)) or len(value) < _MIN_WHEEL_ACTIONS:
        message = "A discrete policy requires at least two actions"
        raise ValueError(message)
    actions = []
    message = "Each action must be a pair of finite values in [-1, 1]"
    for pair in value:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != _ACTION_DIMENSION
        ):
            raise ValueError(message)
        valid_wheels = (
            isinstance(wheel, (int, float)) and -1 <= wheel <= 1
            for wheel in pair
        )
        if not all(valid_wheels):
            raise ValueError(message)
        left_wheel = float(pair[0])
        right_wheel = float(pair[1])
        actions.append((left_wheel, right_wheel))
    if len(set(actions)) != len(actions):
        message = "Actions must be distinct"
        raise ValueError(message)
    return tuple(actions)


def _task_shape(
    action_table: _ActionTable, observation_size: int = _OBSERVATION_DIMENSION,
) -> _TaskShape:
    return _TaskShape(
        observation_size,
        len(action_table) if action_table else _ACTION_DIMENSION,
        discrete=bool(action_table),
    )


def _features(frames: NDArray[np.uint8]) -> Tensor:
    # Pool each RGB channel to a small, fixed feature grid.
    images = torch.from_numpy(frames)
    images = images.permute(0, 3, 1, 2)
    images = images.to(torch.float32)
    pooled_images = adaptive_avg_pool2d(images, (_POOL_SIZE, _POOL_SIZE))
    features = pooled_images.flatten(start_dim=1)
    return features.div_(255)


@dataclass(frozen=True, slots=True)
class _ObservationEncoder:
    size: int
    encode: Callable[[NDArray[np.uint8]], Tensor]


_CAMERA_OBSERVATION = _ObservationEncoder(_OBSERVATION_DIMENSION, _features)


def _action_commands(actions: Tensor, table: Tensor) -> Tensor:
    return table[actions] if table.numel() else actions


def _lane_expert(
    errors: Tensor,
    in_lane: Tensor,
    *,
    forward_only: bool = False,
) -> Tensor:
    lateral, heading = errors.unbind(-1)
    # Positive error is rightward; a faster right wheel turns left.
    correction = (2.5 * lateral + 0.6 * heading).clamp(
        -_EXPERT_TURN_LIMIT,
        _EXPERT_TURN_LIMIT,
    )
    # The reference expert stops when it cannot identify a lane.
    if forward_only:
        throttle = torch.full_like(correction, 2 * _EXPERT_THROTTLE - 1)
        return torch.stack(
            (
                throttle.masked_fill(~in_lane, -1),
                (correction / _EXPERT_TURN_LIMIT).masked_fill(~in_lane, 0),
            ),
            dim=-1,
        )
    actions = torch.stack(
        (_EXPERT_THROTTLE - correction, _EXPERT_THROTTLE + correction),
        dim=-1,
    )
    lane_mask = in_lane.unsqueeze(-1)
    return actions.masked_fill(~lane_mask, 0)


class _MatrixTask:
    def __init__(  # noqa: PLR0913
        self,
        environments: _EngineGroup,
        pose_choices: Sequence[dict[str, float]],
        action_table: _ActionTable,
        drive: ForwardOnlyDrive | None = None,
        *,
        inspector: _Inspector | None = None,
        observation: _ObservationEncoder = _CAMERA_OBSERVATION,
    ) -> None:
        self._environments = environments
        self._poses = pose_choices
        self._action_table = torch.tensor(action_table, dtype=torch.float32)
        self._drive = drive
        self._inspector = inspector
        self._observation = observation
        self._policy_frames: NDArray[np.uint8] | None = None
        self.replica_count = environments.replica_count
        self.shape = _task_shape(action_table, observation.size)

    def _encode(self, frames: NDArray[np.uint8]) -> Tensor:
        observations = self._observation.encode(frames)
        size = (self.replica_count, self.shape.observation_size)
        if observations.shape != size:
            message = "Encoded inputs do not match the lane task's shape."
            raise ValueError(message)
        return observations

    def reset(self, seed: int) -> Tensor:
        frames = self._environments.reset(seed, self._poses)
        if self._inspector is not None:
            self._inspector.reset_episodes()
            self._policy_frames = frames
        return self._encode(frames)

    def step(
        self,
        actions: Tensor,
        *,
        inactive: Tensor | None = None,
    ) -> _Result:
        commands = _action_commands(actions, self._action_table)
        if self._drive is not None:
            commands = torch.tensor(
                [
                    self._drive.wheel_commands(throttle, turn)
                    for throttle, turn in commands.tolist()
                ],
                dtype=torch.float32,
            )
        if inactive is not None:
            inactive_mask = inactive.unsqueeze(-1)
            commands = commands.masked_fill(inactive_mask, 0)
        inspector = self._inspector
        decision = None
        if inspector is not None and self._policy_frames is not None:
            decision = inspector.capture(
                self._policy_frames, actions, commands, inactive,
            )
        wheel_commands = commands.numpy()
        result = self._environments.step(wheel_commands)
        observations = self._encode(result.observations)
        rewards = torch.from_numpy(result.rewards)
        terminated = torch.from_numpy(result.terminated)
        truncated = torch.from_numpy(result.truncated)
        reset_mask = torch.from_numpy(result.reset_mask)
        if inspector is not None:
            inspector.complete(decision, result, inactive)
            self._policy_frames = result.observations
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
        return _lane_expert(
            error_tensor,
            lane_mask,
            forward_only=self._drive is not None,
        )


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


def _train_checkpoint(  # noqa: PLR0913
    run: _SimulationRun,
    action_table: _ActionTable,
    path: Path,
    *,
    drive: ForwardOnlyDrive | None = None,
    realtime: str | None = None,
    inspector: _Inspector | None = None,
) -> _TrainingCounts:
    if path.exists():
        message = f"Checkpoint {path} already exists. Choose another --run."
        raise SystemExit(message)
    torch.manual_seed(run.seed)
    display_name = run.algorithm.upper()
    learner = _make_learner(
        run.algorithm, _task_shape(action_table), run.device,
        inspector=inspector,
    )
    if realtime is None:
        with _environments(
            run.ports,
            _EPISODE_STEPS,
            monitor_forward=drive is not None,
            lane_starts=run.lane_starts,
            observation_delay_steps=run.observation_delay_steps,
            episode_profile=run.episode_profile,
            episode_record=run.episode_record,
        ) as environments:
            task = _MatrixTask(
                environments,
                run.pose_choices,
                action_table,
                drive,
                inspector=inspector,
            )
            sys.stdout.write(
                f"Training {display_name} on "
                f"{_counted(task.replica_count, 'environment')} "
                f"({_counted(len(run.ports), 'Engine')}) on {run.device}.\n",
            )
            if inspector is None:
                counts = _train(task, learner, run.steps, run.seed)
            else:
                _start_inspection(
                    inspector, environments, run, action_table, drive,
                )
                observer = _observe_optimizer.set(inspector.optimized)
                try:
                    counts = _train(
                        task, learner, run.steps, run.seed,
                        inspector=inspector,
                    )
                finally:
                    _observe_optimizer.reset(observer)
    else:
        try:
            from ._realtime_training import (  # noqa: PLC0415
                _train_realtime,
            )
        except ModuleNotFoundError as error:
            if error.name not in (
                "duckietown", "duckietown.sdk",
                "duckietown.sdk.robots.duckiebot.realtime",
            ):
                raise
            message = (
                "Install the 'realtime' extra with an SDK that supports "
                "Realtime training."
            )
            raise SystemExit(message) from error
        sys.stdout.write(
            f"Training {display_name} on {realtime} in Realtime mode "
            f"on {run.device}.\n",
        )
        counts = _train_realtime(run, realtime, action_table, drive, learner)
    state: dict[str, object] = {
        "format": _FORMAT,
        "task": _TASK,
        "algorithm": run.algorithm,
        "learner": learner.state_dict(),
    }
    if drive is None:
        state["wheel_actions"] = action_table
    else:
        state["format"] = _FORWARD_FORMAT
        state["forward_limits"] = asdict(drive.limits)
        state["drive_actions"] = action_table
    _write_checkpoint(path, state)
    sys.stdout.write(
        f"Saved {path} after {_counted(counts.transitions, 'transition')} "
        f"and {_counted(counts.updates, 'update')}.\n",
    )
    if _ALGORITHMS[run.algorithm].needs_expert:
        sys.stdout.write(
            f"Collected {_counted(counts.transitions, 'expert label')} "
            f"({_counted(counts.expert_steps, 'expert action')}, "
            f"{_counted(counts.learner_steps, 'learner action')}).\n",
        )
    return counts


def train(
    run: _SimulationRun,
    action_table: _ActionTable,
    *,
    drive: ForwardOnlyDrive | None = None,
    realtime: str | None = None,
    inspector: _Inspector | None = None,
) -> None:
    """Train a lane policy against a locally running Engine."""
    path = _checkpoint(run.run)
    try:
        _train_checkpoint(
            run,
            action_table,
            path,
            drive=drive,
            realtime=realtime,
            inspector=inspector,
        )
    except (OSError, ValueError) as error:
        if realtime is None:
            raise
        message = f"Realtime training failed for {realtime}: {error}"
        raise SystemExit(message) from error


def _forward_limits(value: object) -> ForwardOnlyLimits:
    if isinstance(value, dict):
        forward = value.get("max_forward_mps")
        yaw = value.get("max_yaw_radps")
        if (
            isinstance(forward, (float, int))
            and not isinstance(forward, bool)
            and isinstance(yaw, (float, int))
            and not isinstance(yaw, bool)
        ):
            return ForwardOnlyLimits(float(forward), float(yaw))
    message = "Expected forward speed and yaw rate limits."
    raise ValueError(message)


def _load_learner(
    path: Path,
    device: str,
    *,
    algorithm: str | None = None,
    forward_only: bool = False,
    inspector: _Inspector | None = None,
) -> _LanePolicy:
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")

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
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("format") not in (_FORMAT, _FORWARD_FORMAT)
        or checkpoint.get("task") != _TASK
    ):
        message = (
            f"Checkpoint {path} is not a supported lane-following policy."
        )
        raise ValueError(message)
    saved_algorithm = checkpoint.get("algorithm")
    if (
        not isinstance(saved_algorithm, str)
        or saved_algorithm not in _ALGORITHMS
        or (algorithm is not None and saved_algorithm != algorithm)
    ):
        expected = (
            f"recipe {algorithm!r}"
            if algorithm is not None
            else "a supported learner"
        )
        message = f"Checkpoint {path} does not match {expected}."
        raise ValueError(message)
    saved_forward_only = checkpoint["format"] == _FORWARD_FORMAT
    if forward_only and not saved_forward_only:
        message = f"Checkpoint {path} was not trained with --forward-only."
        raise ValueError(message)
    if not isinstance(checkpoint.get("learner"), dict):
        message = f"Checkpoint {path} has an invalid learner state."
        raise TypeError(message)
    limits = None
    if saved_forward_only:
        try:
            limits = _forward_limits(checkpoint.get("forward_limits"))
        except (OverflowError, ValueError) as error:
            message = f"Invalid forward limits in checkpoint {path}: {error}"
            raise ValueError(message) from error
    action_table: _ActionTable = ()
    if _ALGORITHMS[saved_algorithm].discrete_only:
        key = "drive_actions" if saved_forward_only else "wheel_actions"
        try:
            action_table = _action_table(checkpoint.get(key))
        except ValueError as error:
            kind = "drive" if saved_forward_only else "wheel"
            message = f"Invalid {kind} actions in checkpoint {path}: {error}"
            raise ValueError(message) from error
    shape = _task_shape(action_table)
    learner = _make_learner(
        saved_algorithm,
        shape,
        device,
        activation=activation,
        inspector=inspector,
    )
    learner.load_state_dict(checkpoint["learner"])
    return _LanePolicy(learner, action_table, limits)


def _load_forward_policy(
    path: Path,
    device: str,
    *,
    algorithm: str | None = None,
) -> tuple[
    ForwardOnlyLimits,
    Callable[[NDArray[np.uint8]], tuple[float, float]],
]:
    policy = _load_learner(
        path,
        device,
        algorithm=algorithm,
        forward_only=True,
    )
    if policy.limits is None:
        message = f"Checkpoint {path} has no forward limits."
        raise ValueError(message)
    table = torch.tensor(policy.actions, dtype=torch.float32)

    def predict(frame: NDArray[np.uint8]) -> tuple[float, float]:
        actions = policy.learner.act(_features(frame[None])).cpu()
        throttle, turn = _action_commands(actions, table).tolist()[0]
        return throttle, turn

    return policy.limits, predict


def execute(
    run: _SimulationRun,
    *,
    calibration: WheelCalibration | None = None,
    inspector: _Inspector | None = None,
) -> None:
    """Reload a lane policy and run one episode per environment."""
    path = _checkpoint(run.run)
    try:
        policy = _load_learner(
            path, run.device, algorithm=run.algorithm, inspector=inspector,
        )
        drive = None
        if policy.limits is not None:
            if calibration is None:
                message = "This forward-only checkpoint "
                "requires --wheel-calibration."
                raise ValueError(message)  # noqa: TRY301
            drive = ForwardOnlyDrive(policy.limits, calibration)
        elif calibration is not None:
            message = "--wheel-calibration requires a forward-only checkpoint."
            raise ValueError(message)  # noqa: TRY301
    except FileNotFoundError as error:
        message = (
            f"Checkpoint {path} not found. Train --run {run.run} here first."
        )
        raise SystemExit(message) from error
    except (TypeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    with _environments(
        run.ports,
        run.steps,
        monitor_forward=drive is not None,
        lane_starts=run.lane_starts,
        observation_delay_steps=run.observation_delay_steps,
        episode_profile=run.episode_profile,
        episode_record=run.episode_record,
    ) as environments:
        task = _MatrixTask(
            environments,
            run.pose_choices,
            policy.actions,
            drive,
            inspector=inspector,
        )
        if inspector is not None:
            _start_inspection(
                inspector, environments, run, policy.actions, drive,
            )
        observations = task.reset(run.seed)
        result = _evaluate(
            task, policy.learner, run.steps, observations, inspector=inspector,
        )
    mean_return = result.returns.mean()
    terminated = result.terminated.sum()
    terminated_count = int(terminated)
    sys.stdout.write(
        f"Executed {path} on {run.device}: "
        f"{_counted(task.replica_count, 'environment')}, "
        f"{_counted(result.transitions, 'transition')}, "
        f"mean return {mean_return:.2f} "
        f"({_counted(terminated_count, 'environment')} terminated).\n",
    )


def _start_inspection(
    inspector: _Inspector,
    environments: _EngineGroup,
    run: _SimulationRun,
    action_table: _ActionTable,
    drive: ForwardOnlyDrive | None,
) -> None:
    mapping = (
        "forward speed / yaw rate to wheels"
        if drive is not None else "left / right wheels"
    )
    inspector.start(
        environments.environment_labels(run.ports),
        (_CHANNELS, _POOL_SIZE, _POOL_SIZE),
        "discrete" if action_table else "continuous",
        mapping,
    )
