"""Coordinate independent Engine batches for a single learner."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING
from urllib.error import URLError

import numpy as np

from duckietown_machine_learning.lane_following import (
    MotionSafetyError,
    PlanarPose,
    _body_pose,
    check_forward_motion,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from pathlib import Path

    from gym_duckiematrix.db21j_vector_env import DuckiematrixDB21JVectorEnv
    from numpy.typing import NDArray

    from ._domain_randomization import _EpisodeProfile

_REVERSE_TOLERANCE_M = 0.0001


def _odometry(value: object, replicas: int) -> tuple[PlanarPose, ...]:
    if (
        not isinstance(value, np.ndarray)
        or value.shape != (replicas, 7)
        or value.dtype.kind not in "fiu"
        or not np.isfinite(value).all()
    ):
        message = "Forward-only runs need a finite Gym pose per environment."
        raise MotionSafetyError(message)
    return tuple(
        _body_pose((x, y, z), (w, qx, qy, qz))
        for x, y, z, w, qx, qy, qz in value.tolist()
    )


def _check_forward_steps(
    previous: Sequence[PlanarPose],
    current: Sequence[PlanarPose],
    reset_mask: NDArray[np.bool_],
    start_slot: int,
) -> None:
    pairs = zip(previous, current, reset_mask, strict=True)
    for slot, (before, after, resetting) in enumerate(pairs, start=start_slot):
        if not resetting:
            try:
                check_forward_motion(before, after, _REVERSE_TOLERANCE_M)
            except MotionSafetyError as error:
                message = f"Environment slot {slot}: {error}"
                raise MotionSafetyError(message) from error


@dataclass(frozen=True, slots=True)
class _Step:
    observations: NDArray[np.uint8]
    rewards: NDArray[np.float32]
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]
    reset_mask: NDArray[np.bool_]
    lane_progress_m: NDArray[np.float64] | None = None


class _EngineGroup:
    def __init__(
        self,
        engines: Sequence[DuckiematrixDB21JVectorEnv],
        workers: ThreadPoolExecutor,
        *,
        monitor_forward: bool = False,
        lane_starts: bool = False,
        record_episode: Callable[[object], None] | None = None,
    ) -> None:
        self._engines = engines
        self._workers = workers
        self._monitor_forward = monitor_forward
        self._lane_starts = lane_starts
        self._record_episode = record_episode
        self._previous_poses: tuple[PlanarPose, ...] | None = None
        boundaries = tuple(
            accumulate((engine.num_envs for engine in engines), initial=0),
        )
        self.replica_count = boundaries[-1]
        self._replica_slices = tuple(
            slice(start, stop) for start, stop in pairwise(boundaries)
        )

    def environment_labels(
        self, ports: Sequence[int],
    ) -> list[dict[str, object]]:
        """Identify rows in the batch's Engine/slot order."""
        return [
            {"port": port, "environment": index, "name": name}
            for port, engine in zip(ports, self._engines, strict=True)
            for index, name in enumerate(engine.vehicle_names)
        ]

    def _run[Value](self, calls: Sequence[Callable[[], Value]]) -> list[Value]:
        if len(self._engines) == 1:
            return [call() for call in calls]
        futures = [self._workers.submit(call) for call in calls]
        # Read results in Engine order, not completion order.
        return [future.result() for future in futures]

    def reset(
        self,
        seed: int,
        pose_choices: Sequence[dict[str, float]],
    ) -> NDArray[np.uint8]:
        options: list[dict[str, Sequence[dict[str, float]]] | None]
        if self._lane_starts:
            if pose_choices:
                message = "--lane-starts conflicts with explicit reset poses."
                raise ValueError(message)
            options = []
            for engine in self._engines:
                if not hasattr(engine, "lane_start_choices"):
                    message = (
                        "--lane-starts requires an updated Gym Duckiematrix "
                        "build."
                    )
                    raise SystemExit(message)
                try:
                    starts = engine.lane_start_choices()
                except ValueError as error:
                    message = f"Cannot use --lane-starts: {error}"
                    raise SystemExit(message) from error
                options.append({"pose_choices": starts})
        else:
            common = {"pose_choices": pose_choices} if pose_choices else None
            options = [common] * len(self._engines)
        calls = [
            partial(engine.reset, seed=seed, options=engine_options)
            for engine, engine_options in zip(
                self._engines, options, strict=True,
            )
        ]
        reset_results = self._run(calls)
        if self._record_episode is not None:
            for _, metadata in reset_results:
                self._record_resets(metadata["domain_randomization"])
        if self._monitor_forward:
            self._previous_poses = tuple(
                pose
                for observations, metadata in reset_results
                for pose in _odometry(metadata.get("pose"), len(observations))
            )
        observation_batches = [
            observations for observations, _ in reset_results
        ]
        if len(observation_batches) == 1:
            return observation_batches[0]
        return np.concatenate(observation_batches)

    def step(self, actions: NDArray[np.float32]) -> _Step:
        valid_shape = actions.shape == (self.replica_count, 2)
        finite_actions = np.isfinite(actions) if valid_shape else None
        if finite_actions is None or not finite_actions.all():
            message = (
                "Expected two finite actions per environment "
                f"({self.replica_count})."
            )
            raise ValueError(message)
        previous_poses = self._previous_poses
        if self._monitor_forward and previous_poses is None:
            message = "Forward-only runs must reset before stepping."
            raise MotionSafetyError(message)
        calls = [
            partial(engine.step, actions[replica_slice])
            for engine, replica_slice in zip(
                self._engines,
                self._replica_slices,
                strict=True,
            )
        ]
        engine_results = self._run(calls)
        batches = []
        current_poses: list[PlanarPose] = []
        for result, replica_slice in zip(
            engine_results,
            self._replica_slices,
            strict=True,
        ):
            observations, rewards, terminated, truncated, metadata = result
            if (
                self._record_episode is not None
                and metadata["reset_mask"].any()
            ):
                self._record_resets(metadata["domain_randomization"])
            batch = _Step(
                observations,
                rewards,
                terminated,
                truncated,
                metadata["reset_mask"],
                metadata.get("lane_progress_m"),
            )
            batches.append(batch)
            if previous_poses is not None:
                poses = _odometry(metadata.get("pose"), len(observations))
                _check_forward_steps(
                    previous_poses[replica_slice],
                    poses,
                    batch.reset_mask,
                    replica_slice.start,
                )
                current_poses.extend(poses)
        if previous_poses is not None:
            self._previous_poses = tuple(current_poses)
        if len(batches) == 1:
            return batches[0]
        observations = np.concatenate(
            [batch.observations for batch in batches],
        )
        rewards = np.concatenate([batch.rewards for batch in batches])
        terminated = np.concatenate([batch.terminated for batch in batches])
        truncated = np.concatenate([batch.truncated for batch in batches])
        reset_mask = np.concatenate([batch.reset_mask for batch in batches])
        progress = None
        if any(batch.lane_progress_m is not None for batch in batches):
            progress = np.concatenate([
                batch.lane_progress_m if batch.lane_progress_m is not None
                else np.full(len(batch.rewards), np.nan)
                for batch in batches
            ])
        return _Step(
            observations,
            rewards,
            terminated,
            truncated,
            reset_mask,
            progress,
        )

    def _record_resets(
        self, records: Sequence[dict[str, object] | None],
    ) -> None:
        if self._record_episode is not None:
            for record in records:
                if record is not None:
                    entry = dict(record)
                    if "replica_id" in entry:
                        legacy_id = entry.pop("replica_id")
                        entry.setdefault("environment_id", legacy_id)
                    self._record_episode(entry)

    def lane_errors(self) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        errors = []
        valid = []
        for engine in self._engines:
            read_errors = getattr(engine, "lane_errors", None)
            if read_errors is None:
                message = (
                    "Install Gym Duckiematrix with lane_errors() support."
                )
                raise SystemExit(message)
            engine_errors, engine_valid = read_errors()
            errors.append(engine_errors)
            valid.append(engine_valid)
        return np.concatenate(errors), np.concatenate(valid)


@contextmanager
def _connect_engines(
    ports: Sequence[int],
    episode_steps: int,
    *,
    observation_delay_steps: int | None = None,
    episode_profile: _EpisodeProfile | None = None,
) -> Generator[list[DuckiematrixDB21JVectorEnv], None, None]:
    if not ports or len(set(ports)) != len(ports):
        message = "Select at least one Engine port and do not repeat ports."
        raise ValueError(message)
    try:
        from gym_duckiematrix.db21j_vector_env import (  # noqa: PLC0415
            DuckiematrixDB21JVectorEnv,
        )
    except ModuleNotFoundError as error:
        if error.name not in (
            "gym_duckiematrix",
            "gym_duckiematrix.db21j_vector_env",
        ):
            raise
        message = (
            "Install the 'duckiematrix' extra with a Gym Duckiematrix build "
            "that provides DuckiematrixDB21JVectorEnv."
        )
        raise SystemExit(message) from error

    try:
        with ExitStack() as stack:
            engines = []
            # Keep zero-delay runs compatible with older Gym builds.
            make_environment = (
                partial(
                    DuckiematrixDB21JVectorEnv,
                    observation_delay_steps=observation_delay_steps,
                )
                if observation_delay_steps else DuckiematrixDB21JVectorEnv
            )
            for index, port in enumerate(ports):
                if episode_profile is None:
                    engine = make_environment(
                        port=port, max_episode_steps=episode_steps,
                    )
                else:
                    # The namespace follows the logical Engine slot.
                    engine = DuckiematrixDB21JVectorEnv(
                        port=port, max_episode_steps=episode_steps,
                        observation_delay_steps=observation_delay_steps,
                        episode_sampler=episode_profile,
                        replica_namespace=f"engine_{index}",
                    )
                stack.callback(engine.close)
                engines.append(engine)
            yield engines
    except (ConnectionError, TimeoutError, URLError) as error:
        port_label = "port" if len(ports) == 1 else "ports"
        port_list = ", ".join(map(str, ports))
        message = (
            f"Duckiematrix Gym did not respond on {port_label} {port_list}: "
            f"{error}\n"
            "Start the Engine and Renderer with "
            "'dts matrix run --standalone --gym'. Check that the Renderer "
            "is connected and both support the Gym session protocol."
        )
        raise SystemExit(message) from error


@contextmanager
def _environments(  # noqa: PLR0913
    ports: Sequence[int],
    episode_steps: int,
    *,
    monitor_forward: bool = False,
    lane_starts: bool = False,
    observation_delay_steps: int | None = None,
    episode_profile: _EpisodeProfile | None = None,
    episode_record: Path | None = None,
) -> Generator[_EngineGroup, None, None]:
    if (episode_profile is None) != (episode_record is None):
        message = "Domain randomization needs a profile and a record path."
        raise ValueError(message)
    if episode_record is not None:
        try:
            record_file = episode_record.open("x", encoding="utf-8")
        except OSError as error:
            message = f"Cannot create episode record {episode_record}: {error}"
            raise SystemExit(message) from error
    else:
        record_file = None

    def record_episode(record: object) -> None:
        if record_file is not None:
            record_file.write(json.dumps(record, allow_nan=False) + "\n")
            record_file.flush()

    with ExitStack() as stack:
        if record_file is not None:
            stack.enter_context(record_file)
        engines = stack.enter_context(
            _connect_engines(
                ports, episode_steps,
                observation_delay_steps=observation_delay_steps,
                episode_profile=episode_profile,
            ),
        )
        workers = stack.enter_context(
            ThreadPoolExecutor(max_workers=len(engines)),
        )
        yield _EngineGroup(
            engines, workers, monitor_forward=monitor_forward,
            lane_starts=lane_starts,
            record_episode=record_episode if record_file is not None else None,
        )
