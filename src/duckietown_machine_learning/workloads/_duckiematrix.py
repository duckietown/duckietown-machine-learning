"""Coordinate independent Engine batches for a single learner."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING
from urllib.error import URLError

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from gym_duckiematrix.db21j_vector_env import DuckiematrixDB21JVectorEnv
    from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class _Step:
    observations: NDArray[np.uint8]
    rewards: NDArray[np.float32]
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]
    reset_mask: NDArray[np.bool_]


class _EngineGroup:
    def __init__(
        self,
        engines: Sequence[DuckiematrixDB21JVectorEnv],
        workers: ThreadPoolExecutor,
    ) -> None:
        self._engines = engines
        self._workers = workers
        boundaries = tuple(
            accumulate((engine.num_envs for engine in engines), initial=0),
        )
        self.replica_count = boundaries[-1]
        self._replica_slices = tuple(
            slice(start, stop) for start, stop in pairwise(boundaries)
        )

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
        options = {"pose_choices": pose_choices} if pose_choices else None
        calls = [
            partial(engine.reset, seed=seed, options=options)
            for engine in self._engines
        ]
        reset_results = self._run(calls)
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
                "Expected two finite actions per replica "
                f"({self.replica_count})."
            )
            raise ValueError(message)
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
        for result in engine_results:
            observations, rewards, terminated, truncated, metadata = result
            batch = _Step(
                observations,
                rewards,
                terminated,
                truncated,
                metadata["reset_mask"],
            )
            batches.append(batch)
        if len(batches) == 1:
            return batches[0]
        observations = np.concatenate(
            [batch.observations for batch in batches],
        )
        rewards = np.concatenate([batch.rewards for batch in batches])
        terminated = np.concatenate([batch.terminated for batch in batches])
        truncated = np.concatenate([batch.truncated for batch in batches])
        reset_mask = np.concatenate([batch.reset_mask for batch in batches])
        return _Step(
            observations,
            rewards,
            terminated,
            truncated,
            reset_mask,
        )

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
def _environments(
    ports: Sequence[int],
    episode_steps: int,
) -> Generator[_EngineGroup, None, None]:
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
            for port in ports:
                engine = DuckiematrixDB21JVectorEnv(
                    port=port,
                    max_episode_steps=episode_steps,
                )
                stack.callback(engine.close)
                engines.append(engine)
            worker_count = len(engines)
            workers = ThreadPoolExecutor(max_workers=worker_count)
            active_workers = stack.enter_context(workers)
            yield _EngineGroup(engines, active_workers)
    except (ConnectionError, TimeoutError, URLError) as error:
        message = (
            f"Duckiematrix Gym did not respond on ports {list(ports)}: "
            f"{error}. "
            "Start the Gym Engine and Renderer with "
            "'dts matrix run --standalone --gym'."
        )
        raise SystemExit(message) from error
