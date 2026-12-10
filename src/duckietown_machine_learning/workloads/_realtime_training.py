# Copyright (c) 2026 Duckietown contributors

"""Collect Realtime intervals independently of learner updates."""

from __future__ import annotations

from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    wait,
)
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from queue import Empty, Queue
from sys import exception
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np
import torch
from duckietown.sdk.robots.duckiebot.realtime import RealtimeDuckiebot
from duckietown.sdk.utils.lane_position import (
    LanePositionCalculator,
    MapInterpreter,
    NotInLane,
)
from tensordict import TensorDict

from duckietown_machine_learning.imitation_learning.behavioral_cloning import (
    BehavioralCloning,
    DemonstrationBatch,
)
from duckietown_machine_learning.imitation_learning.dagger import DAgger
from duckietown_machine_learning.reinforcement_learning.a2c import A2C
from duckietown_machine_learning.reinforcement_learning.ddpg import DDPG
from duckietown_machine_learning.reinforcement_learning.ppo import PPO

from ._learning import (
    _ROLLOUT_LENGTH,
    _explore,
    _fit_dagger,
    _fit_demonstrations,
    _fit_replay,
    _fit_rollout,
    _make_learner,
    _replay_buffer,
    _replay_warmup,
    _Result,
    _TrainingCounts,
    _transition_rows,
)
from ._matrix_learning import (
    _EPISODE_STEPS,
    _action_commands,
    _features,
    _lane_expert,
    _task_shape,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from duckietown.sdk.robots.duckiebot.realtime import (
        RealtimeObservation,
        RealtimePose,
        WheelBoundary,
    )
    from torch import Tensor

    from duckietown_machine_learning.lane_following import ForwardOnlyDrive

    from ._learning import _Learner
    from ._matrix_learning import _ActionTable, _SimulationRun

_CONTROL_PERIOD_S = 0.15


def _coordinates(pose: RealtimePose) -> np.ndarray:
    # The SDK lane geometry uses (x, up, y) and the opposite yaw sign.
    return np.array([pose.x, pose.z, pose.y])


class _RealtimeLaneTask:
    def __init__(
        self,
        client: RealtimeDuckiebot,
        calculator: LanePositionCalculator,
        run: _SimulationRun,
        action_table: _ActionTable,
        drive: ForwardOnlyDrive | None,
    ) -> None:
        self.client = client
        self.shape = _task_shape(action_table)
        self._calculator = calculator
        self._poses = run.pose_choices
        self._rng = np.random.default_rng(run.seed)
        self._drive = drive
        self._actions = torch.tensor(action_table, dtype=torch.float32)
        self._image: tuple[int, float, Tensor] | None = None

    def reset(self) -> RealtimeObservation:
        choice = None
        if self._poses:
            pose = self._poses[self._rng.integers(len(self._poses))]
            choice = (pose["x"], pose["y"], pose["yaw"])
        return self.client.reset(choice, forward_only=self._drive is not None)

    def features(self, reading: RealtimeObservation) -> Tensor:
        key = (reading.generation, reading.captured_at)
        image = self._image
        if image is None or image[:2] != key:
            image = (*key, _features(reading.rgb()[None]))
            self._image = image
        return image[2]

    def command(
        self,
        reading: RealtimeObservation,
        decision: _Decision | None,
    ) -> WheelBoundary:
        if decision is None:
            return self.client.command((0.0, 0.0), reading)
        left, right = _action_commands(decision.actions, self._actions)[
            0
        ].tolist()
        pwm = (
            (left, right)
            if self._drive is None
            else self._drive.wheel_commands(left, right)
        )
        return self.client.command(pwm, reading)

    def result(
        self,
        before: RealtimePose,
        boundary: WheelBoundary,
        observations: Tensor,
        *,
        time_limit: bool,
    ) -> _Result:
        applied = boundary.applied
        if applied is None:
            message = "Cannot train on an unconfirmed Realtime interval."
            raise ValueError(message)
        pose = boundary.pose
        xyz, heading = _coordinates(pose), -pose.yaw
        point, tangent = self._calculator.closest_curve_point(xyz, heading)
        terminated = point is None or tangent is None
        if point is None or tangent is None:
            reward = -10.0
        else:
            lane_speed = (
                np.dot(xyz - _coordinates(before), tangent) / applied.seconds
            )
            lateral_error = np.dot(xyz - point, np.cross((0, 1, 0), tangent))
            reward = float(lane_speed - 10 * abs(lateral_error))
        return _Result(
            observations,
            torch.tensor([reward], dtype=torch.float32),
            torch.tensor([terminated]),
            torch.tensor([time_limit and not terminated]),
            torch.zeros(1, dtype=torch.bool),
        )

    def expert(self, pose: RealtimePose) -> Tensor:
        try:
            position = self._calculator.get_lane_pos2(
                _coordinates(pose), -pose.yaw,
            )
        except NotInLane:
            errors = torch.zeros(1, 2)
            in_lane = torch.zeros(1, dtype=torch.bool)
        else:
            errors = torch.tensor(
                [[position.dist, position.angle_rad]], dtype=torch.float32,
            )
            in_lane = torch.ones(1, dtype=torch.bool)
        return _lane_expert(
            errors, in_lane, forward_only=self._drive is not None,
        )


@dataclass(frozen=True, slots=True)
class _Decision:
    actions: Tensor
    log_probabilities: Tensor | None = None
    values: Tensor | None = None
    expert_actions: Tensor | None = None
    used_expert: bool = False


type _Decide = Callable[[Tensor, RealtimePose, int], _Decision]


@dataclass(frozen=True, slots=True)
class _Transition:
    observations: Tensor
    decision: _Decision
    result: _Result

    def rows(self) -> TensorDict:
        return _transition_rows(
            self.observations, self.decision.actions, self.result,
        )


@dataclass(slots=True)
class _Batch:
    size: int
    decide: _Decide
    rows: list[_Transition] = field(default_factory=list)
    ready: Future[None] = field(default_factory=Future)

    def append(self, row: _Transition) -> None:
        self.rows.append(row)
        if len(self.rows) == self.size:
            self.ready.set_result(None)


@dataclass(frozen=True, slots=True)
class _Active:
    observations: Tensor
    decision: _Decision
    start: RealtimePose
    batch: _Batch | None


@contextmanager
def _release(client: RealtimeDuckiebot) -> Iterator[None]:
    try:
        yield
    finally:
        original = exception()
        try:
            client.close(check_health=original is None)
        except (OSError, ValueError, RuntimeError) as error:
            if original is None:
                raise
            message = "Realtime training and zero-command release failed."
            raise BaseExceptionGroup(message, [original, error]) from None


class _Actor:
    """Use the same behavior until the learner requests a new batch."""

    def __init__(self, task: _RealtimeLaneTask) -> None:
        self._task = task
        self._stop = Event()
        self._requests: Queue[_Batch] = Queue(maxsize=1)
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="realtime",
        )
        self._worker: Future[None] | None = None

    def collect(self, size: int, decide: _Decide) -> list[_Transition]:
        batch = _Batch(size, decide)
        worker = self._worker
        if worker is None:
            worker = self._worker = self._executor.submit(self._run, batch)
        else:
            self._requests.put_nowait(batch)
        wait((worker, batch.ready), return_when=FIRST_COMPLETED)
        if worker.done():
            worker.result()
            message = "Realtime control stopped before the batch completed."
            raise RuntimeError(message)
        return batch.rows

    def close(self) -> None:
        self._stop.set()
        self._executor.shutdown(wait=True)
        worker = self._worker
        if worker is not None and (failure := worker.exception()) is not None:
            original = exception()
            if failure is not original:
                if original is None:
                    raise failure
                message = "The Realtime actor and learner both failed."
                raise BaseExceptionGroup(
                    message, [original, failure],
                ) from None

    def _run(self, batch: _Batch) -> None:
        with _release(self._task.client):
            self._drive(batch)

    def _drive(self, batch: _Batch) -> None:
        task = self._task
        reading = task.reset()
        previous: _Active | None = None
        episode_steps = 0
        deadline = monotonic()
        while not self._stop.wait(max(0, deadline - monotonic())):
            if previous is not None:
                reading = task.client.observe()
            if batch.ready.done():
                # Keep driving with the old snapshot between requests.
                with suppress(Empty):
                    batch = self._requests.get_nowait()
            observations = task.features(reading)
            index = len(batch.rows) + int(
                previous is not None and previous.batch is batch,
            )
            time_limit = episode_steps + 1 >= _EPISODE_STEPS
            decision = (
                None
                if time_limit
                else batch.decide(
                    observations,
                    reading.pose,
                    min(index, batch.size),
                )
            )
            if self._stop.is_set():
                break
            boundary = task.command(reading, decision)
            deadline = monotonic() + _CONTROL_PERIOD_S
            ended = False
            if previous is not None:
                result = task.result(
                    previous.start,
                    boundary,
                    observations,
                    time_limit=time_limit,
                )
                if previous.batch is not None:
                    previous.batch.append(
                        _Transition(
                            previous.observations,
                            previous.decision,
                            result,
                        ),
                    )
                ended = bool(
                    result.terminated.item() or result.truncated.item(),
                )
                episode_steps += 1
            if ended:
                if self._stop.is_set():
                    break
                reading = task.reset()
                previous = None
                episode_steps = 0
                deadline = monotonic()
            elif decision is not None:
                previous = _Active(
                    observations,
                    decision,
                    boundary.pose,
                    batch if index < batch.size else None,
                )


def _behavior(
    task: _RealtimeLaneTask,
    learner: _Learner,
    run: _SimulationRun,
    completed: int,
) -> _Decide:
    if isinstance(learner, BehavioralCloning):

        def expert(_: Tensor, pose: RealtimePose, _index: int) -> _Decision:
            label = task.expert(pose)
            return _Decision(label, expert_actions=label, used_expert=True)

        return expert

    # Only the actor uses this copy. Inference stays on CPU even if the
    # optimizer uses an accelerator. DAgger's state excludes its data.
    policy = _make_learner(run.algorithm, task.shape, "cpu")
    if isinstance(learner, DDPG) and isinstance(policy, DDPG):  # noqa: SIM114
        policy.load_state_dict(learner.state_dict())
    elif not isinstance(learner, DDPG) and not isinstance(policy, DDPG):
        policy.load_state_dict(learner.state_dict())
    else:
        message = "The Realtime behavior copy does not match its learner."
        raise TypeError(message)
    probability = max(0.0, 1.0 - 4.0 * completed / run.steps)
    warmup = _replay_warmup(run.steps)
    shape = task.shape

    def choose(
        observations: Tensor, pose: RealtimePose, index: int,
    ) -> _Decision:
        if isinstance(policy, (A2C, PPO)):
            sample = policy.sample(observations)
            return _Decision(
                sample.actions, sample.log_probabilities, sample.values,
            )
        if isinstance(policy, DAgger):
            decision = policy.decide(
                observations,
                task.expert(pose),
                expert_probability=probability,
            )
            return _Decision(
                decision.actions,
                expert_actions=decision.expert_actions,
                used_expert=bool(decision.used_expert.item()),
            )
        if isinstance(policy, BehavioralCloning):
            message = "The Realtime behavior copy does not match its learner."
            raise TypeError(message)
        return _Decision(
            _explore(policy, observations, shape, completed + index, warmup),
        )

    return choose


def _required(value: Tensor | None) -> Tensor:
    if value is None:
        message = "Realtime behavior is missing its training metadata."
        raise ValueError(message)
    return value


def _optimize(
    actor: _Actor,
    task: _RealtimeLaneTask,
    learner: _Learner,
    run: _SimulationRun,
) -> _TrainingCounts:
    completed = updates = expert_steps = 0
    replay = (
        None
        if isinstance(learner, (A2C, PPO, DAgger, BehavioralCloning))
        else _replay_buffer()
    )
    demonstrations: list[DemonstrationBatch] = []
    batch_size = (
        min(_ROLLOUT_LENGTH, max(1, run.steps // 4))
        if isinstance(learner, DAgger)
        else _ROLLOUT_LENGTH
    )
    while completed < run.steps:
        size = min(batch_size, run.steps - completed)
        rows = actor.collect(size, _behavior(task, learner, run, completed))
        if isinstance(learner, (A2C, PPO)):
            updates += _fit_rollout(
                learner,
                [row.rows() for row in rows],
                [_required(row.decision.log_probabilities) for row in rows],
                [_required(row.decision.values) for row in rows],
            )
        elif isinstance(learner, (DAgger, BehavioralCloning)):
            labels = DemonstrationBatch(
                observations=torch.cat([row.observations for row in rows]),
                actions=torch.cat(
                    [_required(row.decision.expert_actions) for row in rows],
                ),
            )
            expert_steps += sum(row.decision.used_expert for row in rows)
            if isinstance(learner, DAgger):
                updates += _fit_dagger(learner, labels)
            else:
                demonstrations.append(labels)
        elif replay is not None:
            replay.extend(
                TensorDict.cat([row.rows().exclude("valid") for row in rows]),
            )
            first_update = max(completed, _replay_warmup(run.steps))
            count = max(0, completed + size - first_update)
            _fit_replay(learner, replay, count)
            updates += count
        completed += size
    if isinstance(learner, BehavioralCloning):
        updates += _fit_demonstrations(
            learner,
            DemonstrationBatch(
                observations=torch.cat(
                    [batch.observations for batch in demonstrations],
                ),
                actions=torch.cat([batch.actions for batch in demonstrations]),
            ),
        )
    return _TrainingCounts(
        completed, updates, expert_steps, completed - expert_steps,
    )


def _train_realtime(
    run: _SimulationRun,
    entity: str,
    action_table: _ActionTable,
    drive: ForwardOnlyDrive | None,
    learner: _Learner,
) -> _TrainingCounts:
    client = RealtimeDuckiebot(entity, port=run.ports[0])
    calculator = LanePositionCalculator(
        MapInterpreter(
            client.map_layers(),
            tile_map_key=entity.rpartition("/")[0],
        ),
    )
    task = _RealtimeLaneTask(client, calculator, run, action_table, drive)
    actor = _Actor(task)
    try:
        return _optimize(actor, task, learner, run)
    finally:
        actor.close()
