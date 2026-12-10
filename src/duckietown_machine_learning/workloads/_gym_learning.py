# Copyright (c) 2026 Duckietown contributors

"""Measure learning on seeded standard Gymnasium tasks."""

from __future__ import annotations

import json
import sys
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, TypedDict

import gymnasium
import numpy as np
import torch
from gymnasium.spaces import Box, Discrete
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from torch import nn

from duckietown_machine_learning.reinforcement_learning.a2c import A2CConfig
from duckietown_machine_learning.reinforcement_learning.ppo import PPOConfig

from ._learning import (
    _ROLLOUT_LENGTH,
    _evaluate,
    _make_learner,
    _Result,
    _TaskShape,
    _train,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray
    from torch import Tensor

    from ._learning import _Learner

_REPLICAS = 8
_TRAINING_SEED = 7
_EVALUATION_SEEDS = (101, 102, 103, 104, 105)
_UPRIGHT_COSINE = 0.95
_MAX_BALANCE_SPEED = 3


class BenchmarkResult(TypedDict):
    """Measurement of one learner on one task."""

    algorithm: str
    environment: str
    execution: str
    device: str
    replicas: int
    transitions: int
    updates: int
    expert_steps: int
    learner_steps: int
    training_seed: int
    evaluation_seeds: list[int]
    baseline_returns: list[float]
    trained_returns: list[float]
    baseline_mean_return: float
    trained_mean_return: float
    mean_improvement: float
    minimum_improvement: float
    training_seconds: float
    transitions_per_second: float


@dataclass(frozen=True, slots=True)
class _Benchmark:
    environment: str
    transitions: int
    minimum_improvement: float
    on_policy_config: A2CConfig | PPOConfig | None = None
    rollout_length: int = _ROLLOUT_LENGTH
    activation: type[nn.Module] = nn.Tanh


_PENDULUM_A2C = A2CConfig(
    gamma=0.95,
    trace_decay=1.0,
    learning_rate=1.5e-3,
    use_rmsprop=True,
)

_BENCHMARKS = {
    "ppo": (
        _Benchmark(
            "Pendulum-v1",
            64_000,
            150,
            on_policy_config=PPOConfig(
                gamma=0.9,
                learning_rate=1e-3,
                epochs=8,
                minibatch_size=128,
                entropy_coefficient=0.0,
            ),
            rollout_length=128,
        ),
        _Benchmark("CartPole-v1", 12_000, 75),
    ),
    "a2c": (
        _Benchmark(
            "Pendulum-v1",
            48_000,
            150,
            on_policy_config=_PENDULUM_A2C,
            rollout_length=4,
        ),
        _Benchmark("CartPole-v1", 20_000, 75, rollout_length=8),
    ),
    "ddpg": (_Benchmark("Pendulum-v1", 12_000, 200),),
    "sac": (_Benchmark("Pendulum-v1", 12_000, 200),),
    "td3": (_Benchmark("Pendulum-v1", 12_000, 200),),
    "dqn": (_Benchmark("CartPole-v1", 6_000, 75, activation=nn.ReLU),),
    "bc": (
        _Benchmark("Pendulum-v1", 4_000, 200),
        _Benchmark("CartPole-v1", 4_000, 100),
    ),
    "dagger": (
        _Benchmark("Pendulum-v1", 4_000, 200),
        _Benchmark("CartPole-v1", 4_000, 100),
    ),
}


class _GymTask:
    def __init__(
        self,
        name: str,
        environment: SyncVectorEnv,
        *,
        training: bool,
    ) -> None:
        self._name = name
        self._environment = environment
        self._ended = np.zeros(environment.num_envs, dtype=np.bool_)
        self.replica_count = environment.num_envs
        self._reward_scale = 0.1 if training and name == "Pendulum-v1" else 1.0
        observation_space = environment.single_observation_space
        if (
            not isinstance(observation_space, Box)
            or len(observation_space.shape) != 1
        ):
            message = "The benchmark requires flat Box observations"
            raise TypeError(message)
        action_space = environment.single_action_space
        self._continuous_bounds: tuple[np.ndarray, np.ndarray] | None = None
        if isinstance(action_space, Discrete) and action_space.start == 0:
            action_count = int(action_space.n)
            self.shape = _TaskShape(
                observation_space.shape[0],
                action_count,
                discrete=True,
            )
            return
        if isinstance(action_space, Box) and len(action_space.shape) == 1:
            finite_lower_bounds = np.isfinite(action_space.low)
            finite_upper_bounds = np.isfinite(action_space.high)
            if finite_lower_bounds.all() and finite_upper_bounds.all():
                self._continuous_bounds = action_space.low, action_space.high
                self.shape = _TaskShape(
                    observation_space.shape[0],
                    action_space.shape[0],
                )
                return
        message = "Use zero-based Discrete or bounded Box actions"
        raise TypeError(message)

    def reset(self, seed: int | list[int | None]) -> Tensor:
        observations: NDArray[np.float32]
        observations, _ = self._environment.reset(seed=seed)
        self._ended[:] = False
        return torch.as_tensor(observations, dtype=torch.float32)

    def step(
        self,
        actions: Tensor,
        *,
        inactive: Tensor | None = None,
    ) -> _Result:
        if inactive is not None:
            mask = inactive if self.shape.discrete else inactive.unsqueeze(-1)
            actions = actions.masked_fill(mask, 0)
        commands = actions.numpy()
        if self._continuous_bounds is not None:
            low, high = self._continuous_bounds
            commands = low + (commands + 1) * (high - low) / 2
        observations: NDArray[np.float32]
        rewards: NDArray[np.float64]
        terminated: NDArray[np.bool_]
        truncated: NDArray[np.bool_]
        observations, rewards, terminated, truncated, _ = (
            self._environment.step(commands)
        )
        # SyncVectorEnv returns owned observations (copy=True), so these
        # frames remain valid after stepping or resetting another slot.
        reset_mask = self._ended
        self._ended = terminated | truncated
        observation_tensor = torch.as_tensor(observations, dtype=torch.float32)
        reward_tensor = torch.as_tensor(rewards, dtype=torch.float32)
        scaled_rewards = reward_tensor * self._reward_scale
        terminated_tensor = torch.as_tensor(terminated)
        truncated_tensor = torch.as_tensor(truncated)
        reset_tensor = torch.from_numpy(reset_mask)
        return _Result(
            observation_tensor,
            scaled_rewards,
            terminated_tensor,
            truncated_tensor,
            reset_tensor,
        )

    def expert_actions(self, observations: Tensor) -> Tensor:
        if self._name == "CartPole-v1":
            position, velocity, angle, angular_velocity = observations.unbind(
                -1,
            )
            return (
                angle
                + 0.25 * angular_velocity
                + 0.02 * position
                + 0.04 * velocity
                > 0
            ).long()
        cosine, sine, velocity = observations.unbind(-1)
        energy = 0.5 * velocity.square() + 15 * cosine
        # Add energy for swing-up, then switch to an upright stabilizer.
        swing_up = 0.4 * (15 - energy) * torch.where(velocity >= 0, 1, -1)
        balance = -10 * torch.atan2(sine, cosine) - 2 * velocity
        can_balance = (cosine > _UPRIGHT_COSINE) & (
            velocity.abs() < _MAX_BALANCE_SPEED
        )
        torque = torch.where(can_balance, balance, swing_up)
        actions = (torque / 2).clamp(-1, 1)
        return actions.unsqueeze(-1)


def _vector_environment(name: str, replicas: int) -> SyncVectorEnv:
    return SyncVectorEnv(
        [partial(gymnasium.make, name) for _ in range(replicas)],
        copy=True,
        autoreset_mode=AutoresetMode.NEXT_STEP,
    )


def _evaluate_seeds(learner: _Learner, name: str) -> list[float]:
    horizon = 500 if name == "CartPole-v1" else 200
    environment = _vector_environment(name, len(_EVALUATION_SEEDS))
    with closing(environment):
        task = _GymTask(name, environment, training=False)
        seeds: list[int | None] = list(_EVALUATION_SEEDS)
        observations = task.reset(seeds)
        evaluation = _evaluate(task, learner, horizon, observations)
        returns: list[float] = evaluation.returns.tolist()
    return returns


def _synchronize(device: torch.device) -> None:
    if device.type != "cpu":
        device_module = torch.get_device_module(device)
        device_module.synchronize()


def _benchmark(
    algorithm: str,
    device: str,
    execution: str,
    case: _Benchmark,
    *,
    training_seed: int,
) -> BenchmarkResult:
    torch.manual_seed(training_seed)
    environment = _vector_environment(case.environment, _REPLICAS)
    with closing(environment):
        task = _GymTask(case.environment, environment, training=True)
        learner = _make_learner(
            algorithm,
            task.shape,
            device,
            on_policy_config=case.on_policy_config,
            activation=case.activation,
        )
        baseline = _evaluate_seeds(learner, case.environment)
        torch_device = torch.device(device)
        _synchronize(torch_device)
        start = perf_counter()
        counts = _train(
            task,
            learner,
            case.transitions,
            training_seed,
            rollout_length=case.rollout_length,
        )
        _synchronize(torch_device)
        seconds = perf_counter() - start
    returns = _evaluate_seeds(learner, case.environment)
    baseline_mean = sum(baseline) / len(baseline)
    trained_mean = sum(returns) / len(returns)
    improvement = trained_mean - baseline_mean
    return {
        "algorithm": algorithm,
        "environment": case.environment,
        "execution": execution,
        "device": device,
        "replicas": _REPLICAS,
        "transitions": counts.transitions,
        "updates": counts.updates,
        "expert_steps": counts.expert_steps,
        "learner_steps": counts.learner_steps,
        "training_seed": training_seed,
        "evaluation_seeds": list(_EVALUATION_SEEDS),
        "baseline_returns": baseline,
        "trained_returns": returns,
        "baseline_mean_return": baseline_mean,
        "trained_mean_return": trained_mean,
        "mean_improvement": improvement,
        "minimum_improvement": case.minimum_improvement,
        "training_seconds": seconds,
        "transitions_per_second": counts.transitions / seconds,
    }


def benchmark_results(
    device: str,
    execution: str,
    *,
    algorithm: str | None = None,
    training_seed: int = _TRAINING_SEED,
) -> Iterator[BenchmarkResult]:
    """Measure all recipes, or only those for one learner."""
    algorithms = (algorithm,) if algorithm is not None else sorted(_BENCHMARKS)
    for learner in algorithms:
        for case in _BENCHMARKS[learner]:
            yield _benchmark(
                learner,
                device,
                execution,
                case,
                training_seed=training_seed,
            )


def meets_threshold(result: BenchmarkResult) -> bool:
    """Check the recipe's minimum improvement on held-out starts."""
    return result["mean_improvement"] >= result["minimum_improvement"]


def benchmark(algorithm: str, device: str, execution: str) -> None:
    """Compare trained and initial policies on held-out starts."""
    failures = []
    for result in benchmark_results(device, execution, algorithm=algorithm):
        report = json.dumps(result, allow_nan=False)
        sys.stdout.write(report + "\n")
        if not meets_threshold(result):
            failures.append(result["environment"])
    if failures:
        failed_tasks = ", ".join(failures)
        message = (
            f"{algorithm} missed the learning threshold on {failed_tasks}"
        )
        raise SystemExit(message)
