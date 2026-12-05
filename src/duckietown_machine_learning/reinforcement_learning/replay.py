"""One-step replay data for off-policy learners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

import torch
from tensordict import TensorDict
from torch import Tensor, nn

from duckietown_machine_learning._training import (
    _observation_batch_size,
    _require_actions,
    _require_positive,
    _require_probability,
    _require_tensor,
)

__all__ = [
    "ReplayBatch",
    "_BoundedActor",
    "_ScalarCritic",
    "_TwinCriticConfig",
    "_replay_transitions",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class ReplayBatch:
    """A minibatch of actual action transitions, not autoreset rows.

    Observations, next observations, and rewards use FP32. Actions are
    FP32 in [-1, 1] with shape (batch, action_size), or zero-based int64
    indices with shape (batch,) for discrete algorithms. Rewards and
    boolean episode flags have shape (batch,). Use the action step's
    final observation to bootstrap at time limits.
    """

    observations: Tensor
    actions: Tensor
    rewards: Tensor
    next_observations: Tensor
    terminated: Tensor
    truncated: Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class _TwinCriticConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4

    def __post_init__(self) -> None:
        _require_probability(self.gamma, "gamma")
        _require_probability(self.tau, "tau")
        _require_positive(self.tau, "tau")
        _require_positive(self.actor_learning_rate, "actor_learning_rate")
        _require_positive(self.critic_learning_rate, "critic_learning_rate")


def _replay_transitions(
    batch: ReplayBatch,
    action_size: int,
    device: torch.device,
    *,
    discrete: bool = False,
) -> TensorDict:
    batch_size = _observation_batch_size(batch.observations)
    _require_tensor(
        batch.next_observations,
        "next_observations",
        tuple(batch.observations.shape),
        torch.float32,
    )
    if discrete:
        _require_actions(batch.actions, batch_size, action_size, discrete=True)
    else:
        _require_tensor(
            batch.actions,
            "actions",
            (batch_size, action_size),
            torch.float32,
        )
        magnitudes = batch.actions.abs()
        within_bounds = magnitudes.le(1)
        if not within_bounds.all():
            message = "Replay actions must be finite and normalized to [-1, 1]"
            raise ValueError(message)
    _require_tensor(batch.rewards, "rewards", (batch_size,), torch.float32)
    _require_tensor(batch.terminated, "terminated", (batch_size,), torch.bool)
    _require_tensor(batch.truncated, "truncated", (batch_size,), torch.bool)
    terminated = batch.terminated.unsqueeze(-1)
    truncated = batch.truncated.unsqueeze(-1)
    rewards = batch.rewards.unsqueeze(-1)
    transitions = TensorDict(
        {
            "observation": batch.observations,
            "action": batch.actions,
            ("next", "observation"): batch.next_observations,
            ("next", "reward"): rewards,
            ("next", "terminated"): terminated,
            ("next", "truncated"): truncated,
            ("next", "done"): terminated | truncated,
        },
        batch_size=[batch_size],
    )
    # Replay is fixed data, even if its producer used autograd.
    transitions = transitions.detach()
    return transitions.to(device)


class _BoundedActor(nn.Module):
    def __init__(self, model: nn.Module, action_dimension: int) -> None:
        super().__init__()
        self.model = model
        self.action_dimension = action_dimension

    @override
    def forward(self, observations: Tensor) -> Tensor:
        unbounded_actions: Tensor = self.model(observations)
        _require_tensor(
            unbounded_actions,
            "actor output",
            (observations.shape[0], self.action_dimension),
            torch.float32,
        )
        finite_actions = unbounded_actions.isfinite()
        if not finite_actions.all():
            message = "The actor produced non-finite action outputs"
            raise FloatingPointError(message)
        # Keep the action bound differentiable for the actor update.
        return unbounded_actions.tanh()


class _ScalarCritic(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    @override
    def forward(self, observations: Tensor, actions: Tensor) -> Tensor:
        values: Tensor = self.model(observations, actions)
        _require_tensor(
            values,
            "critic output",
            (observations.shape[0], 1),
            torch.float32,
        )
        return values
