# Copyright (c) 2026 Duckietown contributors

"""Time-major rollout data for synchronous actor-critic learners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from duckietown_machine_learning._training import (
    _MIN_OBSERVATION_RANK,
    _require_actions,
    _require_tensor,
)

from ._policy import _LOG_PROBABILITY

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["PolicySample", "RolloutBatch", "_advantages", "_rollout_tensors"]


@dataclass(frozen=True, slots=True)
class PolicySample:
    """Behavior actions, log probabilities, and values."""

    actions: Tensor
    log_probabilities: Tensor
    values: Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class RolloutBatch:
    """Record a contiguous (time, replicas) rollout before optimizing.

    Keep the behavior policy unchanged during collection. Scalar fields
    have shape (time, replicas); observations and continuous actions
    append their feature dimensions. A time-limit row uses its final
    observation. Mark reset-only rows false in valid.
    """

    observations: Tensor
    actions: Tensor
    rewards: Tensor
    next_observations: Tensor
    terminated: Tensor
    truncated: Tensor
    valid: Tensor
    log_probabilities: Tensor
    values: Tensor


def _rollout_tensors(
    batch: RolloutBatch,
    action_size: int,
    device: torch.device,
    *,
    discrete: bool,
) -> tuple[TensorDict, tuple[Tensor, ...]]:
    if (
        batch.observations.ndim < _MIN_OBSERVATION_RANK + 1
        or 0 in batch.observations.shape[:2]
    ):
        message = "A rollout needs time, replica, and observation dimensions"
        raise ValueError(message)
    batch_shape = tuple(batch.observations.shape[:2])
    observation_shape = tuple(batch.observations.shape)
    _require_tensor(
        batch.observations,
        "observations",
        observation_shape,
        torch.float32,
    )
    _require_tensor(
        batch.next_observations,
        "next_observations",
        observation_shape,
        torch.float32,
    )
    action_shape = batch_shape if discrete else (*batch_shape, action_size)
    _require_tensor(
        batch.actions,
        "actions",
        action_shape,
        torch.long if discrete else torch.float32,
    )
    _require_tensor(batch.valid, "valid", batch_shape, torch.bool)
    for name in ("rewards", "log_probabilities", "values"):
        _require_tensor(getattr(batch, name), name, batch_shape, torch.float32)
    for name in ("terminated", "truncated"):
        _require_tensor(getattr(batch, name), name, batch_shape, torch.bool)
    # Get indices before moving the CPU collector's flags. Reuse them
    # for every field instead of redoing boolean indexing on the device.
    valid_rows = batch.valid.nonzero(as_tuple=True)
    if valid_rows[0].numel() == 0:
        message = "The rollout has no action transitions"
        raise ValueError(message)
    action_device = batch.actions.device
    action_rows = tuple(
        index.to(action_device, non_blocking=action_device.type != "cpu")
        for index in valid_rows
    )
    valid_actions = batch.actions[action_rows]
    _require_actions(
        valid_actions,
        valid_actions.shape[0],
        action_size,
        discrete=discrete,
    )
    non_blocking = device.type != "cpu"
    rollout = TensorDict(
        {
            "observation": batch.observations,
            "action": batch.actions,
            "reward": batch.rewards,
            "next_observation": batch.next_observations,
            "terminated": batch.terminated,
            "truncated": batch.truncated,
            "valid": batch.valid,
            _LOG_PROBABILITY: batch.log_probabilities,
            "behavior_value": batch.values,
        },
        batch_size=batch_shape,
        device=device,
        non_blocking=non_blocking,
    )
    rollout = rollout.detach()
    if action_device == rollout["action"].device:
        return rollout, action_rows
    device_rows = tuple(
        index.to(device, non_blocking=non_blocking) for index in valid_rows
    )
    return rollout, device_rows


def _advantages(
    rollout: TensorDict,
    next_values: Tensor,
    *,
    gamma: float,
    trace_decay: float,
) -> Tensor:
    valid = rollout["valid"]
    terminated = rollout["terminated"]
    ended = terminated | rollout["truncated"]
    # Truncation bootstraps; both episode boundaries stop the trace.
    bootstrap = next_values.masked_fill(terminated, 0)
    residuals = (
        rollout["reward"] + gamma * bootstrap - rollout["behavior_value"]
    )
    advantages = torch.zeros_like(residuals)
    trace = torch.zeros_like(next_values[0])
    for step in range(rollout.shape[0] - 1, -1, -1):
        continuation = trace.masked_fill(ended[step], 0)
        trace = residuals[step] + gamma * trace_decay * continuation
        trace = trace.masked_fill(~valid[step], 0)
        advantages[step] = trace
    return advantages
