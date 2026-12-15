"""Shared tensor, optimizer, and checkpoint contracts for learners."""

from __future__ import annotations

import math
from contextvars import ContextVar
from copy import deepcopy
from typing import TYPE_CHECKING, TypedDict

import torch
from torch import Tensor, nn
from torch.nn.utils import get_total_norm

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.optim import Optimizer

__all__ = [
    "_MIN_OBSERVATION_RANK",
    "TrainingState",
    "_Learner",
    "_observation_batch_size",
    "_optimize",
    "_require_actions",
    "_require_models",
    "_require_positive",
    "_require_probability",
    "_require_tensor",
]

_MIN_OBSERVATION_RANK = 2
_observe_optimizer: ContextVar[
    Callable[[Optimizer, dict[str, float], Tensor], None] | None
] = ContextVar("observe_optimizer", default=None)


class TrainingState(TypedDict):
    """Model, optimizer, and update count for a matching learner."""

    configuration: dict[str, int | float | bool]
    objective: dict[str, object]
    optimizer: dict[str, object]
    updates: int


def _require_tensor(
    tensor: Tensor,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    if not isinstance(tensor, Tensor):
        message = f"{name} must be a torch.Tensor"
        raise TypeError(message)
    if tensor.shape != shape or tensor.dtype != dtype:
        message = (
            f"{name} must have shape {shape} and dtype {dtype}; "
            f"got {tuple(tensor.shape)} and {tensor.dtype}"
        )
        raise ValueError(message)


def _observation_batch_size(observations: Tensor) -> int:
    if not isinstance(observations, Tensor):
        message = "observations must be a torch.Tensor"
        raise TypeError(message)
    if (
        observations.ndim < _MIN_OBSERVATION_RANK
        or observations.shape[0] == 0
        or observations.dtype != torch.float32
    ):
        message = "observations must be a nonempty batched FP32 tensor"
        raise ValueError(message)
    return observations.shape[0]


def _require_actions(
    actions: Tensor,
    batch_size: int,
    action_size: int,
    *,
    discrete: bool,
    name: str = "actions",
) -> None:
    if discrete:
        _require_tensor(actions, name, (batch_size,), torch.long)
        if not ((actions >= 0) & (actions < action_size)).all():
            message = f"{name} must be indices in [0, {action_size})"
            raise ValueError(message)
    else:
        _require_tensor(
            actions,
            name,
            (batch_size, action_size),
            torch.float32,
        )
        magnitudes = actions.abs()
        within_bounds = magnitudes.le(1)
        if not within_bounds.all():
            message = f"{name} must be finite and normalized to [-1, 1]"
            raise ValueError(message)


def _require_probability(value: float, name: str) -> None:
    if not 0 <= value <= 1:
        message = f"{name} must be in [0, 1]"
        raise ValueError(message)


def _require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        message = f"{name} must be finite and positive"
        raise ValueError(message)


def _require_models(actor: nn.Module, critic: nn.Module) -> None:
    actor_parameters = actor.parameters()
    actor_parameter_set = set(actor_parameters)
    critic_parameters = critic.parameters()
    if actor_parameter_set.intersection(critic_parameters):
        message = "The actor and critic must not share parameters"
        raise ValueError(message)
    actor_parameter_flags = (
        parameter.requires_grad for parameter in actor.parameters()
    )
    if any(actor_parameter_flags):
        critic_parameter_flags = (
            parameter.requires_grad for parameter in critic.parameters()
        )
        if any(critic_parameter_flags):
            return
    message = "Both the actor and critic must have trainable parameters"
    raise ValueError(message)


def _optimize(
    optimizer: Optimizer, *losses: Tensor, names: tuple[str, ...],
) -> list[float]:
    stacked_losses = torch.stack(losses)
    detached_losses = stacked_losses.detach()
    values = detached_losses.tolist()
    if not all(map(math.isfinite, values)):
        message = "Training losses are not finite"
        raise FloatingPointError(message)
    optimizer.zero_grad(set_to_none=True)
    total_loss = stacked_losses.sum()
    total_loss.backward()
    gradients = (
        gradient
        for group in optimizer.param_groups
        for parameter in group["params"]
        if (gradient := parameter.grad) is not None
    )
    gradient_norm = get_total_norm(gradients, norm_type=math.inf)
    if not gradient_norm.isfinite():
        message = "Training gradients are not finite"
        raise FloatingPointError(message)
    optimizer.step()
    observer = _observe_optimizer.get()
    if observer is not None:
        named_losses = dict(zip(names, values, strict=True))
        observer(optimizer, named_losses, gradient_norm)
    return values


class _Learner[Objective: nn.Module]:
    def __init__(
        self,
        objective: Objective,
        optimizer: Optimizer,
        configuration: dict[str, int | float | bool],
    ) -> None:
        self._objective = objective
        self._optimizer = optimizer
        self._configuration = configuration
        self._updates = 0

    def state_dict(self) -> TrainingState:
        """Return live state. Serialize it to keep a snapshot."""
        return {
            "configuration": self._configuration.copy(),
            "objective": self._objective.state_dict(),
            "optimizer": self._optimizer.state_dict(),
            "updates": self._updates,
        }

    def load_state_dict(self, state: TrainingState) -> None:
        """Restore model and optimizer state for matching settings."""
        if state["configuration"] != self._configuration:
            message = "Checkpoint configuration must match the learner"
            raise ValueError(message)
        self._objective.load_state_dict(state["objective"])
        optimizer_state = deepcopy(state["optimizer"])
        self._optimizer.load_state_dict(optimizer_state)
        self._updates = state["updates"]
