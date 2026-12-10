# Copyright (c) 2026 Duckietown contributors

"""Supervised behavioral cloning from expert-labeled observations.

Regress continuous actions or classify discrete actions without Gym.

References:
    - Pomerleau, ALVINN: An Autonomous Land Vehicle in a Neural Network
      (early example of supervised imitation for driving):
      https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.nn.functional import cross_entropy, mse_loss
from torch.optim import Adam

from duckietown_machine_learning._training import (
    _Learner,
    _observation_batch_size,
    _optimize,
    _require_actions,
    _require_positive,
    _require_tensor,
)

if TYPE_CHECKING:
    from torch import Tensor, nn


@dataclass(frozen=True, slots=True, kw_only=True)
class DemonstrationBatch:
    """FP32 observations with normalized actions or class indices."""

    observations: Tensor
    actions: Tensor


class BehavioralCloning(_Learner["nn.Module"]):
    """Fit a policy to expert actions using labeled observations.

    The model outputs one unbounded value per action component or
    discrete class. For continuous actions, the model is squashed
    before both regression and inference.
    """

    def __init__(
        self,
        model: nn.Module,
        action_size: int,
        *,
        discrete: bool = False,
        device: str | torch.device = "cpu",
        learning_rate: float = 1e-3,
    ) -> None:
        """Fit a model with one output per action component or class."""
        if action_size < (2 if discrete else 1):
            message = "Use at least two discrete or one continuous action"
            raise ValueError(message)
        _require_positive(learning_rate, "learning_rate")
        self._device = torch.device(device)
        self._action_size = action_size
        self._discrete = discrete
        model = model.to(device=self._device, dtype=torch.float32)
        model = model.eval()
        parameters = model.parameters()
        optimizer = Adam(parameters, lr=learning_rate)
        super().__init__(
            model,
            optimizer,
            {
                "action_size": action_size,
                "discrete": discrete,
                "learning_rate": learning_rate,
            },
        )

    def _outputs(self, observations: Tensor) -> Tensor:
        batch_size = _observation_batch_size(observations)
        observations = observations.detach()
        observations = observations.to(self._device)
        outputs: Tensor = self._objective(observations)
        _require_tensor(
            outputs,
            "policy output",
            (batch_size, self._action_size),
            torch.float32,
        )
        finite_outputs = outputs.isfinite()
        if not finite_outputs.all():
            message = "The policy produced non-finite outputs"
            raise FloatingPointError(message)
        return outputs

    def _validate_demonstrations(self, batch: DemonstrationBatch) -> None:
        batch_size = _observation_batch_size(batch.observations)
        _require_actions(
            batch.actions,
            batch_size,
            self._action_size,
            discrete=self._discrete,
            name="Expert actions",
        )

    def _loss(self, batch: DemonstrationBatch) -> Tensor:
        self._validate_demonstrations(batch)
        outputs = self._outputs(batch.observations)
        expert_actions = batch.actions.detach()
        expert_actions = expert_actions.to(self._device)
        if self._discrete:
            return cross_entropy(outputs, expert_actions)
        actions = outputs.tanh()
        return mse_loss(actions, expert_actions)

    @torch.no_grad()
    def act(self, observations: Tensor) -> Tensor:
        """Return a greedy class or a bounded continuous action."""
        outputs = self._outputs(observations)
        return outputs.argmax(dim=-1) if self._discrete else outputs.tanh()

    def update(self, batch: DemonstrationBatch) -> float:
        """Take one supervised step and return its loss."""
        batch_loss = self._loss(batch)
        (loss,) = _optimize(self._optimizer, batch_loss)
        self._updates += 1
        return loss

    @torch.no_grad()
    def evaluate(self, batch: DemonstrationBatch) -> float:
        """Measure prediction loss without changing the model."""
        loss = self._loss(batch)
        return loss.item()
