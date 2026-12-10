# Copyright (c) 2026 Duckietown contributors

"""Deep deterministic policy gradient (DDPG).

Train a deterministic policy for continuous control from replay. Both
gradients use the same pre-step weights. Unlike the paper's experimental
setup, optional exploration uses Gaussian noise, running statistics stay
fixed, and the critic uses no weight decay. The default target update
rate is 0.005 rather than 0.001.

References:
    - Lillicrap et al., Continuous Control with Deep Reinforcement
      Learning: https://arxiv.org/abs/1509.02971
    - Silver et al., Deterministic Policy Gradient Algorithms:
      https://proceedings.mlr.press/v32/silver14.html

"""

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import TypedDict

import torch
from tensordict.nn import TensorDictModule
from torch import Tensor, nn
from torch.optim import Adam
from torchrl.objectives import DDPGLoss, SoftUpdate, ValueEstimators

from duckietown_machine_learning._training import (
    _optimize,
    _require_models,
)

from .replay import (
    ReplayBatch,
    _BoundedActor,
    _replay_transitions,
    _ScalarCritic,
)

__all__ = ["DDPG", "DDPGBatch", "DDPGConfig", "DDPGLosses", "DDPGState"]


@dataclass(frozen=True, slots=True, kw_only=True)
class DDPGBatch(ReplayBatch):
    """A batch of one-step transitions sampled uniformly from replay.

    Observations are batched FP32 tensors with matching shapes. For an
    ended episode, pass the actual final observation, not the reset
    observation. Use the executed FP32 actions in [-1, 1] with shape
    (batch, action_dim). FP32 rewards and boolean flags have shape
    (batch,). Do not include reset-only rows.
    """


@dataclass(frozen=True, slots=True, kw_only=True)
class DDPGConfig:
    """Discount, target update rate, and Adam learning rates."""

    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3

    def __post_init__(self) -> None:
        """Validate the training hyperparameters."""
        if not 0 <= self.gamma <= 1:
            message = "gamma must be in [0, 1]"
            raise ValueError(message)
        if not 0 < self.tau <= 1:
            message = "tau must be in (0, 1]"
            raise ValueError(message)
        for rate in (self.actor_lr, self.critic_lr):
            if not math.isfinite(rate) or rate <= 0:
                message = "Learning rates must be finite and positive"
                raise ValueError(message)


@dataclass(frozen=True, slots=True)
class DDPGLosses:
    """Mean policy and critic losses before the optimizer step."""

    actor_loss: float
    critic_loss: float


class DDPGState(TypedDict):
    """Training state for a learner with matching models and actions."""

    action_dim: int
    tau: float
    objective: dict[str, object]
    optimizer: dict[str, object]


class DDPG:
    """Learn a deterministic continuous policy from replay.

    The actor maps batched observations to unbounded FP32 outputs
    of shape (batch, action_dim). The critic takes observations and
    actions in [-1, 1] and returns FP32 values of shape (batch, 1).
    The learner owns the initialized models; they must not share
    parameters. Both run in evaluation mode even during updates so
    stochastic layers and running buffers are fixed. Parameter gradients
    are still computed.
    """

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        action_dim: int,
        *,
        device: str | torch.device = "cpu",
        config: DDPGConfig | None = None,
    ) -> None:
        """Initialize the learner and its delayed target networks."""
        if action_dim <= 0:
            message = "action_dim must be positive"
            raise ValueError(message)
        _require_models(actor, critic)

        config = config if config is not None else DDPGConfig()
        self._device = torch.device(device)
        self._action_dimension = action_dim
        self._tau = config.tau
        bounded_actor = _BoundedActor(actor, action_dim)
        self._actor = bounded_actor.to(
            device=self._device,
            dtype=torch.float32,
        )
        scalar_critic = _ScalarCritic(critic)
        scalar_critic = scalar_critic.to(
            device=self._device,
            dtype=torch.float32,
        )
        # TorchRL keeps functional networks outside its module tree.
        self._actor.eval()
        scalar_critic.eval()
        actor_network = TensorDictModule(
            self._actor,
            ["observation"],
            ["action"],
        )
        critic_network = TensorDictModule(
            scalar_critic,
            ["observation", "action"],
            ["state_action_value"],
        )
        # Separate targets give the critic a slowly changing reference.
        objective = DDPGLoss(
            actor_network,
            critic_network,
            loss_function="l2",
            delay_actor=True,
            delay_value=True,
        )
        self._objective = objective.eval()
        discount = float(config.gamma)
        self._objective.make_value_estimator(
            ValueEstimators.TD0,
            gamma=discount,
        )
        self._target_update = SoftUpdate(self._objective, tau=config.tau)
        actor_parameters = self._actor.parameters()
        critic_parameters = scalar_critic.parameters()
        self._optimizer = Adam(
            [
                {"params": actor_parameters, "lr": config.actor_lr},
                {"params": critic_parameters, "lr": config.critic_lr},
            ],
        )

    def act(self, observations: Tensor, *, noise_std: float = 0.0) -> Tensor:
        """Return batched actions on the learner device in [-1, 1].

        Add Gaussian exploration noise and then clip to the bounds.
        Use noise_std=0 for deterministic inference.
        """
        return self._actor.act(observations, self._device, noise_std)

    def update(self, batch: ReplayBatch) -> DDPGLosses:
        """Update both online models and their delayed targets."""
        transitions = _replay_transitions(
            batch,
            self._action_dimension,
            self._device,
        )

        # Regress toward the delayed target. The actor maximizes the
        # online critic's score without updating its weights.
        losses = self._objective(transitions)
        loss_values = _optimize(
            self._optimizer,
            losses["loss_actor"],
            losses["loss_value"],
        )
        self._target_update.step()
        return DDPGLosses(*loss_values)

    def state_dict(self) -> DDPGState:
        """Return live weights, targets, and optimizer state."""
        return {
            "action_dim": self._action_dimension,
            "tau": self._tau,
            "objective": self._objective.state_dict(),
            "optimizer": self._optimizer.state_dict(),
        }

    def load_state_dict(self, state: DDPGState) -> None:
        """Restore training with matching models and tau."""
        if (
            state["action_dim"] != self._action_dimension
            or state["tau"] != self._tau
        ):
            message = "Checkpoint action_dim and tau must match the learner"
            raise ValueError(message)
        self._objective.load_state_dict(state["objective"])
        optimizer_state = deepcopy(state["optimizer"])
        self._optimizer.load_state_dict(optimizer_state)
