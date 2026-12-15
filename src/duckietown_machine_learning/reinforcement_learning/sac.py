"""Soft actor-critic for continuous actions (SAC v2).

Use twin critics and automatic temperature tuning without a separate
value network.

References:
    - Haarnoja et al., Soft Actor-Critic Algorithms and Applications:
      https://arxiv.org/abs/1812.05905
    - Haarnoja et al., Soft Actor-Critic: Off-Policy Maximum Entropy
      Deep Reinforcement Learning with a Stochastic Actor (original):
      https://proceedings.mlr.press/v80/haarnoja18b.html

"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, override

import torch
from tensordict.nn import TensorDictModule
from torch.optim import Adam
from torchrl.objectives import SACLoss, SoftUpdate, ValueEstimators

from duckietown_machine_learning._training import (
    _Learner,
    _observation_batch_size,
    _optimize,
    _require_models,
    _require_positive,
)

from ._policy import (
    _deterministic_action,
    _policy_distribution,
    _probabilistic_actor,
)
from .replay import _replay_transitions, _ScalarCritic, _TwinCriticConfig

if TYPE_CHECKING:
    from torch import Tensor, nn

    from .replay import ReplayBatch


@dataclass(frozen=True, slots=True, kw_only=True)
class SACConfig(_TwinCriticConfig):
    """Learning rates, discount, target rate and initial temperature."""

    temperature_learning_rate: float = 3e-4
    initial_temperature: float = 1.0

    @override
    def __post_init__(self) -> None:
        super(SACConfig, self).__post_init__()
        _require_positive(
            self.temperature_learning_rate,
            "temperature_learning_rate",
        )
        _require_positive(self.initial_temperature, "initial_temperature")


@dataclass(frozen=True, slots=True)
class SACLosses:
    """Actor, twin-critic, and temperature losses for an update."""

    actor_loss: float
    critic_loss: float
    temperature_loss: float


class SAC(_Learner[SACLoss]):
    """Learn a squashed Gaussian policy from replay.

    The actor outputs means followed by raw scales, two outputs per
    action. The critic takes observations and actions and produces
    one value per row. TorchRL initializes two independently trainable
    critics from the supplied model. Models run in evaluation mode.
    """

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        action_size: int,
        *,
        device: str | torch.device = "cpu",
        config: SACConfig | None = None,
    ) -> None:
        """Build a policy with twin critics and learned temperature."""
        if action_size <= 0:
            message = "action_size must be positive"
            raise ValueError(message)
        _require_models(actor, critic)
        settings = config if config is not None else SACConfig()
        self._device = torch.device(device)
        self._action_size = action_size
        actor = actor.to(device=self._device, dtype=torch.float32)
        policy = _probabilistic_actor(actor, action_size, discrete=False)
        self._actor = policy.eval()
        critic = critic.to(device=self._device, dtype=torch.float32)
        scalar_critic = _ScalarCritic(critic)
        critic_network = TensorDictModule(
            scalar_critic,
            ["observation", "action"],
            ["state_action_value"],
        )
        critic_network = critic_network.eval()
        target_entropy = -float(action_size)
        objective = SACLoss(
            self._actor,
            critic_network,
            num_qvalue_nets=2,
            loss_function="l2",
            alpha_init=settings.initial_temperature,
            target_entropy=target_entropy,
        )
        objective = objective.eval()
        objective.make_value_estimator(
            ValueEstimators.TD0,
            gamma=settings.gamma,
        )
        objective.to(self._device)
        # Materialize the entropy target before the first checkpoint.
        _ = objective.target_entropy
        self._target_update = SoftUpdate(objective, tau=settings.tau)
        actor_parameters = objective.actor_network_params.parameters()
        critic_parameters = objective.qvalue_network_params.parameters()
        optimizer = Adam(
            [
                {
                    "params": actor_parameters,
                    "lr": settings.actor_learning_rate,
                },
                {
                    "params": critic_parameters,
                    "lr": settings.critic_learning_rate,
                },
                {
                    "params": [objective.log_alpha],
                    "lr": settings.temperature_learning_rate,
                },
            ],
        )
        configuration = asdict(settings)
        super().__init__(
            objective,
            optimizer,
            configuration | {"action_size": action_size},
        )

    @torch.no_grad()
    def act(self, observations: Tensor, *, explore: bool = False) -> Tensor:
        """Return deterministic actions or sample for exploration."""
        _observation_batch_size(observations)
        observations = observations.to(self._device)
        distribution = _policy_distribution(self._actor, observations)
        return (
            distribution.sample()
            if explore
            else _deterministic_action(distribution)
        )

    def update(self, batch: ReplayBatch) -> SACLosses:
        """Update the policy, critics, temperature, and targets."""
        transitions = _replay_transitions(
            batch,
            self._action_size,
            self._device,
        )
        # Bootstrap from the lower target Q minus alpha times log pi.
        # TorchRL tunes log(alpha) with a target-entropy surrogate.
        losses = self._objective(transitions)
        values = _optimize(
            self._optimizer,
            losses["loss_actor"],
            losses["loss_qvalue"],
            losses["loss_alpha"],
            names=("actor", "critic", "temperature"),
        )
        self._target_update.step()
        self._updates += 1
        return SACLosses(*values)
