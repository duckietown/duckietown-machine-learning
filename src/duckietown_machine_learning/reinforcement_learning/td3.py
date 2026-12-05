"""Twin delayed deep deterministic policy gradient (TD3).

Use twin critics, delayed policy updates, and target policy smoothing.

References:
    Fujimoto et al., Addressing Function Approximation Error in
    Actor-Critic Methods:
    https://proceedings.mlr.press/v80/fujimoto18a.html

"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, override

import torch
from tensordict.nn import TensorDictModule
from torch.optim import Adam
from torchrl.objectives import SoftUpdate, TD3Loss, ValueEstimators

from duckietown_machine_learning._training import (
    _Learner,
    _observation_batch_size,
    _optimize,
    _require_models,
    _require_positive,
)

from .replay import (
    _BoundedActor,
    _replay_transitions,
    _ScalarCritic,
    _TwinCriticConfig,
)

if TYPE_CHECKING:
    from torch import Tensor, nn

    from .replay import ReplayBatch


@dataclass(frozen=True, slots=True, kw_only=True)
class TD3Config(_TwinCriticConfig):
    """Discount, learning rates, target smoothing, and policy delay."""

    policy_delay: int = 2
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5

    @override
    def __post_init__(self) -> None:
        super(TD3Config, self).__post_init__()
        if self.policy_delay < 1:
            message = "policy_delay must be at least one critic update"
            raise ValueError(message)
        _require_positive(self.target_policy_noise, "target_policy_noise")
        _require_positive(self.target_noise_clip, "target_noise_clip")


@dataclass(frozen=True, slots=True)
class TD3Losses:
    """Critic loss and actor loss, if the policy was updated."""

    critic_loss: float
    actor_loss: float | None


class TD3(_Learner[TD3Loss]):
    """Learn a deterministic continuous policy with delayed updates.

    The actor gives unbounded outputs, squashed to [-1, 1]. The critic
    takes observations and actions and gives one value per row. TorchRL
    initializes two independently trainable critics from that model.
    Models use evaluation-mode forwards.
    """

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        action_size: int,
        *,
        device: str | torch.device = "cpu",
        config: TD3Config | None = None,
    ) -> None:
        """Build a deterministic actor with twin Q-functions."""
        if action_size <= 0:
            message = "action_size must be positive"
            raise ValueError(message)
        _require_models(actor, critic)
        settings = config if config is not None else TD3Config()
        self._device = torch.device(device)
        self._action_size = action_size
        self._policy_delay = settings.policy_delay
        bounded_actor = _BoundedActor(actor, action_size)
        bounded_actor = bounded_actor.to(
            device=self._device,
            dtype=torch.float32,
        )
        self._actor = bounded_actor.eval()
        actor_network = TensorDictModule(
            self._actor,
            ["observation"],
            ["action"],
        )
        critic = critic.to(device=self._device, dtype=torch.float32)
        scalar_critic = _ScalarCritic(critic)
        critic_network = TensorDictModule(
            scalar_critic,
            ["observation", "action"],
            ["state_action_value"],
        )
        critic_network = critic_network.eval()
        objective = TD3Loss(
            actor_network,
            critic_network,
            bounds=(-1.0, 1.0),
            num_qvalue_nets=2,
            policy_noise=settings.target_policy_noise,
            noise_clip=settings.target_noise_clip,
            loss_function="l2",
        )
        objective = objective.eval()
        objective.make_value_estimator(
            ValueEstimators.TD0,
            gamma=settings.gamma,
        )
        objective.to(self._device)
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
            ],
        )
        configuration = asdict(settings)
        super().__init__(
            objective,
            optimizer,
            configuration | {"action_size": action_size},
        )

    @torch.no_grad()
    def act(self, observations: Tensor, *, noise_std: float = 0.0) -> Tensor:
        """Return actions with optional Gaussian exploration."""
        _observation_batch_size(observations)
        if not math.isfinite(noise_std) or noise_std < 0:
            message = "noise_std must be finite and nonnegative"
            raise ValueError(message)
        observations = observations.to(self._device)
        actions = self._actor(observations)
        if noise_std > 0:
            noise = torch.randn_like(actions)
            noisy_actions = actions + noise_std * noise
            actions = noisy_actions.clamp(-1, 1)
        return actions

    def update(self, batch: ReplayBatch) -> TD3Losses:
        """Fit both critics and delay the actor and target updates."""
        transitions = _replay_transitions(
            batch,
            self._action_size,
            self._device,
        )
        # Fit critics to the lower target Q at a smoothed next action.
        critic_loss, _ = self._objective.value_loss(transitions)
        (critic_value,) = _optimize(self._optimizer, critic_loss)
        self._updates += 1
        if self._updates % self._policy_delay:
            return TD3Losses(critic_value, None)

        # The actor uses the updated first critic, not the minimum.
        actor_loss, _ = self._objective.actor_loss(transitions)
        (actor_value,) = _optimize(self._optimizer, actor_loss)
        self._target_update.step()
        return TD3Losses(critic_value, actor_value)
