"""Shared rollout updates for PPO and A2C."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, override

import torch
from tensordict.nn import TensorDictModule
from torch.optim import Adam
from torchrl.objectives import A2CLoss, ClipPPOLoss

from duckietown_machine_learning._training import (
    _Learner,
    _observation_batch_size,
    _optimize,
    _require_models,
    _require_positive,
    _require_probability,
)

from ._policy import (
    _LOG_PROBABILITY,
    _deterministic_action,
    _policy_distribution,
    _PolicyOutputs,
    _probabilistic_actor,
)
from .rollout import PolicySample, _advantages, _rollout_tensors

if TYPE_CHECKING:
    from tensordict import TensorDict
    from torch import Tensor, nn

    from .rollout import RolloutBatch

__all__ = ["OnPolicyConfig", "OnPolicyLosses", "PPOConfig", "_OnPolicy"]


@dataclass(frozen=True, slots=True, kw_only=True)
class OnPolicyConfig:
    """Shared discount, trace decay, and optimization settings."""

    gamma: float = 0.99
    trace_decay: float = 0.95
    learning_rate: float = 3e-4
    entropy_coefficient: float = 0.01
    critic_coefficient: float = 0.5

    def __post_init__(self) -> None:
        _require_probability(self.gamma, "gamma")
        _require_probability(self.trace_decay, "trace_decay")
        _require_positive(self.learning_rate, "learning_rate")
        _require_positive(self.critic_coefficient, "critic_coefficient")
        if (
            not math.isfinite(self.entropy_coefficient)
            or self.entropy_coefficient < 0
        ):
            message = "entropy_coefficient must be finite and nonnegative"
            raise ValueError(message)


@dataclass(frozen=True, slots=True, kw_only=True)
class PPOConfig(OnPolicyConfig):
    """Clipping and minibatch reuse settings for PPO-Clip."""

    clip_epsilon: float = 0.2
    epochs: int = 4
    minibatch_size: int = 64

    @override
    def __post_init__(self) -> None:
        super(PPOConfig, self).__post_init__()
        if not 0 < self.clip_epsilon < 1:
            message = "clip_epsilon must be in (0, 1)"
            raise ValueError(message)
        if self.epochs < 1 or self.minibatch_size < 1:
            message = "epochs and minibatch_size must be positive"
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class OnPolicyLosses:
    """Mean policy, weighted value, and entropy losses."""

    policy_loss: float
    critic_loss: float
    entropy_loss: float
    updates: int


class _OnPolicy(_Learner[A2CLoss | ClipPPOLoss]):
    def __init__(  # noqa: PLR0913
        self,
        actor: nn.Module,
        critic: nn.Module,
        action_size: int,
        *,
        discrete: bool,
        device: str | torch.device,
        settings: OnPolicyConfig,
    ) -> None:
        if action_size < (2 if discrete else 1):
            message = "Use at least two discrete or one continuous action"
            raise ValueError(message)
        _require_models(actor, critic)
        self._settings = settings
        self._discrete = discrete
        self._action_size = action_size
        self._device = torch.device(device)
        actor = actor.to(device=self._device, dtype=torch.float32)
        policy = _probabilistic_actor(
            actor,
            action_size,
            discrete=discrete,
        )
        self._actor = policy.eval()
        critic = critic.to(device=self._device, dtype=torch.float32)
        value_model = _PolicyOutputs(critic, 1)
        self._critic = value_model.eval()
        value_network = TensorDictModule(
            self._critic,
            ["observation"],
            ["state_value"],
        )
        if isinstance(settings, PPOConfig):
            objective = ClipPPOLoss(
                self._actor,
                value_network,
                clip_epsilon=settings.clip_epsilon,
                entropy_coef=settings.entropy_coefficient,
                critic_coef=settings.critic_coefficient,
                loss_critic_type="l2",
                functional=False,
            )
        else:
            objective = A2CLoss(
                self._actor,
                value_network,
                entropy_coef=settings.entropy_coefficient,
                critic_coef=settings.critic_coefficient,
                loss_critic_type="l2",
                functional=False,
            )
        objective.set_keys(sample_log_prob=_LOG_PROBABILITY)
        parameters = objective.parameters()
        optimizer = Adam(parameters, lr=settings.learning_rate)
        objective = objective.eval()
        configuration = asdict(settings)
        super().__init__(
            objective,
            optimizer,
            configuration | {"action_size": action_size, "discrete": discrete},
        )

    @torch.no_grad()
    def act(self, observations: Tensor) -> Tensor:
        """Return deterministic actions for evaluation."""
        _observation_batch_size(observations)
        observations = observations.to(self._device)
        distribution = _policy_distribution(self._actor, observations)
        return _deterministic_action(distribution)

    @torch.no_grad()
    def sample(self, observations: Tensor) -> PolicySample:
        """Sample and score the exact action that will be executed."""
        _observation_batch_size(observations)
        observations = observations.to(self._device)
        distribution = _policy_distribution(self._actor, observations)
        actions = distribution.sample()
        log_probabilities = distribution.log_prob(actions)
        values = self._critic(observations)
        values = values.squeeze(-1)
        return PolicySample(actions, log_probabilities, values)

    @torch.no_grad()
    def _learning_batch(self, batch: RolloutBatch) -> TensorDict:
        rollout = _rollout_tensors(
            batch,
            self._action_size,
            self._device,
            discrete=self._discrete,
        )
        valid = rollout["valid"]
        bootstrap_mask = valid & ~rollout["terminated"]
        next_values = torch.zeros_like(rollout["reward"])
        if bootstrap_mask.any():
            bootstrap_values = self._critic(
                rollout["next_observation"][bootstrap_mask],
            )
            next_values[bootstrap_mask] = bootstrap_values.squeeze(-1)
        advantages = _advantages(
            rollout,
            next_values,
            gamma=self._settings.gamma,
            trace_decay=self._settings.trace_decay,
        )[valid]
        learning_batch = rollout[valid].select(
            "observation",
            "action",
            _LOG_PROBABILITY,
        )
        value_targets = advantages + rollout["behavior_value"][valid]
        if isinstance(self._settings, PPOConfig) and advantages.numel() > 1:
            # Normalize only valid transitions, once before reuse.
            mean_advantage = advantages.mean()
            centered_advantages = advantages - mean_advantage
            scale = advantages.std(correction=0)
            scale = scale.clamp_min(1e-8)
            advantages = centered_advantages / scale
        advantages = advantages.unsqueeze(-1)
        learning_batch = learning_batch.set("advantage", advantages)
        value_targets = value_targets.unsqueeze(-1)
        return learning_batch.set("value_target", value_targets)

    def _learn(self, batch: TensorDict) -> tuple[float, float, float]:
        losses = self._objective(batch)
        zero_entropy_loss = losses["loss_objective"].new_zeros(())
        entropy_loss = losses.get("loss_entropy", zero_entropy_loss)
        policy, critic, entropy = _optimize(
            self._optimizer,
            losses["loss_objective"],
            losses["loss_critic"],
            entropy_loss,
        )
        self._updates += 1
        return policy, critic, entropy

    def update(self, batch: RolloutBatch) -> OnPolicyLosses:
        """Compute advantages, then optimize on this rollout."""
        learning_batch = self._learning_batch(batch)
        settings = self._settings
        if not isinstance(settings, PPOConfig):
            policy, critic, entropy = self._learn(learning_batch)
            return OnPolicyLosses(policy, critic, entropy, 1)

        # Reuse actions and their behavior log probabilities.
        policy_total = critic_total = entropy_total = 0.0
        updates = 0
        for _ in range(settings.epochs):
            indices = torch.randperm(
                learning_batch.shape[0],
                device=self._device,
            )
            for minibatch_indices in indices.split(settings.minibatch_size):
                policy, critic, entropy = self._learn(
                    learning_batch[minibatch_indices],
                )
                policy_total += policy
                critic_total += critic
                entropy_total += entropy
                updates += 1
        return OnPolicyLosses(
            policy_total / updates,
            critic_total / updates,
            entropy_total / updates,
            updates,
        )
