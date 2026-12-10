# Copyright (c) 2026 Duckietown contributors

"""Test DDPG updates, continuous control, and checkpoint restoration."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, override

import pytest
import torch
from torch import nn

from duckietown_machine_learning.reinforcement_learning.ddpg import (
    DDPG,
    DDPGBatch,
    DDPGConfig,
)

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor


class _Critic(nn.Module):
    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    @override
    def forward(self, observations: Tensor, actions: Tensor) -> Tensor:
        flattened_observations = observations.flatten(start_dim=1)
        features = torch.cat((flattened_observations, actions), dim=-1)
        values: Tensor = self.network(features)
        return values


def _linear_models() -> tuple[nn.Linear, _Critic]:
    actor = nn.Linear(1, 1, bias=False)
    critic_head = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        actor.weight.zero_()
        critic_weights = torch.tensor([[1.0, 2.0]])
        critic_head.weight.copy_(critic_weights)
    return actor, _Critic(critic_head)


@pytest.fixture
def batch() -> DDPGBatch:
    """Provide one continuing, one terminated, and one truncated row."""
    observations = torch.ones(3, 1)
    actions = torch.tensor([[0.25], [0.5], [-0.5]])
    rewards = torch.tensor([1.0, 2.0, 3.0])
    next_observations = torch.tensor([[4.0], [5.0], [6.0]])
    terminated = torch.tensor([False, True, False])
    truncated = torch.tensor([False, False, True])
    return DDPGBatch(
        observations=observations,
        actions=actions,
        rewards=rewards,
        next_observations=next_observations,
        terminated=terminated,
        truncated=truncated,
    )


def test_update_bootstraps_and_soft_updates_targets(batch: DDPGBatch) -> None:
    """Check Bellman targets and both delayed networks."""
    actor, critic = _linear_models()
    gamma, tau = 0.5, 0.25
    config = DDPGConfig(gamma=gamma, tau=tau, actor_lr=0.1, critic_lr=0.1)
    learner = DDPG(actor, critic, 1, config=config)
    target_actor, target_critic = deepcopy((actor, critic))

    losses = learner.update(batch)
    torch.testing.assert_close(losses.actor_loss, -1.0)
    # Targets [3, 2, 6] vs. replay values [1.5, 2, 0].
    torch.testing.assert_close(losses.critic_loss, 12.75)
    actions = learner.act(batch.observations)
    expected_logits = torch.full((3, 1), 0.1)
    expected_actions = expected_logits.tanh()
    torch.testing.assert_close(actions, expected_actions)

    with torch.no_grad():
        for target, online in ((target_actor, actor), (target_critic, critic)):
            target_parameters = target.parameters()
            online_parameters = online.parameters()
            for target_parameter, online_parameter in zip(
                target_parameters,
                online_parameters,
                strict=True,
            ):
                target_parameter.copy_(
                    (1 - tau) * target_parameter + tau * online_parameter,
                )
        next_actions = target_actor(batch.next_observations)
        next_actions = next_actions.tanh()
        next_values = target_critic(
            batch.next_observations,
            next_actions,
        )
        next_values = next_values.squeeze(-1)
        expected = batch.rewards + gamma * (~batch.terminated) * next_values
        predicted = critic(batch.observations, batch.actions)
        predicted = predicted.squeeze(-1)
        squared_errors = (predicted - expected).square()
        mean_squared_error = squared_errors.mean()
        critic_loss = mean_squared_error.item()
    losses = learner.update(batch)
    torch.testing.assert_close(losses.critic_loss, critic_loss)


def test_update_treats_the_bellman_target_as_constant(
    batch: DDPGBatch,
) -> None:
    """Treat recorded rewards and next states as fixed data."""
    rewards = batch.rewards.requires_grad_()
    next_observations = batch.next_observations.requires_grad_()
    actor, critic = _linear_models()
    config = DDPGConfig(gamma=0.5)
    learner = DDPG(actor, critic, 1, config=config)

    losses = learner.update(batch)

    torch.testing.assert_close(losses.critic_loss, 12.75)
    if rewards.grad is not None or next_observations.grad is not None:
        pytest.fail("The Bellman target backpropagated into replay.")


def test_act_bounds_batched_actions() -> None:
    """Bound deterministic and exploratory actions for image inputs."""
    head = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        weights = torch.tensor([[2.0] * 4, [-2.0] * 4])
        head.weight.copy_(weights)
    flatten = nn.Flatten()
    actor = nn.Sequential(flatten, head)
    critic_head = nn.Linear(6, 1)
    critic = _Critic(critic_head)
    learner = DDPG(actor, critic, 2)
    observations = torch.ones(3, 1, 2, 2)
    logits = torch.tensor([[8.0, -8.0]])
    logits = logits.expand(3, -1)
    expected = logits.tanh()
    actions = learner.act(observations)
    torch.testing.assert_close(actions, expected)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        noise = torch.randn_like(expected)
        expected_noisy = (expected + noise * 2).clamp(-1, 1)
        torch.manual_seed(7)
        exploratory = learner.act(observations, noise_std=2.0)
    torch.testing.assert_close(exploratory, expected_noisy)


def test_act_rejects_overflowing_actor_outputs() -> None:
    """Reject infinite outputs instead of saturating actions."""
    actor, critic = _linear_models()
    with torch.no_grad():
        float_limits = torch.finfo(torch.float32)
        actor.weight.fill_(float_limits.max)
    learner = DDPG(actor, critic, 1)

    observations = torch.full((1, 1), 2.0)
    with pytest.raises(FloatingPointError, match="non-finite action outputs"):
        learner.act(observations)


def test_actor_and_critic_use_evaluation_mode(batch: DDPGBatch) -> None:
    """Keep dropout disabled for inference and gradient updates."""
    actor, critic = _linear_models()
    with torch.no_grad():
        actor.weight.fill_(1.0)
    critic_dropout = nn.Dropout(1.0)
    critic.network = nn.Sequential(critic_dropout, critic.network)
    actor_dropout = nn.Dropout(1.0)
    actor_with_dropout = nn.Sequential(actor_dropout, actor)
    learner = DDPG(actor_with_dropout, critic, 1)

    expected_actions = batch.observations.tanh()
    actions = learner.act(batch.observations)
    torch.testing.assert_close(actions, expected_actions)
    mean_value = (batch.observations + 2 * expected_actions).mean()
    expected_loss = -mean_value.item()
    losses = learner.update(batch)
    torch.testing.assert_close(losses.actor_loss, expected_loss)


def test_update_rejects_gradient_overflow(batch: DDPGBatch) -> None:
    """Keep weights unchanged when gradients overflow."""
    actor, _ = _linear_models()
    critic_head = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        weights = torch.tensor([[0.0, 2.0]])
        critic_head.weight.copy_(weights)
    critic = _Critic(critic_head)
    learner = DDPG(actor, critic, 1)
    float_limits = torch.finfo(torch.float32)
    observations = torch.full_like(batch.observations, float_limits.max)
    actions = torch.zeros_like(batch.actions)
    rewards = torch.zeros_like(batch.rewards)
    next_observations = torch.zeros_like(batch.next_observations)
    extreme = replace(
        batch,
        observations=observations,
        actions=actions,
        rewards=rewards,
        next_observations=next_observations,
    )

    with pytest.raises(FloatingPointError, match="gradients"):
        learner.update(extreme)
    expected_weights = torch.zeros_like(actor.weight)
    torch.testing.assert_close(actor.weight, expected_weights)


_OUT_OF_BOUNDS_ACTIONS = torch.full((3, 1), 1.1)
_REWARDS_WITH_EXTRA_DIMENSION = torch.ones(3, 1)
_NON_BOOLEAN_FLAGS = torch.zeros(3)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("actions", _OUT_OF_BOUNDS_ACTIONS, "Replay actions must be"),
        ("rewards", _REWARDS_WITH_EXTRA_DIMENSION, "rewards must have shape"),
        ("truncated", _NON_BOOLEAN_FLAGS, "truncated must have shape"),
    ],
)
def test_update_rejects_invalid_replay(
    batch: DDPGBatch,
    field: str,
    value: Tensor,
    message: str,
) -> None:
    """Reject invalid replay data before optimizing."""
    actor, critic = _linear_models()
    learner = DDPG(actor, critic, 1)
    invalid = replace(batch, **{field: value})
    with pytest.raises(ValueError, match=message):
        learner.update(invalid)


@pytest.mark.parametrize("via_disk", [False, True], ids=["memory", "file"])
def test_checkpoint_restores_training(
    batch: DDPGBatch,
    tmp_path: Path,
    *,
    via_disk: bool,
) -> None:
    """Restore the targets and Adam state, then repeat an update."""
    actor, critic = _linear_models()
    learner = DDPG(actor, critic, 1)
    learner.update(batch)
    state = learner.state_dict()
    if via_disk:
        checkpoint = tmp_path / "ddpg.pt"
        torch.save(state, checkpoint)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")

    new_actor, new_critic = _linear_models()
    restored = DDPG(new_actor, new_critic, 1)
    restored.load_state_dict(state)
    restored_actions = restored.act(batch.observations)
    original_actions = learner.act(batch.observations)
    torch.testing.assert_close(restored_actions, original_actions)

    followup = replace(batch, rewards=-batch.rewards)
    expected, actual = learner.update(followup), restored.update(followup)
    torch.testing.assert_close(actual.actor_loss, expected.actor_loss)
    torch.testing.assert_close(actual.critic_loss, expected.critic_loss)
    for new_model, model in ((new_actor, actor), (new_critic, critic)):
        restored_state = new_model.state_dict()
        original_state = model.state_dict()
        torch.testing.assert_close(restored_state, original_state)


def _mean_squared_distance(actions: Tensor, target_actions: Tensor) -> Tensor:
    squared_errors = (actions - target_actions).square()
    distances = squared_errors.sum(-1)
    return distances.mean()


def test_ddpg_learns_from_replay() -> None:
    """Improve held-out reward on a quadratic control task."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        actor_input = nn.Linear(2, 32)
        actor_activation = nn.Tanh()
        actor_output = nn.Linear(32, 2)
        actor = nn.Sequential(actor_input, actor_activation, actor_output)
        critic_input = nn.Linear(4, 32)
        input_activation = nn.SiLU()
        critic_hidden = nn.Linear(32, 32)
        hidden_activation = nn.SiLU()
        critic_output = nn.Linear(32, 1)
        critic_network = nn.Sequential(
            critic_input,
            input_activation,
            critic_hidden,
            hidden_activation,
            critic_output,
        )
        critic = _Critic(critic_network)
        config = DDPGConfig(actor_lr=0.001, critic_lr=0.003)
        learner = DDPG(actor, critic, 2, config=config)
        observations = torch.rand(4096, 2) * 2 - 1
        actions = torch.rand(4096, 2) * 2 - 1
        gains = torch.tensor([0.7, -0.5])
        squared_errors = (actions - gains * observations).square()
        rewards = -squared_errors.sum(dim=-1)
        evaluation_generator = torch.Generator()
        evaluation_generator.manual_seed(307)
        evaluation_observations = (
            torch.rand(512, 2, generator=evaluation_generator) * 2 - 1
        )
        optimal_actions = evaluation_observations * gains
        baseline_actions = learner.act(evaluation_observations)
        baseline_error = _mean_squared_distance(
            baseline_actions,
            optimal_actions,
        )
        terminated = torch.ones(64, dtype=torch.bool)
        truncated = torch.zeros_like(terminated)

        for _ in range(600):
            indices = torch.randint(observations.shape[0], (64,))
            batch = DDPGBatch(
                observations=observations[indices],
                actions=actions[indices],
                rewards=rewards[indices],
                next_observations=observations[indices],
                terminated=terminated,
                truncated=truncated,
            )
            learner.update(batch)

        trained_actions = learner.act(evaluation_observations)
        trained_error = _mean_squared_distance(
            trained_actions,
            optimal_actions,
        )
    baseline_error_value = baseline_error.item()
    threshold = min(0.01, baseline_error_value * 0.1)
    if not trained_error.item() <= threshold:
        pytest.fail(
            f"Held-out action error {trained_error:.4f} "
            f"exceeds {threshold:.4f}",
        )
