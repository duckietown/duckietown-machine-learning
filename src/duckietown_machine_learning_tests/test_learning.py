# Copyright (c) 2026 Duckietown contributors

"""Check learner updates against small, known training problems."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import pytest
import torch
from torch import nn

from duckietown_machine_learning.imitation_learning.behavioral_cloning import (
    BehavioralCloning,
    DemonstrationBatch,
)
from duckietown_machine_learning.imitation_learning.dagger import DAgger
from duckietown_machine_learning.reinforcement_learning.a2c import (
    A2C,
    A2CConfig,
)
from duckietown_machine_learning.reinforcement_learning.dqn import (
    DQN,
    DQNConfig,
)
from duckietown_machine_learning.reinforcement_learning.ppo import (
    PPO,
    PPOConfig,
)
from duckietown_machine_learning.reinforcement_learning.replay import (
    ReplayBatch,
)
from duckietown_machine_learning.reinforcement_learning.rollout import (
    RolloutBatch,
)
from duckietown_machine_learning.reinforcement_learning.sac import SAC
from duckietown_machine_learning.reinforcement_learning.td3 import TD3
from duckietown_machine_learning.workloads._learning import _Critic

if TYPE_CHECKING:
    from torch import Tensor

    from duckietown_machine_learning._training import TrainingState


def _linear(weights: list[list[float]]) -> nn.Linear:
    input_size = len(weights[0])
    output_size = len(weights)
    layer = nn.Linear(input_size, output_size, bias=False)
    with torch.no_grad():
        weight_tensor = torch.tensor(weights)
        layer.weight.copy_(weight_tensor)
    return layer


def test_ppo_clips_ratios_against_behavior_probabilities() -> None:
    """Clip the positive and negative advantage at opposite bounds."""
    actor = _linear([[0.0], [0.0]])
    critic = _linear([[0.0]])
    config = PPOConfig(epochs=1, entropy_coefficient=0.0)
    learner = PPO(actor, critic, 2, discrete=True, config=config)
    observations = torch.ones(1, 2, 1)
    actions = torch.tensor([[0, 1]])
    rewards = torch.tensor([[1.0, -1.0]])
    terminated = torch.ones(1, 2, dtype=torch.bool)
    truncated = torch.zeros(1, 2, dtype=torch.bool)
    valid = torch.ones(1, 2, dtype=torch.bool)
    probabilities = torch.tensor([[0.25, 0.75]])
    log_probabilities = probabilities.log()
    values = torch.zeros(1, 2)
    batch = RolloutBatch(
        observations=observations,
        actions=actions,
        rewards=rewards,
        next_observations=observations,
        terminated=terminated,
        truncated=truncated,
        valid=valid,
        log_probabilities=log_probabilities,
        values=values,
    )
    losses = learner.update(batch)
    # Probabilities of 0.5 give ratios 2 and 2/3, clipped to 1.2/0.8.
    if losses.policy_loss != pytest.approx(-(1.2 - 0.8) / 2):
        pytest.fail(
            f"Expected the clipped objective, got {losses.policy_loss}",
        )


def test_a2c_bootstraps_only_valid_nonterminated_rows() -> None:
    """Use per-replica GAE and bootstrap at truncation."""
    actor = _linear([[0.0], [0.0]])
    critic = _linear([[1.0]])
    config = A2CConfig(gamma=0.5, trace_decay=0.8, entropy_coefficient=0)
    learner = A2C(actor, critic, 2, discrete=True, config=config)
    values = torch.tensor([[1.0, 2.0], [2.0, 80.0], [50.0, 5.0]])
    observations = values.unsqueeze(-1)
    actions = torch.tensor([[0, 0], [0, -1], [-1, 0]])
    rewards = torch.tensor([[1.0, 3.0], [2.0, 100.0], [100.0, 4.0]])
    next_observations = torch.tensor(
        [[[2.0], [100.0]], [[4.0], [5.0]], [[99.0], [7.0]]],
    )
    terminated = torch.tensor([[False, True], [False, False], [False, False]])
    truncated = torch.tensor([[False, False], [True, False], [False, False]])
    valid = torch.tensor([[True, True], [True, False], [False, True]])
    probabilities = torch.full((3, 2), 0.5)
    log_probabilities = probabilities.log()
    batch = RolloutBatch(
        observations=observations,
        actions=actions,
        rewards=rewards,
        next_observations=next_observations,
        terminated=terminated,
        truncated=truncated,
        valid=valid,
        log_probabilities=log_probabilities,
        values=values,
    )
    losses = learner.update(batch)
    expected = 0.5 * (1.8**2 + 1.0**2 + 2.0**2 + 2.5**2) / 4
    if losses.critic_loss != pytest.approx(expected):
        pytest.fail(
            f"Expected the four valid GAE targets, got {losses.critic_loss}",
        )


def test_a2c_resumes_rmsprop_updates() -> None:
    """Restore the optimizer history and reject an Adam resume."""
    actor = _linear([[0.0], [0.0]])
    critic = _linear([[0.0]])
    config = A2CConfig(
        learning_rate=1e-3,
        entropy_coefficient=0,
        use_rmsprop=True,
    )
    learner = A2C(actor, critic, 2, discrete=True, config=config)
    observations = torch.ones(1, 1, 1)
    actions = torch.zeros(1, 1, dtype=torch.long)
    rewards = torch.ones(1, 1)
    terminated = torch.ones(1, 1, dtype=torch.bool)
    truncated = torch.zeros(1, 1, dtype=torch.bool)
    valid = torch.ones(1, 1, dtype=torch.bool)
    probabilities = torch.full((1, 1), 0.5)
    log_probabilities = probabilities.log()
    values = torch.zeros(1, 1)
    batch = RolloutBatch(
        observations=observations,
        actions=actions,
        rewards=rewards,
        next_observations=observations,
        terminated=terminated,
        truncated=truncated,
        valid=valid,
        log_probabilities=log_probabilities,
        values=values,
    )
    learner.update(batch)
    # A unit gradient gives RMSprop a first step about 10 times the LR.
    if critic.weight.item() != pytest.approx(0.01, rel=1e-3):
        pytest.fail("A2C did not take the expected first RMSprop step")
    state = learner.state_dict()
    checkpoint = deepcopy(state)
    restored_actor = _linear([[0.0], [0.0]])
    restored_critic = _linear([[0.0]])
    restored = A2C(
        restored_actor,
        restored_critic,
        2,
        discrete=True,
        config=config,
    )
    restored.load_state_dict(checkpoint)
    learner.update(batch)
    restored.update(batch)
    torch.testing.assert_close(restored_critic.weight, critic.weight)

    adam = A2CConfig(learning_rate=1e-3, entropy_coefficient=0)
    incompatible = A2C(actor, critic, 2, discrete=True, config=adam)
    message = "Checkpoint configuration must match"
    with pytest.raises(ValueError, match=message):
        incompatible.load_state_dict(checkpoint)


def test_dqn_uses_target_network_max_and_restores_copy_timing() -> None:
    """Use the target's greedy action and keep copy timing on resume."""
    config = DQNConfig(gamma=1.0, target_interval=2)
    network = _linear([[2.0], [3.0]])
    learner = DQN(network, 2, config=config)
    with torch.no_grad():
        weights = torch.tensor([[1.0], [0.0]])
        network.weight.copy_(weights)
    observations = torch.ones(1, 1)
    actions = torch.zeros(1, dtype=torch.long)
    rewards = torch.zeros(1)
    next_observations = torch.ones(1, 1)
    terminated = torch.zeros(1, dtype=torch.bool)
    truncated = torch.zeros(1, dtype=torch.bool)
    batch = ReplayBatch(
        observations=observations,
        actions=actions,
        rewards=rewards,
        next_observations=next_observations,
        terminated=terminated,
        truncated=truncated,
    )
    if learner.update(batch) != pytest.approx((1.0 - 3.0) ** 2):
        pytest.fail(
            "DQN must bootstrap the target's max, not the online choice.",
        )

    resumed_network = _linear([[0.0], [0.0]])
    resumed = DQN(resumed_network, 2, config=config)
    state = learner.state_dict()
    saved_state = deepcopy(state)
    resumed.load_state_dict(saved_state)
    prediction = resumed_network.weight[0, 0].item()
    if resumed.update(batch) != pytest.approx((prediction - 3.0) ** 2):
        pytest.fail("The first update must leave the target unchanged.")
    if resumed.update(batch) != pytest.approx(0.0):
        pytest.fail("The resumed second update must copy the online values.")


@pytest.fixture
def terminal_transition() -> ReplayBatch:
    """Provide an action whose return is just its immediate reward."""
    observations = torch.ones(1, 1)
    actions = torch.tensor([[0.25]])
    rewards = torch.ones(1)
    next_observations = torch.ones(1, 1)
    terminated = torch.ones(1, dtype=torch.bool)
    truncated = torch.zeros(1, dtype=torch.bool)
    return ReplayBatch(
        observations=observations,
        actions=actions,
        rewards=rewards,
        next_observations=next_observations,
        terminated=terminated,
        truncated=truncated,
    )


def _parameter(state: TrainingState, name: str) -> Tensor:
    value = state["objective"][name]
    if not isinstance(value, torch.Tensor):
        pytest.fail(f"Expected a checkpoint tensor for {name}.")
    return value.clone()


def test_td3_delays_policy_and_target_updates(
    terminal_transition: ReplayBatch,
) -> None:
    """Optimize critics every step, then move the actor and targets."""
    actor = _linear([[0.0]])
    critic_head = _linear([[0.0, 1.0]])
    critic = _Critic(critic_head)
    learner = TD3(actor, critic, 1)
    observation = terminal_transition.observations
    critic_name = "qvalue_network_params.module.model.network.weight"
    target_name = f"target_{critic_name}"
    state = learner.state_dict()
    initial = _parameter(state, critic_name)
    initial_target = _parameter(state, target_name)
    first = learner.update(terminal_transition)
    state = learner.state_dict()
    critic_weights = _parameter(state, critic_name)
    if first.actor_loss is not None or torch.equal(initial, critic_weights):
        pytest.fail("Only the critics should learn on the first update.")
    actions = learner.act(observation)
    initial_actions = torch.zeros(1, 1)
    torch.testing.assert_close(actions, initial_actions)
    target_weights = _parameter(state, target_name)
    torch.testing.assert_close(target_weights, initial_target, rtol=0, atol=0)
    second = learner.update(terminal_transition)
    actions = learner.act(observation)
    if second.actor_loss is None or torch.equal(actions, initial_actions):
        pytest.fail("The delayed actor update did not change the policy.")
    state = learner.state_dict()
    target_weights = _parameter(state, target_name)
    if torch.equal(target_weights, initial_target):
        pytest.fail("The delayed update did not move the target critics.")


def test_sac_updates_both_critics_and_temperature(
    terminal_transition: ReplayBatch,
) -> None:
    """Fit the entropy temperature and both Q-functions."""
    actor = _linear([[0.0], [0.0]])
    critic_head = _linear([[0.0, 1.0]])
    critic = _Critic(critic_head)
    learner = SAC(actor, critic, 1)
    critic_name = "qvalue_network_params.module.model.network.weight"
    state = learner.state_dict()
    critics = _parameter(state, critic_name)
    temperature = _parameter(state, "log_alpha")
    learner.update(terminal_transition)
    state = learner.state_dict()
    updated_critics = _parameter(state, critic_name)
    if updated_critics.shape != (2, 1, 2):
        pytest.fail(f"Expected two critics, got {updated_critics.shape}.")
    for before, after in zip(critics, updated_critics, strict=True):
        if torch.equal(before, after):
            pytest.fail("One of the two critics did not learn.")
    updated_temperature = _parameter(state, "log_alpha")
    if torch.equal(temperature, updated_temperature):
        pytest.fail("The learned temperature did not change.")


def test_behavioral_cloning_predicts_held_out_actions() -> None:
    """Fit expert actions offline, then evaluate on new inputs."""
    policy = _linear([[0.0, 0.0]])
    learner = BehavioralCloning(policy, 1, learning_rate=0.05)
    training = torch.tensor([[-1.0, 1.0], [1.0, 1.0]])
    held_out = torch.tensor([[-0.4, 1.0], [0.0, 1.0], [0.4, 1.0]])
    expert = torch.tensor([[1.1], [-0.2]])
    actions = (training @ expert).tanh()
    batch = DemonstrationBatch(observations=training, actions=actions)
    for _ in range(80):
        learner.update(batch)
    predicted_actions = learner.act(held_out)
    expected_actions = (held_out @ expert).tanh()
    torch.testing.assert_close(
        predicted_actions,
        expected_actions,
        rtol=0,
        atol=0.03,
    )


def test_dagger_refits_both_rounds_with_expert_labels() -> None:
    """Keep old labels and label states visited by the learner."""
    model = _linear([[1.0, 0.0], [0.0, 1.0]])
    student = BehavioralCloning(model, 2, discrete=True, learning_rate=0.1)
    learner = DAgger(student)
    observations = torch.eye(2)
    expert_actions = torch.tensor([1, 0])
    for index, probability in enumerate((1.0, 0.0)):
        observation = observations[index : index + 1]
        expert_action = expert_actions[index : index + 1]
        decision = learner.decide(
            observation,
            expert_action,
            expert_probability=probability,
        )
        expected = expert_action if probability else learner.act(observation)
        torch.testing.assert_close(decision.actions, expected)
        expect_expert = bool(probability)
        expert_mask = torch.tensor([expect_expert])
        torch.testing.assert_close(decision.used_expert, expert_mask)
        batch = DemonstrationBatch(
            observations=observation,
            actions=decision.expert_actions,
        )
        learner.aggregate(batch)
    generator = torch.Generator()
    generator.manual_seed(7)
    for _ in range(32):
        learner.update(8, generator=generator)
    actions = learner.act(observations)
    torch.testing.assert_close(actions, expert_actions)
