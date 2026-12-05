"""Collect replay, rollouts, or expert labels from a batched task."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Protocol, override

import torch
from tensordict import TensorDict
from torch import nn
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer

from duckietown_machine_learning.imitation_learning.behavioral_cloning import (
    BehavioralCloning,
    DemonstrationBatch,
)
from duckietown_machine_learning.imitation_learning.dagger import DAgger
from duckietown_machine_learning.reinforcement_learning.a2c import (
    A2C,
    A2CConfig,
)
from duckietown_machine_learning.reinforcement_learning.ddpg import DDPG
from duckietown_machine_learning.reinforcement_learning.dqn import DQN
from duckietown_machine_learning.reinforcement_learning.ppo import PPO
from duckietown_machine_learning.reinforcement_learning.replay import (
    ReplayBatch,
)
from duckietown_machine_learning.reinforcement_learning.rollout import (
    RolloutBatch,
)
from duckietown_machine_learning.reinforcement_learning.sac import SAC
from duckietown_machine_learning.reinforcement_learning.td3 import TD3

if TYPE_CHECKING:
    from torch import Tensor

    from duckietown_machine_learning.reinforcement_learning.ppo import (
        PPOConfig,
    )

__all__ = [
    "_Learner",
    "_Result",
    "_TaskShape",
    "_evaluate",
    "_make_learner",
    "_train",
]

type _ReplayLearner = DDPG | SAC | TD3 | DQN
type _OnPolicyLearner = PPO | A2C
type _ImitationLearner = BehavioralCloning | DAgger
type _Learner = _ReplayLearner | _OnPolicyLearner | _ImitationLearner

_CONTINUOUS_REPLAY_LEARNERS: dict[str, type[DDPG | SAC | TD3]] = {
    "ddpg": DDPG,
    "sac": SAC,
    "td3": TD3,
}
_REPLAY_CAPACITY = 50_000
_MINIBATCH_SIZE = 64
_ROLLOUT_LENGTH = 32


@dataclass(frozen=True, slots=True)
class _TaskShape:
    observation_size: int
    action_size: int
    discrete: bool = False


@dataclass(frozen=True, slots=True)
class _Result:
    observations: Tensor
    rewards: Tensor
    terminated: Tensor
    truncated: Tensor
    reset_mask: Tensor


class _Task(Protocol):
    @property
    def shape(self) -> _TaskShape: ...

    @property
    def replica_count(self) -> int: ...

    def reset(self, seed: int) -> Tensor: ...

    def step(
        self,
        actions: Tensor,
        *,
        inactive: Tensor | None = None,
    ) -> _Result: ...

    def expert_actions(self, observations: Tensor, /) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class _TrainingCounts:
    transitions: int
    updates: int
    expert_steps: int = 0
    learner_steps: int = 0


class _Critic(nn.Module):
    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    @override
    def forward(self, observations: Tensor, actions: Tensor) -> Tensor:
        features = torch.cat((observations, actions), dim=-1)
        values: Tensor = self.network(features)
        return values


def _network(
    input_features: int,
    output_features: int,
    *,
    activation: type[nn.Module] = nn.Tanh,
) -> nn.Sequential:
    input_layer = nn.Linear(input_features, 64)
    input_activation = activation()
    hidden_layer = nn.Linear(64, 64)
    hidden_activation = activation()
    output_layer = nn.Linear(64, output_features)
    return nn.Sequential(
        input_layer,
        input_activation,
        hidden_layer,
        hidden_activation,
        output_layer,
    )


def _make_learner(
    algorithm: str,
    shape: _TaskShape,
    device: str,
    *,
    ppo_config: PPOConfig | None = None,
    activation: type[nn.Module] = nn.Tanh,
) -> _Learner:
    action_size = shape.action_size
    observation_size = shape.observation_size
    network = partial(_network, activation=activation)
    if algorithm == "dqn" and shape.discrete:
        action_values = network(observation_size, action_size)
        return DQN(action_values, action_size, device=device)
    if algorithm in {"bc", "dagger"}:
        policy = network(observation_size, action_size)
        cloning = BehavioralCloning(
            policy,
            action_size,
            discrete=shape.discrete,
            device=device,
        )
        return DAgger(cloning) if algorithm == "dagger" else cloning
    if algorithm in {"ppo", "a2c"}:
        policy_outputs = action_size if shape.discrete else 2 * action_size
        actor = network(observation_size, policy_outputs)
        value = network(observation_size, 1)
        if algorithm == "ppo":
            return PPO(
                actor,
                value,
                action_size,
                discrete=shape.discrete,
                device=device,
                config=ppo_config,
            )
        config = A2CConfig(learning_rate=1e-3)
        return A2C(
            actor,
            value,
            action_size,
            discrete=shape.discrete,
            device=device,
            config=config,
        )
    learner_type = _CONTINUOUS_REPLAY_LEARNERS.get(algorithm)
    if learner_type is not None and not shape.discrete:
        policy_outputs = 2 * action_size if algorithm == "sac" else action_size
        actor = network(observation_size, policy_outputs)
        critic_network = network(observation_size + action_size, 1)
        critic = _Critic(critic_network)
        return learner_type(actor, critic, action_size, device=device)
    message = f"{algorithm!r} does not support task action shape {shape}"
    raise ValueError(message)


def _transition_rows(
    observations: Tensor,
    actions: Tensor,
    result: _Result,
) -> TensorDict:
    return TensorDict(
        {
            "observations": observations,
            "actions": actions,
            "rewards": result.rewards,
            "next_observations": result.observations,
            "terminated": result.terminated,
            "truncated": result.truncated,
            "valid": ~result.reset_mask,
        },
        batch_size=[observations.shape[0]],
    )


def _explore(
    learner: _ReplayLearner,
    observations: Tensor,
    shape: _TaskShape,
    transition_count: int,
    warmup_steps: int,
) -> Tensor:
    replicas = observations.shape[0]
    if isinstance(learner, DQN):
        epsilon = max(0.05, 1.0 - transition_count / 2500)
        actions = learner.act(observations, epsilon=epsilon)
        return actions.cpu()
    if transition_count < warmup_steps:
        return torch.rand(replicas, shape.action_size) * 2 - 1
    if isinstance(learner, SAC):
        actions = learner.act(observations, explore=True)
    else:
        actions = learner.act(observations, noise_std=0.15)
    return actions.cpu()


def _train_replay(
    task: _Task,
    learner: _ReplayLearner,
    steps: int,
    seed: int,
) -> _TrainingCounts:
    storage = LazyTensorStorage(_REPLAY_CAPACITY)
    replay = TensorDictReplayBuffer(
        storage=storage,
        batch_size=_MINIBATCH_SIZE,
    )
    observations = task.reset(seed)
    transition_count = update_count = 0
    warmup_steps = min(512, max(1, steps // 8))
    while transition_count < steps:
        actions = _explore(
            learner,
            observations,
            task.shape,
            transition_count,
            warmup_steps,
        )
        result = task.step(actions)
        rows = _transition_rows(observations, actions, result)
        valid_rows = rows[rows["valid"]]
        observations = result.observations
        if not len(valid_rows):
            continue
        replay.extend(valid_rows)
        # A reset-only row consumes neither a replay slot nor an update.
        first_update = max(warmup_steps, transition_count)
        transition_count += len(valid_rows)
        for _ in range(first_update, transition_count):
            sample = replay.sample()
            batch = ReplayBatch(
                observations=sample["observations"],
                actions=sample["actions"],
                rewards=sample["rewards"],
                next_observations=sample["next_observations"],
                terminated=sample["terminated"],
                truncated=sample["truncated"],
            )
            learner.update(batch)
            update_count += 1
    return _TrainingCounts(transition_count, update_count)


def _rollout_batch(rollout: TensorDict) -> RolloutBatch:
    return RolloutBatch(
        observations=rollout["observations"],
        actions=rollout["actions"],
        rewards=rollout["rewards"],
        next_observations=rollout["next_observations"],
        terminated=rollout["terminated"],
        truncated=rollout["truncated"],
        valid=rollout["valid"],
        log_probabilities=rollout["log_probabilities"],
        values=rollout["values"],
    )


def _train_on_policy(
    task: _Task,
    learner: _OnPolicyLearner,
    steps: int,
    seed: int,
) -> _TrainingCounts:
    observations = task.reset(seed)
    transition_count = update_count = 0
    while transition_count < steps:
        rollout = []
        valid_count = 0
        for _ in range(_ROLLOUT_LENGTH):
            sample = learner.sample(observations)
            actions = sample.actions.cpu()
            result = task.step(actions)
            rows = _transition_rows(observations, actions, result)
            log_probabilities = sample.log_probabilities.cpu()
            rows.set("log_probabilities", log_probabilities)
            values = sample.values.cpu()
            rows.set("values", values)
            rollout.append(rows)
            observations = result.observations
            valid_rows = rows["valid"].sum()
            valid_count += int(valid_rows)
            if transition_count + valid_count >= steps:
                break
        if valid_count:
            stacked_rollout = torch.stack(rollout)
            batch = _rollout_batch(stacked_rollout)
            losses = learner.update(batch)
            update_count += losses.updates
            transition_count += valid_count
    return _TrainingCounts(transition_count, update_count)


def _fit_demonstrations(
    learner: BehavioralCloning,
    dataset: DemonstrationBatch,
) -> int:
    demonstration_count = len(dataset.actions)
    updates = min(2048, max(8, demonstration_count // 2))
    for _ in range(updates):
        indices = torch.randint(demonstration_count, (_MINIBATCH_SIZE,))
        batch = DemonstrationBatch(
            observations=dataset.observations[indices],
            actions=dataset.actions[indices],
        )
        learner.update(batch)
    return updates


def _train_imitation(
    task: _Task,
    learner: _ImitationLearner,
    steps: int,
    seed: int,
) -> _TrainingCounts:
    observations = task.reset(seed)
    transition_count = update_count = expert_steps = 0
    expert_probability = 1.0
    round_length = min(
        _ROLLOUT_LENGTH,
        max(1, steps // (4 * task.replica_count)),
    )
    observation_batches = []
    label_batches = []
    while transition_count < steps:
        expert_actions = task.expert_actions(observations)
        if isinstance(learner, DAgger):
            decision = learner.decide(
                observations,
                expert_actions,
                expert_probability=expert_probability,
            )
            actions = decision.actions.cpu()
            used_expert = decision.used_expert.cpu()
        else:
            actions = expert_actions
            used_expert = torch.ones(task.replica_count, dtype=torch.bool)
        result = task.step(actions)
        valid = ~result.reset_mask
        observation_batches.append(observations[valid])
        label_batches.append(expert_actions[valid])
        observations = result.observations
        valid_count = valid.sum()
        transition_count += int(valid_count)
        expert_count = (used_expert & valid).sum()
        expert_steps += int(expert_count)
        round_complete = (
            len(label_batches) == round_length or transition_count >= steps
        )
        if isinstance(learner, DAgger) and round_complete:
            labels = torch.cat(label_batches)
            if len(labels):
                batch_observations = torch.cat(observation_batches)
                demonstrations = DemonstrationBatch(
                    observations=batch_observations,
                    actions=labels,
                )
                learner.aggregate(demonstrations)
                updates = max(8, len(labels) // 2)
                for _ in range(updates):
                    learner.update(_MINIBATCH_SIZE)
                update_count += updates
                # After the first expert rollout, visit student states.
                expert_probability = max(
                    0.0,
                    1.0 - 4.0 * transition_count / steps,
                )
            observation_batches.clear()
            label_batches.clear()
    if isinstance(learner, BehavioralCloning):
        batch_observations = torch.cat(observation_batches)
        labels = torch.cat(label_batches)
        demonstrations = DemonstrationBatch(
            observations=batch_observations,
            actions=labels,
        )
        update_count = _fit_demonstrations(learner, demonstrations)
    return _TrainingCounts(
        transition_count,
        update_count,
        expert_steps,
        transition_count - expert_steps,
    )


def _train(
    task: _Task,
    learner: _Learner,
    steps: int,
    seed: int,
) -> _TrainingCounts:
    if isinstance(learner, (PPO, A2C)):
        return _train_on_policy(task, learner, steps, seed)
    if isinstance(learner, (BehavioralCloning, DAgger)):
        return _train_imitation(task, learner, steps, seed)
    return _train_replay(task, learner, steps, seed)


@dataclass(frozen=True, slots=True)
class _Evaluation:
    returns: Tensor
    terminated: Tensor
    transitions: int


def _evaluate(
    task: _Task,
    learner: _Learner,
    steps: int,
    seed: int,
) -> _Evaluation:
    observations = task.reset(seed)
    episode_returns = torch.zeros(task.replica_count)
    terminated = torch.zeros(task.replica_count, dtype=torch.bool)
    completed = torch.zeros_like(terminated)
    transition_count = 0
    for _ in range(steps):
        actions = learner.act(observations)
        actions = actions.cpu()
        result = task.step(actions, inactive=completed)
        active = ~completed & ~result.reset_mask
        episode_returns[active] += result.rewards[active]
        active_count = active.sum()
        transition_count += int(active_count)
        terminated |= active & result.terminated
        completed |= active & (result.terminated | result.truncated)
        observations = result.observations
        if completed.all():
            break
    return _Evaluation(episode_returns, terminated, transition_count)
