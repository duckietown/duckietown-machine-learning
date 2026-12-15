"""Collect replay, rollouts, or expert labels from a batched task."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Protocol, override

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn
from torchrl.data import LazyTensorStorage, ReplayBuffer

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

from . import _ALGORITHMS

if TYPE_CHECKING:
    from torch import Tensor

    from ._inspector import _Inspector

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

_CONTINUOUS_REPLAY_LEARNERS: dict[str, tuple[type[DDPG | SAC | TD3], int]] = {
    "ddpg": (DDPG, 1),
    "sac": (SAC, 2),
    "td3": (TD3, 1),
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


def _make_learner(  # noqa: C901, PLR0912, PLR0913
    algorithm: str,
    shape: _TaskShape,
    device: str,
    *,
    on_policy_config: A2CConfig | PPOConfig | None = None,
    activation: type[nn.Module] = nn.Tanh,
    inspector: _Inspector | None = None,
) -> _Learner:
    capabilities = _ALGORITHMS.get(algorithm)
    action_space = "discrete" if shape.discrete else "continuous"
    if capabilities is None or action_space not in capabilities.action_spaces:
        message = f"{algorithm!r} does not support {action_space} actions"
        raise ValueError(message)
    if on_policy_config is not None and algorithm not in {"ppo", "a2c"}:
        message = f"{algorithm!r} does not use an on-policy configuration"
        raise TypeError(message)
    action_size = shape.action_size
    observation_size = shape.observation_size
    network = partial(_network, activation=activation)
    if algorithm == "dqn":
        action_values = network(observation_size, action_size)
        dqn = DQN(action_values, action_size, device=device)
        if inspector is not None:
            inspector.network("q", "Q-network", "Q-values", action_values)
            inspector.network(
                "target-q", "Target Q-network", "Q-values", action_values,
                decision=False,
            )
        return dqn
    if algorithm in {"bc", "dagger"}:
        policy = network(observation_size, action_size)
        cloning = BehavioralCloning(
            policy,
            action_size,
            discrete=shape.discrete,
            device=device,
        )
        if inspector is not None:
            output = "Action logits" if shape.discrete else "Raw action"
            inspector.network("policy", "Cloning policy", output, policy)
        return DAgger(cloning) if algorithm == "dagger" else cloning
    if algorithm in {"ppo", "a2c"}:
        policy_outputs = action_size if shape.discrete else 2 * action_size
        actor = network(observation_size, policy_outputs)
        value = network(observation_size, 1)
        if inspector is not None:
            output = (
                "Action logits"
                if shape.discrete else "Normal parameters (raw)"
            )
            inspector.network("actor", "Actor", output, actor)
            inspector.network("value", "Value", "State value", value)
        if algorithm == "ppo" and (
            on_policy_config is None or isinstance(on_policy_config, PPOConfig)
        ):
            return PPO(
                actor,
                value,
                action_size,
                discrete=shape.discrete,
                device=device,
                config=on_policy_config,
            )
        if algorithm == "a2c" and (
            on_policy_config is None or isinstance(on_policy_config, A2CConfig)
        ):
            config = on_policy_config
            if config is None:
                config = A2CConfig(learning_rate=1e-3)
            return A2C(
                actor,
                value,
                action_size,
                discrete=shape.discrete,
                device=device,
                config=config,
            )
        message = f"On-policy configuration does not match {algorithm!r}"
        raise TypeError(message)
    replay_learner = _CONTINUOUS_REPLAY_LEARNERS.get(algorithm)
    if replay_learner is not None:
        learner_type, outputs_per_action = replay_learner
        policy_outputs = outputs_per_action * action_size
        actor = network(observation_size, policy_outputs)
        critic_network = network(observation_size + action_size, 1)
        critic = _Critic(critic_network)
        replay = learner_type(actor, critic, action_size, device=device)
        if inspector is not None:
            _inspect_replay(inspector, replay, actor, critic_network)
        return replay
    message = f"No workload model factory for {algorithm!r}"
    raise ValueError(message)


def _inspect_replay(
    inspector: _Inspector, learner: DDPG | SAC | TD3,
    actor: nn.Sequential, critic: nn.Sequential,
) -> None:
    output = (
        "Normal parameters (raw)" if isinstance(learner, SAC) else "Raw action"
    )
    inspector.network("actor", "Actor", output, actor)
    # TorchRL stores twin and target weights outside the layer tree.
    weights = dict(learner._objective.named_children())  # noqa: SLF001
    value = "value" if isinstance(learner, DDPG) else "qvalue"
    value_head = "State-action value"
    for label, key, template, head in (
        ("Target actor", "target_actor_network_params", actor, output),
        ("Critic", f"{value}_network_params", critic, value_head),
        (
            "Target critic", f"target_{value}_network_params",
            critic, value_head,
        ),
    ):
        params = weights.get(key)
        if isinstance(params, TensorDictBase):
            count = params.batch_size.numel()
            for index in range(count):
                suffix = f" {index + 1}" if count > 1 else ""
                inspector.network(
                    f"{key}-{index}", label + suffix, head, template,
                    decision=False,
                )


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
        device=observations.device,
        non_blocking=False,
    )


def _explore(  # noqa: PLR0913
    learner: _ReplayLearner,
    observations: Tensor,
    shape: _TaskShape,
    transition_count: int,
    warmup_steps: int,
    *,
    inspector: _Inspector | None = None,
) -> Tensor:
    replicas = observations.shape[0]
    if isinstance(learner, DQN):
        epsilon = max(0.05, 1.0 - transition_count / 2500)
        if inspector is not None and inspector.sampling:
            actions, mask = learner._select_actions(  # noqa: SLF001
                observations, epsilon,
            )
            inspector.behavior(
                "learner", "greedy Q", override=mask,
                override_source="exploration",
                override_strategy="epsilon random",
            )
            return actions.cpu()
        actions = learner.act(observations, epsilon=epsilon)
        return actions.cpu()
    if transition_count < warmup_steps:
        if inspector is not None:
            inspector.behavior("exploration", "random warmup")
        return torch.rand(replicas, shape.action_size) * 2 - 1
    if isinstance(learner, SAC):
        if inspector is not None:
            inspector.behavior("exploration", "sampled policy")
        actions = learner.act(observations, explore=True)
    else:
        if inspector is not None:
            inspector.behavior("exploration", "Gaussian action noise")
        actions = learner.act(observations, noise_std=0.15)
    return actions.cpu()


def _replay_buffer() -> ReplayBuffer:
    return ReplayBuffer(
        storage=LazyTensorStorage(_REPLAY_CAPACITY),
        batch_size=_MINIBATCH_SIZE,
    )


def _fit_replay(
    learner: _ReplayLearner, replay: ReplayBuffer, updates: int,
) -> None:
    for _ in range(updates):
        sample = replay.sample()
        learner.update(ReplayBatch(
            observations=sample["observations"],
            actions=sample["actions"],
            rewards=sample["rewards"],
            next_observations=sample["next_observations"],
            terminated=sample["terminated"],
            truncated=sample["truncated"],
        ))


def _replay_warmup(steps: int) -> int:
    return min(512, max(1, steps // 8))


def _train_replay(
    task: _Task,
    learner: _ReplayLearner,
    steps: int,
    seed: int,
    inspector: _Inspector | None,
) -> _TrainingCounts:
    replay = _replay_buffer()
    observations = task.reset(seed)
    transition_count = update_count = 0
    warmup_steps = _replay_warmup(steps)
    while transition_count < steps:
        if inspector is not None:
            inspector.prepare(observations)
        actions = _explore(
            learner,
            observations,
            task.shape,
            transition_count,
            warmup_steps,
            inspector=inspector,
        )
        result = task.step(actions)
        rows = _transition_rows(observations, actions, result)
        valid = rows["valid"]
        transitions = rows.exclude("valid")
        if not valid.all():
            transitions = transitions[valid]
        observations = result.observations
        if not len(transitions):
            continue
        replay.extend(transitions)
        # A reset-only row consumes neither a replay slot nor an update.
        first_update = max(warmup_steps, transition_count)
        transition_count += len(transitions)
        updates = transition_count - first_update
        _fit_replay(learner, replay, updates)
        update_count += max(0, updates)
    return _TrainingCounts(transition_count, update_count)


def _fit_rollout(
    learner: _OnPolicyLearner,
    rollout: list[TensorDict],
    log_probabilities: list[Tensor],
    values: list[Tensor],
) -> int:
    rows: TensorDict = TensorDict.stack(rollout)
    losses = learner.update(RolloutBatch(
        observations=rows["observations"],
        actions=rows["actions"],
        rewards=rows["rewards"],
        next_observations=rows["next_observations"],
        terminated=rows["terminated"],
        truncated=rows["truncated"],
        valid=rows["valid"],
        log_probabilities=torch.stack(log_probabilities),
        values=torch.stack(values),
    ))
    return losses.updates


def _train_on_policy(  # noqa: PLR0913
    task: _Task,
    learner: _OnPolicyLearner,
    steps: int,
    seed: int,
    *,
    rollout_length: int,
    inspector: _Inspector | None,
) -> _TrainingCounts:
    if rollout_length < 1:
        message = "rollout_length must be positive"
        raise ValueError(message)
    observations = task.reset(seed)
    transition_count = update_count = 0
    while transition_count < steps:
        rollout: list[TensorDict] = []
        behavior_log_probabilities = []
        behavior_values = []
        valid_count = 0
        for _ in range(rollout_length):
            if inspector is not None:
                inspector.prepare(observations)
                inspector.behavior("learner", "sampled policy")
            sample = learner.sample(observations)
            actions = sample.actions.cpu()
            result = task.step(actions)
            rows = _transition_rows(observations, actions, result)
            rollout.append(rows)
            # Only the action is needed by the CPU environment.
            behavior_log_probabilities.append(sample.log_probabilities)
            behavior_values.append(sample.values)
            observations = result.observations
            valid_rows = rows["valid"].sum()
            valid_count += int(valid_rows)
            if transition_count + valid_count >= steps:
                break
        if valid_count:
            update_count += _fit_rollout(
                learner, rollout, behavior_log_probabilities, behavior_values,
            )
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


def _fit_dagger(learner: DAgger, demonstrations: DemonstrationBatch) -> int:
    learner.aggregate(demonstrations)
    updates = max(8, len(demonstrations.actions) // 2)
    for _ in range(updates):
        learner.update(_MINIBATCH_SIZE)
    return updates


def _train_imitation(
    task: _Task,
    learner: _ImitationLearner,
    steps: int,
    seed: int,
    inspector: _Inspector | None,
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
        if inspector is not None:
            inspector.prepare(observations)
        expert_actions = task.expert_actions(observations)
        if isinstance(learner, DAgger):
            decision = learner.decide(
                observations,
                expert_actions,
                expert_probability=expert_probability,
            )
            actions = decision.actions.cpu()
            used_expert = decision.used_expert.cpu()
            if inspector is not None:
                inspector.behavior(
                    "learner", "cloning policy", override=used_expert,
                )
        else:
            actions = expert_actions
            used_expert = torch.ones(task.replica_count, dtype=torch.bool)
            if inspector is not None:
                inspector.behavior("expert", "demonstration collection")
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
                update_count += _fit_dagger(
                    learner,
                    DemonstrationBatch(
                        observations=batch_observations, actions=labels,
                    ),
                )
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


def _train(  # noqa: PLR0913
    task: _Task,
    learner: _Learner,
    steps: int,
    seed: int,
    *,
    rollout_length: int = _ROLLOUT_LENGTH,
    inspector: _Inspector | None = None,
) -> _TrainingCounts:
    if isinstance(learner, (PPO, A2C)):
        return _train_on_policy(
            task,
            learner,
            steps,
            seed,
            rollout_length=rollout_length,
            inspector=inspector,
        )
    if isinstance(learner, (BehavioralCloning, DAgger)):
        return _train_imitation(task, learner, steps, seed, inspector)
    return _train_replay(task, learner, steps, seed, inspector)


@dataclass(frozen=True, slots=True)
class _Evaluation:
    returns: Tensor
    terminated: Tensor
    transitions: int


def _evaluate(
    task: _Task,
    learner: _Learner,
    steps: int,
    observations: Tensor,
    *,
    inspector: _Inspector | None = None,
) -> _Evaluation:
    episode_returns = torch.zeros(task.replica_count)
    terminated = torch.zeros(task.replica_count, dtype=torch.bool)
    completed = torch.zeros_like(terminated)
    transition_count = 0
    for _ in range(steps):
        if inspector is not None:
            inspector.prepare(observations)
            inspector.behavior("learner", "deterministic policy")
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
