"""Short device and checkpoint validation, without Gymnasium."""

from __future__ import annotations

import sys
from io import BytesIO
from typing import TYPE_CHECKING

import torch

from duckietown_machine_learning.imitation_learning.behavioral_cloning import (
    BehavioralCloning,
    DemonstrationBatch,
)
from duckietown_machine_learning.imitation_learning.dagger import DAgger
from duckietown_machine_learning.reinforcement_learning.a2c import A2C
from duckietown_machine_learning.reinforcement_learning.ppo import PPO
from duckietown_machine_learning.reinforcement_learning.replay import (
    ReplayBatch,
)
from duckietown_machine_learning.reinforcement_learning.rollout import (
    RolloutBatch,
)

from ._learning import _Learner, _make_learner, _TaskShape

if TYPE_CHECKING:
    from torch import Tensor


def _update(
    learner: _Learner,
    observations: Tensor,
    *,
    discrete: bool,
) -> None:
    actions = (
        torch.tensor([0, 1, 0, 1]) if discrete else torch.full((4, 1), 0.25)
    )
    if isinstance(learner, (BehavioralCloning, DAgger)):
        if isinstance(learner, DAgger):
            decision = learner.decide(
                observations,
                actions,
                expert_probability=0.0,
            )
            demonstrations = DemonstrationBatch(
                observations=observations,
                actions=decision.expert_actions,
            )
            learner.aggregate(demonstrations)
            learner.update(8)
        else:
            demonstrations = DemonstrationBatch(
                observations=observations,
                actions=actions,
            )
            learner.update(demonstrations)
        return
    terminated = torch.tensor([False, True, False, False])
    truncated = torch.tensor([False, False, True, False])
    rewards = torch.arange(4, dtype=torch.float32)
    next_observations = observations.flip(0)
    if isinstance(learner, (PPO, A2C)):
        sample = learner.sample(observations)
        observations = observations.unsqueeze(0)
        actions = sample.actions.unsqueeze(0)
        rewards = rewards.unsqueeze(0)
        next_observations = next_observations.unsqueeze(0)
        terminated = terminated.unsqueeze(0)
        truncated = truncated.unsqueeze(0)
        valid = torch.tensor([[True, True, True, False]])
        log_probabilities = sample.log_probabilities.unsqueeze(0)
        values = sample.values.unsqueeze(0)
        rollout = RolloutBatch(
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
        learner.update(rollout)
    else:
        batch = ReplayBatch(
            observations=observations,
            actions=actions,
            rewards=rewards,
            next_observations=next_observations,
            terminated=terminated,
            truncated=truncated,
        )
        learner.update(batch)


def check_update(algorithm: str, device: str) -> None:
    """Check training, device placement, and checkpoint reload."""
    torch.manual_seed(7)
    variants = [True] if algorithm == "dqn" else [False]
    if algorithm in {"ppo", "a2c", "bc", "dagger"}:
        variants.append(True)
    for discrete in variants:
        shape = _TaskShape(3, 2 if discrete else 1, discrete)
        learner = _make_learner(algorithm, shape, device)
        observations = torch.randn(4, shape.observation_size)
        initial_state = learner.state_dict()
        original_weights = {}
        for name, value in initial_state["objective"].items():
            if (
                isinstance(value, torch.Tensor)
                and value.dtype.is_floating_point
            ):
                detached_value = value.detach()
                original_weights[name] = detached_value.clone()
        for _ in range(2):
            _update(learner, observations, discrete=discrete)
        state = learner.state_dict()
        changed = False
        for name, original in original_weights.items():
            updated = state["objective"][name]
            if not isinstance(updated, torch.Tensor):
                message = (
                    f"Expected {name!r} to remain a tensor after training"
                )
                raise TypeError(message)
            changed |= not torch.equal(original, updated)
        if not changed:
            message = f"{algorithm} did not update its model on {device}"
            raise RuntimeError(message)
        actions = learner.act(observations)
        if actions.device.type != device:
            message = f"Expected actions on {device}, got {actions.device}"
            raise RuntimeError(message)
        with BytesIO() as checkpoint:
            torch.save(state, checkpoint)
            checkpoint.seek(0)
            restored = _make_learner(algorithm, shape, device)
            checkpoint_state = torch.load(
                checkpoint,
                weights_only=True,
                map_location="cpu",
            )
            restored.load_state_dict(checkpoint_state)
        restored_actions = restored.act(observations)
        torch.testing.assert_close(restored_actions, actions)
        action_space = "discrete" if discrete else "continuous"
        display_name = algorithm.upper()
        sys.stdout.write(
            f"PASS: {display_name} updated on {actions.device}, "
            f"{action_space} actions and checkpoint verified.\n",
        )
