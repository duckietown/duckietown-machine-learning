# Copyright (c) 2026 Duckietown contributors

"""Dataset aggregation (DAgger) for interactive imitation learning.

Ask an expert to label states visited by the mixture of expert and
learner, then refit on the accumulated labels. The workload keeps the
last student instead of selecting an iterate by validation.

References:
    - Ross et al., A Reduction of Imitation Learning and Structured
      Prediction to No-Regret Online Learning:
      https://proceedings.mlr.press/v15/ross11a.html

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from duckietown_machine_learning._training import _require_probability

from .behavioral_cloning import DemonstrationBatch

if TYPE_CHECKING:
    from torch import Tensor

    from duckietown_machine_learning._training import TrainingState

    from .behavioral_cloning import BehavioralCloning


@dataclass(frozen=True, slots=True)
class DAggerDecision:
    """Actions, expert labels, and a mask of expert actions."""

    actions: Tensor
    expert_actions: Tensor
    used_expert: Tensor


class DAgger:
    """Refit cloning with expert labels from states the learner visits.

    The caller gets a label for each observation, possibly using
    privileged information the student cannot see. Aggregate only actual
    action rows. The caller decides when to rely less on the expert
    and how long to refit each round.
    """

    def __init__(self, learner: BehavioralCloning) -> None:
        """Use a cloning learner as the student."""
        self.learner = learner
        self._demonstrations: DemonstrationBatch | None = None

    def act(self, observations: Tensor) -> Tensor:
        """Run the student without an expert."""
        return self.learner.act(observations)

    @torch.no_grad()
    def decide(
        self,
        observations: Tensor,
        expert_actions: Tensor,
        *,
        expert_probability: float,
    ) -> DAggerDecision:
        """Choose who acts while preserving the expert label."""
        _require_probability(expert_probability, "expert_probability")
        demonstrations = DemonstrationBatch(
            observations=observations,
            actions=expert_actions,
        )
        self.learner._validate_demonstrations(demonstrations)  # noqa: SLF001
        learner_actions = self.act(observations)
        expert_actions = expert_actions.detach()
        expert_actions = expert_actions.to(learner_actions.device)
        used_expert = (
            torch.rand(observations.shape[0], device=learner_actions.device)
            < expert_probability
        )
        action_mask = (
            used_expert
            if learner_actions.ndim == 1
            else used_expert.unsqueeze(-1)
        )
        actions = torch.where(action_mask, expert_actions, learner_actions)
        return DAggerDecision(actions, expert_actions, used_expert)

    def aggregate(self, batch: DemonstrationBatch) -> None:
        """Append a rollout's expert labels, preserving prior rounds."""
        self.learner._validate_demonstrations(batch)  # noqa: SLF001
        observations = batch.observations.detach()
        observations = observations.cpu()
        actions = batch.actions.detach()
        actions = actions.cpu()
        previous = self._demonstrations
        if previous is None:
            observations = observations.clone()
            actions = actions.clone()
        else:
            observations = torch.cat((previous.observations, observations))
            actions = torch.cat((previous.actions, actions))
        self._demonstrations = DemonstrationBatch(
            observations=observations,
            actions=actions,
        )

    def update(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
    ) -> float:
        """Refit on a uniform minibatch of all aggregated labels."""
        demonstrations = self._demonstrations
        if demonstrations is None or batch_size < 1:
            message = (
                "Aggregate demonstrations and request a positive batch size"
            )
            raise ValueError(message)
        demonstration_count = len(demonstrations.actions)
        indices = torch.randint(
            demonstration_count,
            (batch_size,),
            generator=generator,
        )
        minibatch = DemonstrationBatch(
            observations=demonstrations.observations[indices],
            actions=demonstrations.actions[indices],
        )
        return self.learner.update(minibatch)

    def state_dict(self) -> TrainingState:
        """Return student state, not the aggregated dataset."""
        return self.learner.state_dict()

    def load_state_dict(self, state: TrainingState) -> None:
        """Restore the student, without its demonstrations."""
        self.learner.load_state_dict(state)
