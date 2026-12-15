"""Deep Q-network (DQN) with uniform replay and a hard target copy.

Use the target network's own maximum (not Double DQN). Optimize
squared TD error with Adam rather than the 2015 Atari setup.

References:
    - Mnih et al., Human-level control through deep reinforcement
      learning (separate target network): https://doi.org/10.1038/nature14236
    - Mnih et al., Playing Atari with Deep Reinforcement Learning:
      https://arxiv.org/abs/1312.5602

"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import torch
from torch.optim import Adam
from torchrl.modules import QValueActor
from torchrl.objectives import DQNLoss, HardUpdate, ValueEstimators

from duckietown_machine_learning._training import (
    _Learner,
    _observation_batch_size,
    _optimize,
    _require_positive,
    _require_probability,
)

from ._policy import _PolicyOutputs
from .replay import _replay_transitions

if TYPE_CHECKING:
    from torch import Tensor, nn

    from .replay import ReplayBatch

_MIN_ACTION_COUNT = 2


@dataclass(frozen=True, slots=True, kw_only=True)
class DQNConfig:
    """Discount, learning rate, and steps between target copies."""

    gamma: float = 0.99
    learning_rate: float = 1e-3
    target_interval: int = 100

    def __post_init__(self) -> None:
        """Validate optimizer and target update settings."""
        _require_probability(self.gamma, "gamma")
        _require_positive(self.learning_rate, "learning_rate")
        if self.target_interval < 1:
            message = "target_interval must be at least one update"
            raise ValueError(message)


class DQN(_Learner[DQNLoss]):
    """Learn zero-based discrete actions from one Q-value per action."""

    def __init__(
        self,
        network: nn.Module,
        action_count: int,
        *,
        device: str | torch.device = "cpu",
        config: DQNConfig | None = None,
    ) -> None:
        """Build a Q-network with one output per discrete action."""
        if action_count < _MIN_ACTION_COUNT:
            message = "DQN requires at least two actions"
            raise ValueError(message)
        settings = config if config is not None else DQNConfig()
        self._device = torch.device(device)
        self._action_count = action_count
        self._target_interval = settings.target_interval
        action_values = _PolicyOutputs(network, action_count)
        action_values = action_values.to(
            device=self._device,
            dtype=torch.float32,
        )
        self._network = action_values.eval()
        value_network = QValueActor(
            self._network,
            in_keys=["observation"],
            action_space="categorical",
        )
        objective = DQNLoss(
            value_network,
            action_space="categorical",
            double_dqn=False,
            delay_value=True,
            loss_function="l2",
        )
        objective = objective.eval()
        objective.make_value_estimator(
            ValueEstimators.TD0,
            gamma=settings.gamma,
        )
        objective.to(self._device)
        # Schedule target copies explicitly to keep timing on resume.
        self._target_update = HardUpdate(
            objective,
            value_network_update_interval=0,
        )
        parameters = objective.parameters()
        optimizer = Adam(parameters, lr=settings.learning_rate)
        configuration = asdict(settings)
        super().__init__(
            objective,
            optimizer,
            configuration | {"action_count": action_count},
        )

    def act(self, observations: Tensor, *, epsilon: float = 0.0) -> Tensor:
        """Act greedily, or explore with probability epsilon."""
        actions, _ = self._select_actions(observations, epsilon)
        return actions

    @torch.no_grad()
    def _select_actions(
        self, observations: Tensor, epsilon: float,
    ) -> tuple[Tensor, Tensor | None]:
        batch_size = _observation_batch_size(observations)
        _require_probability(epsilon, "epsilon")
        observations = observations.to(self._device)
        values = self._network(observations)
        actions = values.argmax(dim=-1)
        explore = None
        if epsilon > 0:
            random_actions = torch.randint(
                self._action_count,
                (batch_size,),
                device=actions.device,
            )
            explore = torch.rand(batch_size, device=actions.device) < epsilon
            actions = torch.where(explore, random_actions, actions)
        return actions, explore

    def update(self, batch: ReplayBatch) -> float:
        """Fit recorded Q-values to one-step targets."""
        transitions = _replay_transitions(
            batch,
            self._action_count,
            self._device,
            discrete=True,
        )
        losses = self._objective(transitions)
        (loss,) = _optimize(
            self._optimizer, losses["loss"], names=("q_value",),
        )
        self._updates += 1
        if self._updates % self._target_interval == 0:
            self._target_update.step()
        return loss
