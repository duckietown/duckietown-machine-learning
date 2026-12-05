"""Synchronous advantage actor-critic (A2C).

Use one update per rollout with generalized advantage estimation.

References:
    Mnih et al., Asynchronous Methods for Deep Reinforcement Learning
    (A3C precursor): https://proceedings.mlr.press/v48/mniha16.html
    OpenAI Baselines: ACKTR & A2C (synchronous variant):
    https://openai.com/index/openai-baselines-acktr-a2c/
    Schulman et al., High-Dimensional Continuous Control Using
    Generalized Advantage Estimation:
    https://arxiv.org/abs/1506.02438

"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._on_policy import OnPolicyConfig as A2CConfig
from ._on_policy import _OnPolicy

if TYPE_CHECKING:
    import torch
    from torch import nn

__all__ = ["A2C", "A2CConfig"]


class A2C(_OnPolicy):
    """Train a categorical or squashed Gaussian policy from fresh data.

    The actor outputs one logit per discrete action, or means followed
    by raw scales for continuous actions. The critic predicts one value
    per observation. Both models use evaluation-mode forwards.
    """

    def __init__(  # noqa: PLR0913
        self,
        actor: nn.Module,
        critic: nn.Module,
        action_size: int,
        *,
        discrete: bool = False,
        device: str | torch.device = "cpu",
        config: A2CConfig | None = None,
    ) -> None:
        """Build a synchronous update from policy and value models."""
        settings = config if config is not None else A2CConfig()
        super().__init__(
            actor,
            critic,
            action_size,
            discrete=discrete,
            device=device,
            settings=settings,
        )
