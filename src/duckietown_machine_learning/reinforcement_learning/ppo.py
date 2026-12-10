# Copyright (c) 2026 Duckietown contributors

"""Proximal policy optimization (PPO-Clip).

Use clipped policy ratios and generalized advantage estimation. Keep
the collected action log probabilities fixed across minibatch epochs.

References:
    - Schulman et al., Proximal Policy Optimization Algorithms:
      https://arxiv.org/abs/1707.06347
    - Schulman et al., High-Dimensional Continuous Control Using
      Generalized Advantage Estimation: https://arxiv.org/abs/1506.02438

"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._on_policy import PPOConfig, _OnPolicy

if TYPE_CHECKING:
    import torch
    from torch import nn

__all__ = ["PPO", "PPOConfig"]


class PPO(_OnPolicy):
    """Train a categorical or squashed Gaussian policy with PPO-Clip.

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
        config: PPOConfig | None = None,
    ) -> None:
        """Build the clipped objective from an actor and value model."""
        settings = config if config is not None else PPOConfig()
        super().__init__(
            actor,
            critic,
            action_size,
            discrete=discrete,
            device=device,
            settings=settings,
        )
