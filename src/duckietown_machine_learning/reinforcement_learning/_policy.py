# Copyright (c) 2026 Duckietown contributors

"""Bounded continuous and categorical TorchRL policies."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import Tensor, nn
from torch.distributions import Categorical
from torchrl.modules import ProbabilisticActor, TanhNormal

from duckietown_machine_learning._training import _require_tensor

if TYPE_CHECKING:
    from torch.distributions import Distribution

__all__ = [
    "_LOG_PROBABILITY",
    "_PolicyOutputs",
    "_deterministic_action",
    "_policy_distribution",
    "_probabilistic_actor",
]

_LOG_PROBABILITY = "behavior_log_probability"


class _PolicyOutputs(nn.Module):
    def __init__(self, model: nn.Module, output_size: int) -> None:
        super().__init__()
        self.model = model
        self.output_size = output_size

    @override
    def forward(self, observations: Tensor) -> Tensor:
        outputs: Tensor = self.model(observations)
        _require_tensor(
            outputs,
            "policy output",
            (observations.shape[0], self.output_size),
            torch.float32,
        )
        finite_outputs = outputs.isfinite()
        if not finite_outputs.all():
            message = "The policy produced non-finite outputs"
            raise FloatingPointError(message)
        return outputs


def _probabilistic_actor(
    model: nn.Module,
    action_size: int,
    *,
    discrete: bool,
) -> ProbabilisticActor:
    if discrete:
        policy_outputs = _PolicyOutputs(model, action_size)
        network = TensorDictModule(
            policy_outputs,
            ["observation"],
            ["logits"],
        )
        return ProbabilisticActor(
            network,
            in_keys=["logits"],
            out_keys=["action"],
            distribution_class=Categorical,
            return_log_prob=True,
            log_prob_key=_LOG_PROBABILITY,
        )
    policy_outputs = _PolicyOutputs(model, 2 * action_size)
    parameter_extractor = NormalParamExtractor()
    action_parameters = nn.Sequential(policy_outputs, parameter_extractor)
    network = TensorDictModule(
        action_parameters,
        ["observation"],
        ["loc", "scale"],
    )
    # Score the squashed action, including the change of variables.
    return ProbabilisticActor(
        network,
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=TanhNormal,
        return_log_prob=True,
        log_prob_key=_LOG_PROBABILITY,
    )


def _policy_distribution(
    actor: ProbabilisticActor,
    observations: Tensor,
) -> Distribution:
    inputs = TensorDict(
        {"observation": observations},
        batch_size=[observations.shape[0]],
    )
    return actor.get_dist(inputs)


def _deterministic_action(distribution: Distribution) -> Tensor:
    if isinstance(distribution, TanhNormal):
        return distribution.deterministic_sample
    return distribution.mode
