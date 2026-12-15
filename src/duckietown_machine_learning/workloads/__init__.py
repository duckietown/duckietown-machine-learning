"""Algorithm validation and benchmark workloads."""

import os
from dataclasses import dataclass
from typing import Literal

__all__ = ["_ACCELERATOR_DEVICES", "_ALGORITHMS", "_configure_device"]

_ACCELERATOR_DEVICES = ("cuda", "mps", "xpu")

type _ActionSpace = Literal["continuous", "discrete"]


@dataclass(frozen=True, slots=True)
class _Algorithm:
    action_spaces: tuple[_ActionSpace, ...]
    needs_expert: bool = False

    @property
    def discrete_only(self) -> bool:
        return self.action_spaces == ("discrete",)


_ALGORITHMS = {
    "a2c": _Algorithm(("continuous", "discrete")),
    "bc": _Algorithm(("continuous", "discrete"), needs_expert=True),
    "dagger": _Algorithm(("continuous", "discrete"), needs_expert=True),
    "ddpg": _Algorithm(("continuous",)),
    "dqn": _Algorithm(("discrete",)),
    "ppo": _Algorithm(("continuous", "discrete")),
    "sac": _Algorithm(("continuous",)),
    "td3": _Algorithm(("continuous",)),
}


def _counted(count: int, noun: str) -> str:
    suffix = "" if count == 1 else "s"
    return f"{count} {noun}{suffix}"


def _configure_device(device: str) -> None:
    if (
        device == "mps"
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        message = "Set PYTORCH_ENABLE_MPS_FALLBACK=0 before running on MPS."
        raise SystemExit(message)

    import torch  # noqa: PLC0415

    device_module = torch.get_device_module(device)
    if not device_module.is_available():
        message = (
            f"Device {device!r} is unavailable in PyTorch {torch.__version__}."
        )
        raise SystemExit(message)
    torch.set_num_threads(1)
