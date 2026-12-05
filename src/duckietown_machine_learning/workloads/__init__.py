"""Algorithm validation and benchmark workloads."""

import os

__all__ = ["_ACCELERATOR_DEVICES", "_configure_device"]

_ACCELERATOR_DEVICES = ("cuda", "mps", "xpu")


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
