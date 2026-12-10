# Copyright (c) 2026 Duckietown contributors

"""Collect repeatable CPU and accelerator results in one process."""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import version
from platform import mac_ver, machine, python_version, release, system
from typing import TYPE_CHECKING, NotRequired, TypedDict

import torch

from . import _ACCELERATOR_DEVICES, _configure_device
from ._gym_learning import _TRAINING_SEED, benchmark_results, meets_threshold

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._gym_learning import BenchmarkResult

COMPARISON_SCHEMA = 1
PAIRED_REPEATS = 3
GYMNASIUM_SCHEMA = 1
SWEEP_SEEDS = (109, 127, 149, 167, 191)


class GymnasiumSnapshot(TypedDict):
    """Results from one training seed."""

    schema_version: int
    versions: dict[str, str]
    results: list[BenchmarkResult]


class MultiSeedSnapshot(TypedDict):
    """Results from the fixed CPU seed sweep."""

    schema_version: int
    versions: dict[str, str]
    training_seeds: list[int]
    runs: list[list[BenchmarkResult]]


class _Hardware(TypedDict):
    operating_system: str
    system_version: str
    architecture: str
    accelerator_name: str
    host_model: str | None


class _DevicePair(TypedDict):
    cpu: list[BenchmarkResult]
    accelerator: list[BenchmarkResult]


class DeviceComparison(TypedDict):
    """Same-host measurements and their runtime metadata."""

    schema_version: int
    versions: dict[str, str]
    hardware: _Hardware
    execution: str
    accelerator: str
    mps_fallback: NotRequired[bool]
    pairs: list[_DevicePair]


def benchmark_versions() -> dict[str, str]:
    """Record the versions used for the same training workloads."""
    versions = {"python": python_version()}
    for package in ("gymnasium", "numpy", "tensordict", "torch", "torchrl"):
        versions[package] = version(package)
    return versions


def measure_benchmarks(
    device: str,
    execution: str,
    *,
    algorithm: str | None = None,
    training_seed: int = _TRAINING_SEED,
) -> list[BenchmarkResult]:
    """Keep raw results for each selected Gymnasium recipe."""
    results = []
    for result in benchmark_results(
        device,
        execution,
        algorithm=algorithm,
        training_seed=training_seed,
    ):
        results.append(result)
        sys.stderr.write(
            f"{device}: {result['algorithm']} / {result['environment']}: "
            f"mean return gain {result['mean_improvement']:+.2f}\n",
        )
    return results


def measure_gymnasium(
    device: str,
    execution: str,
    *,
    algorithm: str | None = None,
) -> GymnasiumSnapshot:
    """Collect and label a single-seed run."""
    _configure_device(device)
    return {
        "schema_version": GYMNASIUM_SCHEMA,
        "versions": benchmark_versions(),
        "results": measure_benchmarks(device, execution, algorithm=algorithm),
    }


def measure_multi_seed(execution: str) -> MultiSeedSnapshot:
    """Repeat all Gymnasium recipes on CPU across the sweep seeds."""
    _configure_device("cpu")
    versions = benchmark_versions()
    runs = []
    for seed in SWEEP_SEEDS:
        sys.stderr.write(f"Training seed {seed}\n")
        runs.append(measure_benchmarks("cpu", execution, training_seed=seed))
    return {
        "schema_version": GYMNASIUM_SCHEMA,
        "versions": versions,
        "training_seeds": list(SWEEP_SEEDS),
        "runs": runs,
    }


def _host_hardware(device: str) -> _Hardware:
    operating_system = system()
    system_version = release()
    host_model = None
    if device == "mps":
        operating_system = "macOS"
        system_version, _, _ = mac_ver()
        mac_details = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "hw.model", "machdep.cpu.brand_string"],
            capture_output=True,
            check=True,
            text=True,
            timeout=5,
        )
        host_model, accelerator_name = mac_details.stdout.splitlines()
    else:
        device_module = torch.get_device_module(device)
        accelerator_name = device_module.get_device_name()
    return {
        "operating_system": operating_system,
        "system_version": system_version,
        "architecture": machine(),
        "accelerator_name": accelerator_name,
        "host_model": host_model,
    }


def measure_comparison(device: str, execution: str) -> DeviceComparison:
    """Repeat the same seeded recipes on both devices."""
    if device not in _ACCELERATOR_DEVICES:
        message = "Choose cuda, mps, or xpu for the accelerator comparison."
        raise ValueError(message)
    _configure_device(device)
    hardware = _host_hardware(device)
    versions = benchmark_versions()
    pairs: list[_DevicePair] = []
    for repeat in range(PAIRED_REPEATS):
        sys.stderr.write(f"Paired run {repeat + 1}/{PAIRED_REPEATS}\n")
        # Alternate device order to reduce warm-up and thermal bias.
        devices = ("cpu", device) if repeat % 2 == 0 else (device, "cpu")
        results = {}
        for current_device in devices:
            results[current_device] = measure_benchmarks(
                current_device,
                execution,
            )
        pairs.append({"cpu": results["cpu"], "accelerator": results[device]})
    comparison: DeviceComparison = {
        "schema_version": COMPARISON_SCHEMA,
        "versions": versions,
        "hardware": hardware,
        "execution": execution,
        "accelerator": device,
        "pairs": pairs,
    }
    if device == "mps":
        comparison["mps_fallback"] = False
    return comparison


def check_thresholds(results: Iterable[BenchmarkResult]) -> None:
    """Report learning misses after saving the measurements."""
    failures = {
        f"{result['device']}: {result['algorithm']} / {result['environment']}"
        for result in results
        if not meets_threshold(result)
    }
    if failures:
        failed_cases = ", ".join(sorted(failures))
        message = (
            f"Recorded results below the learning threshold: {failed_cases}"
        )
        raise SystemExit(message)


def check_comparison_thresholds(comparison: DeviceComparison) -> None:
    """Check all repeats on both devices."""
    results = []
    for pair in comparison["pairs"]:
        results.extend(pair["cpu"])
        results.extend(pair["accelerator"])
    check_thresholds(results)
