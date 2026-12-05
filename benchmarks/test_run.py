# ruff: noqa: INP001
"""Test paired benchmark publication without an MPS device."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING
from unittest.mock import call, patch

import pytest
import run

from duckietown_machine_learning.workloads import _benchmark_suite
from duckietown_machine_learning.workloads.__main__ import main as workload

if TYPE_CHECKING:
    from pathlib import Path

    from duckietown_machine_learning.workloads._benchmark_suite import (
        DeviceComparison,
        _Hardware,
    )
    from duckietown_machine_learning.workloads._gym_learning import (
        BenchmarkResult,
    )


def _timed_results(
    results: list[BenchmarkResult],
    device: str,
    rate: float,
    *,
    execution: str = "local",
) -> list[BenchmarkResult]:
    return [
        {
            **result,
            "device": device,
            "execution": execution,
            "training_seconds": result["transitions"] / rate,
            "transitions_per_second": rate,
        }
        for result in results
    ]


def _test_hardware(device: str) -> _Hardware:
    is_mac = device == "mps"
    return {
        "operating_system": "macOS" if is_mac else "Linux",
        "system_version": "15.0" if is_mac else "6.14",
        "architecture": "arm64" if is_mac else "x86_64",
        "accelerator_name": "Test accelerator",
        "host_model": "TestMac" if is_mac else None,
    }


def _recorded_comparison(device: str, execution: str) -> DeviceComparison:
    payload = run._SNAPSHOT.read_text(encoding="utf-8")  # noqa: SLF001
    snapshot = json.loads(payload)
    results = snapshot["results"]
    cpu = _timed_results(results, "cpu", 20.0, execution=execution)
    accelerator = _timed_results(results, device, 50.0, execution=execution)
    comparison: DeviceComparison = {
        "schema_version": 1,
        "versions": snapshot["versions"],
        "hardware": _test_hardware(device),
        "accelerator": device,
        "execution": execution,
        "pairs": [{"cpu": cpu, "accelerator": accelerator}] * 3,
    }
    if device == "mps":
        comparison["mps_fallback"] = False
    return comparison


@pytest.mark.parametrize("device", ["cuda", "mps", "xpu"])
def test_paired_benchmark_preserves_cpu_and_publishes_medians(
    tmp_path: Path,
    device: str,
) -> None:
    """Keep the CPU data and reproduce the new table from JSON."""
    snapshot = run._SNAPSHOT.read_bytes()  # noqa: SLF001
    original = run._README.read_text(encoding="utf-8")  # noqa: SLF001
    measured = json.loads(snapshot)
    results = measured["results"]
    cpu_runs = [
        _timed_results(results, "cpu", rate) for rate in (10.0, 100.0, 40.0)
    ]
    accelerator_runs = [
        _timed_results(results, device, rate) for rate in (60.0, 40.0, 200.0)
    ]
    for result in accelerator_runs[1]:
        if result["algorithm"] == "dqn":
            result["trained_returns"] = result["baseline_returns"]
            result["trained_mean_return"] = result["baseline_mean_return"]
            result["mean_improvement"] = 0.0
    runs = [
        cpu_runs[0],
        accelerator_runs[0],
        accelerator_runs[1],
        cpu_runs[1],
        cpu_runs[2],
        accelerator_runs[2],
    ]
    hardware = _test_hardware(device)
    cpu_path = tmp_path / "gymnasium-cpu.json"
    comparison_path = tmp_path / "gymnasium-accelerator.json"
    readme = tmp_path / "README.md"
    cpu_path.write_bytes(snapshot)
    readme.write_text(original, encoding="utf-8")
    with (
        patch.object(run, "_SNAPSHOT", cpu_path),
        patch.object(run, "_COMPARISON_SNAPSHOT", comparison_path),
        patch.object(run, "_README", readme),
        patch.object(
            _benchmark_suite,
            "_host_hardware",
            return_value=hardware,
        ),
        patch.object(_benchmark_suite, "_configure_device") as configure,
        patch.object(
            _benchmark_suite,
            "measure_benchmarks",
            side_effect=runs,
        ) as measure,
    ):
        with (
            patch.object(
                sys,
                "argv",
                ["run.py", "--compare", "--device", device],
            ),
            pytest.raises(SystemExit, match=f"{device}: dqn / CartPole-v1"),
        ):
            run.main()
        configure.assert_called_once_with(device)
        device_order = ("cpu", device, device, "cpu", "cpu", device)
        measure.assert_has_calls(
            [call(device, "local") for device in device_order],
        )
        updated = readme.read_text(encoding="utf-8")
        expected = (
            "| `CartPole-v1` | `dqn` | 3/3 | 2/3 | 40.0 | 60.0 | 1.50x |"
        )
        marker = "<!-- BENCHMARK-ACCELERATOR:START -->"
        if (
            expected not in updated
            or updated.partition(marker)[0] != original.partition(marker)[0]
            or cpu_path.read_bytes() != snapshot
        ):
            pytest.fail("Incorrect paired summary or modified CPU snapshot.")
        readme.write_text(original, encoding="utf-8")
        with patch.object(sys, "argv", ["run.py", "--render"]):
            run.main()
        rendered = readme.read_text(encoding="utf-8")
        if rendered != updated or measure.call_count != len(runs):
            pytest.fail("Rendering differs or unexpectedly ran training.")


def test_rejects_mixed_execution_locations() -> None:
    """Do not splice a delegated result into a local pair."""
    comparison = _recorded_comparison("cuda", "local")
    accelerator_results = comparison["pairs"][0]["accelerator"]
    accelerator_results[0]["execution"] = "host-runner"
    with pytest.raises(ValueError, match="cuda benchmark result"):
        run._render_comparison(comparison)  # noqa: SLF001


@pytest.mark.parametrize("device", ["cuda", "mps", "xpu"])
def test_paired_workload_emits_json_for_the_readme(
    capsys: pytest.CaptureFixture[str],
    device: str,
) -> None:
    """Render the same data when measured through DTS on the host."""
    comparison = _recorded_comparison(device, "host-runner")
    arguments = [
        "workloads",
        "benchmark",
        "--compare",
        "--device",
        device,
        "--execution",
        "host-runner",
    ]
    with (
        patch.object(sys, "argv", arguments),
        patch.object(
            _benchmark_suite,
            "measure_comparison",
            return_value=comparison,
        ) as measure,
    ):
        workload()
    measure.assert_called_once_with(device, "host-runner")
    captured = capsys.readouterr()
    decoded = json.loads(captured.out)
    table = run._render_comparison(decoded)  # noqa: SLF001
    if (
        decoded != comparison
        or f"{device.upper()}/CPU" not in table
        or "| 20.0 | 50.0 | 2.50x |" not in table
    ):
        pytest.fail("The workload did not publish the same report as DTS.")
