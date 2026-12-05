# ruff: noqa: INP001
"""Measure every Gymnasium recipe and regenerate the README results."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, TypedDict

from duckietown_machine_learning.workloads import (
    _ACCELERATOR_DEVICES,
    _configure_device,
)
from duckietown_machine_learning.workloads.__main__ import _ALGORITHMS
from duckietown_machine_learning.workloads._benchmark_suite import (
    COMPARISON_SCHEMA,
    PAIRED_REPEATS,
    benchmark_versions,
    check_comparison_thresholds,
    check_thresholds,
    measure_benchmarks,
    measure_comparison,
)
from duckietown_machine_learning.workloads._gym_learning import (
    _BENCHMARKS,
    _EVALUATION_SEEDS,
    _REPLICAS,
    _TRAINING_SEED,
    meets_threshold,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from duckietown_machine_learning.workloads._benchmark_suite import (
        DeviceComparison,
    )
    from duckietown_machine_learning.workloads._gym_learning import (
        BenchmarkResult,
    )

_SCRIPT = Path(__file__)
_ROOT = _SCRIPT.resolve().parents[1]
_README = _ROOT / "README.md"
_SNAPSHOT = _ROOT / "benchmarks" / "gymnasium-cpu.json"
_COMPARISON_SNAPSHOT = _ROOT / "benchmarks" / "gymnasium-accelerator.json"
_CPU_BLOCK = "BENCHMARK-RESULTS"
_COMPARISON_BLOCK = "BENCHMARK-ACCELERATOR"
_NO_COMPARISON = "No paired accelerator measurements have been recorded yet."
_SCHEMA_VERSION = 1


class _Snapshot(TypedDict):
    schema_version: int
    versions: dict[str, str]
    results: list[BenchmarkResult]


def _measure_cpu() -> _Snapshot:
    _configure_device("cpu")
    versions = benchmark_versions()
    results = measure_benchmarks("cpu", "local")
    return {
        "schema_version": _SCHEMA_VERSION,
        "versions": versions,
        "results": results,
    }


def _case_key(result: BenchmarkResult) -> tuple[str, str]:
    return result["environment"], result["algorithm"]


def _validate_results(
    results: list[BenchmarkResult],
    device: str,
    execution: str,
) -> None:
    if set(_BENCHMARKS) != set(_ALGORITHMS):
        message = "Every supported learner needs a Gymnasium recipe."
        raise ValueError(message)
    recipes = {
        (recipe.environment, algorithm): recipe
        for algorithm, cases in _BENCHMARKS.items()
        for recipe in cases
    }
    keys = {_case_key(result) for result in results}
    if keys != recipes.keys() or len(keys) != len(results):
        message = "The snapshot must contain exactly one result per recipe."
        raise ValueError(message)
    for result in results:
        key = _case_key(result)
        recipe = recipes[key]
        evaluation_seeds = tuple(result["evaluation_seeds"])
        rate = result["transitions_per_second"]
        if (
            result["device"] != device
            or result["execution"] != execution
            or result["replicas"] != _REPLICAS
            or result["training_seed"] != _TRAINING_SEED
            or evaluation_seeds != _EVALUATION_SEEDS
            or result["transitions"] < recipe.transitions
            or result["minimum_improvement"] != recipe.minimum_improvement
            or not isfinite(rate)
            or rate <= 0
        ):
            message = f"{device} benchmark result for {key} is invalid."
            raise ValueError(message)


def _validate_comparison(comparison: DeviceComparison) -> None:
    if comparison["schema_version"] != COMPARISON_SCHEMA:
        message = "Unsupported device comparison schema."
        raise ValueError(message)
    hardware = comparison["hardware"]
    pairs = comparison["pairs"]
    execution = comparison["execution"]
    device = comparison["accelerator"]
    if (
        len(pairs) != PAIRED_REPEATS
        or execution not in {"local", "host-runner"}
        or device not in _ACCELERATOR_DEVICES
        or not all(
            (
                hardware["accelerator_name"],
                hardware["architecture"],
                hardware["operating_system"],
                hardware["system_version"],
            ),
        )
    ):
        message = "Expected three paired runs with device and host metadata."
        raise ValueError(message)
    if device == "mps" and comparison.get("mps_fallback") is not False:
        message = "MPS measurements must be taken with CPU fallback disabled."
        raise ValueError(message)
    for pair in pairs:
        _validate_results(pair["cpu"], "cpu", execution)
        _validate_results(pair["accelerator"], device, execution)


def _render_cpu(snapshot: _Snapshot) -> str:
    if snapshot["schema_version"] != _SCHEMA_VERSION:
        message = "Unsupported Gymnasium benchmark snapshot schema."
        raise ValueError(message)
    versions = snapshot["versions"]
    results = snapshot["results"]
    _validate_results(results, "cpu", "local")
    first = results[0]
    seeds = first["evaluation_seeds"]
    evaluation_seeds = ", ".join(str(seed) for seed in seeds)
    lines = [
        f"CPU run with Python {versions['python']}, PyTorch "
        f"{versions['torch']}, and Gymnasium {versions['gymnasium']}.",
        f"Training: {first['replicas']} replicas, "
        f"seed {first['training_seed']}.",
        f"Evaluation reset seeds: {evaluation_seeds}.",
        "",
        "| Task | Learner | Transitions | Expert labels | Initial mean | "
        "Trained mean | Gain | Minimum gain | Result |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in sorted(results, key=_case_key):
        expert_labels = result["expert_steps"] + result["learner_steps"]
        status = "Pass" if meets_threshold(result) else "Fail"
        lines.append(
            f"| `{result['environment']}` | `{result['algorithm']}` | "
            f"{result['transitions']:,} | {expert_labels:,} | "
            f"{result['baseline_mean_return']:.2f} | "
            f"{result['trained_mean_return']:.2f} | "
            f"{result['mean_improvement']:+.2f} | "
            f"{result['minimum_improvement']:+g} | {status} |",
        )
    return "\n".join(lines)


def _group_by_case(
    runs: Iterable[list[BenchmarkResult]],
) -> dict[tuple[str, str], list[BenchmarkResult]]:
    grouped = defaultdict(list)
    for results in runs:
        for result in results:
            grouped[_case_key(result)].append(result)
    return grouped


def _render_comparison(comparison: DeviceComparison) -> str:
    _validate_comparison(comparison)
    hardware = comparison["hardware"]
    versions = comparison["versions"]
    pairs = comparison["pairs"]
    device = comparison["accelerator"]
    label = device.upper()
    accelerator_name = hardware["accelerator_name"]
    if hardware["host_model"] is not None:
        accelerator_name += f" (`{hardware['host_model']}`)"
    repeat_count = len(pairs)
    cpu_cases = _group_by_case(pair["cpu"] for pair in pairs)
    accelerator_cases = _group_by_case(pair["accelerator"] for pair in pairs)
    fallback_note = " MPS fallback disabled." if device == "mps" else ""
    lines = [
        f"{label}: {accelerator_name}, {hardware['operating_system']} "
        f"{hardware['system_version']} ({hardware['architecture']}).",
        f"PyTorch {versions['torch']}, Python {versions['python']}, "
        f"Gymnasium {versions['gymnasium']}.",
        f"{repeat_count} paired repeats, {_REPLICAS} replicas, "
        f"training seed {_TRAINING_SEED}.{fallback_note}",
        "",
        f"| Task | Learner | CPU passes | {label} passes | "
        "CPU transitions/s | "
        f"{label} transitions/s | {label}/CPU |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (environment, algorithm), cpu_results in sorted(cpu_cases.items()):
        accelerator_results = accelerator_cases[environment, algorithm]
        cpu_passes = sum(meets_threshold(result) for result in cpu_results)
        accelerator_passes = sum(
            meets_threshold(result) for result in accelerator_results
        )
        cpu_rate = median(
            result["transitions_per_second"] for result in cpu_results
        )
        accelerator_rate = median(
            result["transitions_per_second"] for result in accelerator_results
        )
        speedup = accelerator_rate / cpu_rate
        lines.append(
            f"| `{environment}` | `{algorithm}` | "
            f"{cpu_passes}/{repeat_count} | "
            f"{accelerator_passes}/{repeat_count} | "
            f"{cpu_rate:,.1f} | {accelerator_rate:,.1f} | {speedup:.2f}x |",
        )
    snapshot_name = _COMPARISON_SNAPSHOT.name
    lines.extend(["", f"[Raw measurements](benchmarks/{snapshot_name})."])
    return "\n".join(lines)


def _replace_section(readme: str, block: str, table: str) -> str:
    start_marker = f"<!-- {block}:START -->"
    end_marker = f"<!-- {block}:END -->"
    before, _, remaining = readme.partition(start_marker)
    _, end, after = remaining.partition(end_marker)
    if (
        readme.count(start_marker) != 1
        or readme.count(end_marker) != 1
        or not end
    ):
        message = f"The README needs exactly one ordered {block} block."
        raise ValueError(message)
    return f"{before}{start_marker}\n\n{table}\n\n{end_marker}{after}"


def _published_readme(readme: str) -> str:
    payload = _SNAPSHOT.read_text(encoding="utf-8")
    snapshot: _Snapshot = json.loads(payload)
    cpu_table = _render_cpu(snapshot)
    updated = _replace_section(readme, _CPU_BLOCK, cpu_table)
    if _COMPARISON_SNAPSHOT.exists():
        payload = _COMPARISON_SNAPSHOT.read_text(encoding="utf-8")
        comparison: DeviceComparison = json.loads(payload)
        comparison_table = _render_comparison(comparison)
    else:
        comparison_table = _NO_COMPARISON
    return _replace_section(updated, _COMPARISON_BLOCK, comparison_table)


def _publish(
    path: Path,
    snapshot: _Snapshot | DeviceComparison,
    block: str,
    table: str,
) -> None:
    readme = _README.read_text(encoding="utf-8")
    updated = _replace_section(readme, block, table)
    payload = json.dumps(snapshot, indent=2, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8")
    _README.write_text(updated, encoding="utf-8")


def main() -> None:
    """Measure, render, or verify the published benchmarks."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare",
        action="store_true",
        help="Compare CPU with the selected accelerator on one host.",
    )
    mode.add_argument(
        "--render",
        action="store_true",
        help="Refresh the README from recorded data without training.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify the README against the recorded data without training.",
    )
    parser.add_argument(
        "--device",
        choices=_ACCELERATOR_DEVICES,
        help="Accelerator for --compare.",
    )
    arguments = parser.parse_args()
    if arguments.compare and arguments.device is None:
        parser.error("--compare requires --device cuda, mps, or xpu.")
    if not arguments.compare and arguments.device is not None:
        parser.error("--device is only used with --compare.")
    if arguments.check or arguments.render:
        readme = _README.read_text(encoding="utf-8")
        updated = _published_readme(readme)
        if arguments.render:
            _README.write_text(updated, encoding="utf-8")
        elif readme != updated:
            message = "README benchmark results differ from the snapshots."
            raise SystemExit(message)
    elif arguments.compare:
        comparison = measure_comparison(arguments.device, "local")
        table = _render_comparison(comparison)
        _publish(_COMPARISON_SNAPSHOT, comparison, _COMPARISON_BLOCK, table)
        check_comparison_thresholds(comparison)
    else:
        snapshot = _measure_cpu()
        table = _render_cpu(snapshot)
        _publish(_SNAPSHOT, snapshot, _CPU_BLOCK, table)
        check_thresholds(snapshot["results"])


if __name__ == "__main__":
    main()
