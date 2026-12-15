# ruff: noqa: INP001
"""Measure all Gymnasium recipes and regenerate the report."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev
from typing import TYPE_CHECKING

from duckietown_machine_learning.workloads import (
    _ACCELERATOR_DEVICES,
    _ALGORITHMS,
    _counted,
)
from duckietown_machine_learning.workloads._benchmark_suite import (
    COMPARISON_SCHEMA,
    GYMNASIUM_SCHEMA,
    PAIRED_REPEATS,
    SWEEP_SEEDS,
    check_comparison_thresholds,
    check_thresholds,
    measure_comparison,
    measure_gymnasium,
    measure_multi_seed,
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
        GymnasiumSnapshot,
        MultiSeedSnapshot,
    )
    from duckietown_machine_learning.workloads._gym_learning import (
        BenchmarkResult,
    )

_DIRECTORY = Path(__file__).resolve().parent
_REPORT = _DIRECTORY / "gymnasium.md"
_SNAPSHOT = _DIRECTORY / "gymnasium-cpu.json"
_MULTI_SEED_SNAPSHOT = _DIRECTORY / "gymnasium-cpu-multi-seed.json"
_COMPARISON_SNAPSHOT = _DIRECTORY / "gymnasium-accelerator.json"
_CPU_BLOCK = "BENCHMARK-RESULTS"
_MULTI_SEED_BLOCK = "BENCHMARK-MULTI-SEED"
_COMPARISON_BLOCK = "BENCHMARK-ACCELERATOR"
_NO_COMPARISON = "No paired accelerator measurements have been recorded yet."


def _case_key(result: BenchmarkResult) -> tuple[str, str]:
    return result["environment"], result["algorithm"]


def _validate_results(
    results: list[BenchmarkResult],
    device: str,
    execution: str,
    *,
    training_seed: int = _TRAINING_SEED,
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
        environment_count = result.get(
            "environment_count", result.get("replicas"),
        )
        if (
            result["device"] != device
            or result["execution"] != execution
            or environment_count != _REPLICAS
            or result["training_seed"] != training_seed
            or evaluation_seeds != _EVALUATION_SEEDS
            or result["transitions"] < recipe.transitions
            or result["minimum_improvement"] != recipe.minimum_improvement
            or not isfinite(result["trained_mean_return"])
            or not isfinite(result["mean_improvement"])
            or not isfinite(rate)
            or rate <= 0
        ):
            message = f"{device} benchmark result for {key} is invalid."
            raise ValueError(message)


def _validate_comparison(comparison: DeviceComparison) -> None:
    if comparison["schema_version"] not in (1, COMPARISON_SCHEMA):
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


def _render_cpu(snapshot: GymnasiumSnapshot) -> str:
    if snapshot["schema_version"] not in (1, GYMNASIUM_SCHEMA):
        message = "Unsupported Gymnasium benchmark snapshot schema."
        raise ValueError(message)
    versions = snapshot["versions"]
    results = snapshot["results"]
    _validate_results(results, "cpu", "local")
    first = results[0]
    seeds = first["evaluation_seeds"]
    evaluation_seeds = ", ".join(str(seed) for seed in seeds)
    lines = [
        (f"CPU run with Python {versions['python']}, PyTorch "
        f"{versions['torch']}, and Gymnasium {versions['gymnasium']}."),
        (f"Training: {_counted(_REPLICAS, 'environment')}, "
        f"seed {first['training_seed']}."),
        f"Evaluation reset seeds: {evaluation_seeds}.",
        "",
        ("| Task | Learner | Transitions | Expert labels | Initial mean | "
        "Trained mean | Gain | Minimum gain | Result |"),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    ordered_results = sorted(results, key=_case_key)
    for result in ordered_results:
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
    lines.extend(["", f"[Raw measurements]({_SNAPSHOT.name})."])
    return "\n".join(lines)


def _group_by_case(
    runs: Iterable[list[BenchmarkResult]],
) -> dict[tuple[str, str], list[BenchmarkResult]]:
    grouped = defaultdict(list)
    for results in runs:
        for result in results:
            grouped[_case_key(result)].append(result)
    return grouped


def _render_multi_seed(snapshot: MultiSeedSnapshot) -> str:
    if snapshot["schema_version"] not in (1, GYMNASIUM_SCHEMA):
        message = "Unsupported multi-seed benchmark snapshot schema."
        raise ValueError(message)
    seeds = snapshot["training_seeds"]
    runs = snapshot["runs"]
    if tuple(seeds) != SWEEP_SEEDS or len(runs) != len(seeds):
        message = "Expected one complete benchmark run per sweep seed."
        raise ValueError(message)
    for seed, results in zip(seeds, runs, strict=True):
        _validate_results(results, "cpu", "local", training_seed=seed)

    versions = snapshot["versions"]
    training_seeds = ", ".join(map(str, seeds))
    evaluation_seeds = ", ".join(map(str, _EVALUATION_SEEDS))
    lines = [
        (f"CPU run with Python {versions['python']}, PyTorch "
        f"{versions['torch']}, and Gymnasium {versions['gymnasium']}."),
        (f"Training: {_counted(_REPLICAS, 'environment')}, "
         f"seeds {training_seeds}."),
        f"Evaluation reset seeds: {evaluation_seeds}.",
        "",
        ("| Task | Learner | Trained mean | Across-seed SD | Minimum gain | "
        "Seeds passed |"),
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for (environment, algorithm), results in sorted(
        _group_by_case(runs).items(),
    ):
        returns = [result["trained_mean_return"] for result in results]
        minimum_gain = results[0]["minimum_improvement"]
        passes = sum(meets_threshold(result) for result in results)
        lines.append(
            f"| `{environment}` | `{algorithm}` | {mean(returns):.2f} | "
            f"{stdev(returns):.2f} | {minimum_gain:+g} | "
            f"{passes}/{len(seeds)} |",
        )
    snapshot_name = _MULTI_SEED_SNAPSHOT.name
    lines.extend(["", f"[Raw measurements]({snapshot_name})."])
    return "\n".join(lines)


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
        (f"{label}: {accelerator_name}, {hardware['operating_system']} "
        f"{hardware['system_version']} ({hardware['architecture']})."),
        (f"PyTorch {versions['torch']}, Python {versions['python']}, "
        f"Gymnasium {versions['gymnasium']}."),
        (f"{_counted(repeat_count, 'paired repeat')}, "
         f"{_counted(_REPLICAS, 'environment')}, "
        f"training seed {_TRAINING_SEED}.{fallback_note}"),
        "",
        (f"| Task | Learner | CPU passes | {label} passes | "
        "CPU transitions/s | "
        f"{label} transitions/s | {label}/CPU |"),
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
    lines.extend(["", f"[Raw measurements]({snapshot_name})."])
    return "\n".join(lines)


def _replace_section(report: str, block: str, table: str) -> str:
    start_marker = f"<!-- {block}:START -->"
    end_marker = f"<!-- {block}:END -->"
    before, _, remaining = report.partition(start_marker)
    _, end, after = remaining.partition(end_marker)
    if (
        report.count(start_marker) != 1
        or report.count(end_marker) != 1
        or not end
    ):
        message = f"The report needs exactly one ordered {block} block."
        raise ValueError(message)
    return f"{before}{start_marker}\n\n{table}\n\n{end_marker}{after}"


def _published_report(report: str) -> str:
    payload = _SNAPSHOT.read_text(encoding="utf-8")
    snapshot: GymnasiumSnapshot = json.loads(payload)
    cpu_table = _render_cpu(snapshot)
    updated = _replace_section(report, _CPU_BLOCK, cpu_table)
    payload = _MULTI_SEED_SNAPSHOT.read_text(encoding="utf-8")
    multi_seed: MultiSeedSnapshot = json.loads(payload)
    updated = _replace_section(
        updated,
        _MULTI_SEED_BLOCK,
        _render_multi_seed(multi_seed),
    )
    if _COMPARISON_SNAPSHOT.exists():
        payload = _COMPARISON_SNAPSHOT.read_text(encoding="utf-8")
        comparison: DeviceComparison = json.loads(payload)
        comparison_table = _render_comparison(comparison)
    else:
        comparison_table = _NO_COMPARISON
    return _replace_section(updated, _COMPARISON_BLOCK, comparison_table)


def _publish(
    path: Path,
    snapshot: GymnasiumSnapshot | MultiSeedSnapshot | DeviceComparison,
    block: str,
    table: str,
) -> None:
    report = _REPORT.read_text(encoding="utf-8")
    updated = _replace_section(report, block, table)
    payload = json.dumps(snapshot, indent=2, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8")
    _REPORT.write_text(updated, encoding="utf-8")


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
        "--multi-seed",
        action="store_true",
        help="Repeat every CPU recipe across the fixed training seeds.",
    )
    mode.add_argument(
        "--render",
        action="store_true",
        help="Refresh the report from recorded data without training.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify the report against recorded data without training.",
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
        report = _REPORT.read_text(encoding="utf-8")
        updated = _published_report(report)
        if arguments.render:
            _REPORT.write_text(updated, encoding="utf-8")
        elif report != updated:
            message = "Gymnasium benchmark results differ from the snapshots."
            raise SystemExit(message)
    elif arguments.compare:
        comparison = measure_comparison(arguments.device, "local")
        table = _render_comparison(comparison)
        _publish(_COMPARISON_SNAPSHOT, comparison, _COMPARISON_BLOCK, table)
        check_comparison_thresholds(comparison)
    elif arguments.multi_seed:
        multi_seed = measure_multi_seed("local")
        table = _render_multi_seed(multi_seed)
        _publish(_MULTI_SEED_SNAPSHOT, multi_seed, _MULTI_SEED_BLOCK, table)
        check_thresholds(
            result for results in multi_seed["runs"] for result in results
        )
    else:
        snapshot = measure_gymnasium("cpu", "local")
        table = _render_cpu(snapshot)
        _publish(_SNAPSHOT, snapshot, _CPU_BLOCK, table)
        check_thresholds(snapshot["results"])


if __name__ == "__main__":
    main()
