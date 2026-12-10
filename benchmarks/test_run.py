# Copyright (c) 2026 Duckietown contributors

# ruff: noqa: INP001
"""Test seeded learning and benchmark publication on CPU."""

from __future__ import annotations

import json
import sys
from contextlib import closing
from typing import TYPE_CHECKING
from unittest.mock import Mock, call, patch

import gymnasium
import pytest
import run
import torch

from duckietown_machine_learning.workloads import (
    _ALGORITHMS,
    _benchmark_suite,
    _configure_device,
    _gym_learning,
    _validation,
)
from duckietown_machine_learning.workloads.__main__ import main as workload

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from duckietown_machine_learning.workloads._benchmark_suite import (
        DeviceComparison,
        GymnasiumSnapshot,
        MultiSeedSnapshot,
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


@pytest.mark.parametrize(
    ("algorithm", "environment", "seed", "budget", "minimum_gain"),
    [
        ("a2c", "CartPole-v1", 53, 20_000, 300),
        ("a2c", "Pendulum-v1", 53, 48_000, 150),
        ("dqn", "CartPole-v1", 71, 6_000, 150),
        ("ppo", "Pendulum-v1", 29, 64_000, 650),
    ],
)
def test_gym_recipe_learns_within_transition_budget(
    algorithm: str,
    environment: str,
    seed: int,
    budget: int,
    minimum_gain: float,
) -> None:
    """Check learning on regression seeds with fixed budgets."""
    _configure_device("cpu")
    recipes = _gym_learning._BENCHMARKS[algorithm]  # noqa: SLF001
    recipe = next(case for case in recipes if case.environment == environment)
    evaluation_seeds = (401, 402, 403, 404, 405)
    with patch.object(_gym_learning, "_EVALUATION_SEEDS", evaluation_seeds):
        result = _gym_learning._benchmark(  # noqa: SLF001
            algorithm,
            "cpu",
            "local",
            recipe,
            training_seed=seed,
        )
    transitions = result["transitions"]
    gain = result["mean_improvement"]
    if (
        not budget <= transitions < budget + result["replicas"]
        or gain < minimum_gain
    ):
        pytest.fail(
            f"Expected gain >= {minimum_gain} in {budget} transitions "
            f"(plus final batch remainder); got {gain:.2f} in {transitions}",
        )


def _left_actions(observations: Tensor) -> Tensor:
    return torch.zeros(len(observations), dtype=torch.long)


def test_batched_evaluation_matches_independent_first_episodes() -> None:
    """Check batch reset seeds and first-episode boundaries."""
    seeds = _gym_learning._EVALUATION_SEEDS  # noqa: SLF001
    learner = Mock()
    learner.act.side_effect = _left_actions
    actual = _gym_learning._evaluate_seeds(  # noqa: SLF001
        learner,
        "CartPole-v1",
    )
    expected = []
    with closing(gymnasium.make("CartPole-v1")) as environment:
        for seed in seeds:
            environment.reset(seed=seed)
            episode_return = 0.0
            while True:
                _, reward, terminated, truncated, _ = environment.step(0)
                episode_return += float(reward)
                if terminated or truncated:
                    break
            expected.append(episode_return)
    first_observations = learner.act.call_args_list[0].args[0]
    if len(first_observations) != len(seeds) or actual != expected:
        pytest.fail(f"Expected one return per start: {expected}, got {actual}")


@pytest.fixture
def multi_seed_snapshot() -> MultiSeedSnapshot:
    """Start with the same recipe set in every synthetic seed run."""
    payload = run._SNAPSHOT.read_bytes()  # noqa: SLF001
    snapshot: GymnasiumSnapshot = json.loads(payload)
    seeds = list(_benchmark_suite.SWEEP_SEEDS)
    return {
        "schema_version": snapshot["schema_version"],
        "versions": snapshot["versions"],
        "training_seeds": seeds,
        "runs": [
            [
                {**result, "training_seed": seed}
                for result in snapshot["results"]
            ]
            for seed in seeds
        ],
    }


def test_multi_seed_publishes_spread_and_misses(
    tmp_path: Path,
    multi_seed_snapshot: MultiSeedSnapshot,
) -> None:
    """Save each seed, even on a miss, and render without training."""
    runs = multi_seed_snapshot["runs"]
    first_case = runs[0][0]
    task, learner = first_case["environment"], first_case["algorithm"]
    minimum = first_case["minimum_improvement"]
    initial = first_case["baseline_mean_return"]
    for index, results in enumerate(runs):
        result = results[0]
        gain = minimum - 50 if index == 0 else minimum + 200
        trained = initial + gain
        result["trained_returns"] = [trained] * len(result["evaluation_seeds"])
        result["trained_mean_return"] = trained
        result["mean_improvement"] = gain

    cpu_bytes = run._SNAPSHOT.read_bytes()  # noqa: SLF001
    comparison = _recorded_comparison("cuda", "local")
    comparison_text = json.dumps(comparison)
    original = run._REPORT.read_text(encoding="utf-8")  # noqa: SLF001
    original = run._replace_section(  # noqa: SLF001
        original,
        run._COMPARISON_BLOCK,  # noqa: SLF001
        run._render_comparison(comparison),  # noqa: SLF001
    )
    cpu = tmp_path / "gymnasium-cpu.json"
    multi_seed = tmp_path / "gymnasium-cpu-multi-seed.json"
    accelerator = tmp_path / "gymnasium-accelerator.json"
    report = tmp_path / "gymnasium.md"
    cpu.write_bytes(cpu_bytes)
    accelerator.write_text(comparison_text, encoding="utf-8")
    report.write_text(original, encoding="utf-8")

    with (
        patch.object(run, "_SNAPSHOT", cpu),
        patch.object(run, "_MULTI_SEED_SNAPSHOT", multi_seed),
        patch.object(run, "_COMPARISON_SNAPSHOT", accelerator),
        patch.object(run, "_REPORT", report),
        patch.object(_benchmark_suite, "_configure_device"),
        patch.object(
            _benchmark_suite,
            "measure_benchmarks",
            side_effect=runs,
        ) as measure,
    ):
        with (
            patch.object(sys, "argv", ["run.py", "--multi-seed"]),
            pytest.raises(SystemExit, match=f"cpu: {learner} / {task}"),
        ):
            run.main()

        expected_calls = [
            call("cpu", "local", training_seed=seed)
            for seed in multi_seed_snapshot["training_seeds"]
        ]
        updated = report.read_text(encoding="utf-8")
        expected_row = (
            f"| `{task}` | `{learner}` | {initial + minimum + 150:.2f} | "
            f"111.80 | {minimum:+g} | 4/5 |"
        )
        start = "<!-- BENCHMARK-MULTI-SEED:START -->"
        end = "<!-- BENCHMARK-MULTI-SEED:END -->"
        saved = json.loads(multi_seed.read_bytes())
        if (
            expected_row not in updated
            or saved["runs"] != runs
            or saved["training_seeds"] != multi_seed_snapshot["training_seeds"]
            or updated.partition(start)[0] != original.partition(start)[0]
            or updated.partition(end)[2] != original.partition(end)[2]
            or cpu.read_bytes() != cpu_bytes
            or accelerator.read_text(encoding="utf-8") != comparison_text
        ):
            pytest.fail("Incorrect sweep summary or modified other results.")

        report.write_text(
            updated.replace(expected_row, "stale"),
            encoding="utf-8",
        )
        with (
            patch.object(sys, "argv", ["run.py", "--check"]),
            pytest.raises(SystemExit, match="differ from the snapshots"),
        ):
            run.main()
        with patch.object(sys, "argv", ["run.py", "--render"]):
            run.main()
        if (
            report.read_text(encoding="utf-8") != updated
            or measure.call_args_list != expected_calls
        ):
            pytest.fail("Incorrect seed schedule or nonrepeatable rendering.")


@pytest.mark.parametrize("duplicate", ["recipe", "run"])
def test_multi_seed_rejects_incomplete_matrix(
    multi_seed_snapshot: MultiSeedSnapshot,
    duplicate: str,
) -> None:
    """Reject duplicates in place of a missing seed or recipe."""
    runs = multi_seed_snapshot["runs"]
    if duplicate == "recipe":
        runs[0][0] = runs[0][1]
        error = "exactly one result per recipe"
    else:
        runs[0] = runs[1]
        error = "cpu benchmark result"
    with pytest.raises(ValueError, match=error):
        run._render_multi_seed(multi_seed_snapshot)  # noqa: SLF001


@pytest.mark.parametrize("device", ["cuda", "mps", "xpu"])
def test_paired_benchmark_preserves_cpu_and_publishes_medians(
    tmp_path: Path,
    device: str,
) -> None:
    """Keep the CPU data and reproduce the new table from JSON."""
    snapshot = run._SNAPSHOT.read_bytes()  # noqa: SLF001
    original = run._REPORT.read_text(encoding="utf-8")  # noqa: SLF001
    measured = json.loads(snapshot)
    results = measured["results"]
    cpu_runs = [
        _timed_results(results, "cpu", rate) for rate in (10.0, 100.0, 40.0)
    ]
    accelerator_runs = [
        _timed_results(results, device, rate) for rate in (60.0, 40.0, 200.0)
    ]
    missed_case = accelerator_runs[1][0]
    learner = missed_case["algorithm"]
    task = missed_case["environment"]
    missed_case["trained_returns"] = missed_case["baseline_returns"]
    missed_case["trained_mean_return"] = missed_case["baseline_mean_return"]
    missed_case["mean_improvement"] = 0.0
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
    report = tmp_path / "gymnasium.md"
    cpu_path.write_bytes(snapshot)
    report.write_text(original, encoding="utf-8")
    with (
        patch.object(run, "_SNAPSHOT", cpu_path),
        patch.object(run, "_COMPARISON_SNAPSHOT", comparison_path),
        patch.object(run, "_REPORT", report),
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
            pytest.raises(SystemExit, match=f"{device}: {learner} / {task}"),
        ):
            run.main()
        configure.assert_called_once_with(device)
        device_order = ("cpu", device, device, "cpu", "cpu", device)
        measure.assert_has_calls(
            [call(device, "local") for device in device_order],
        )
        updated = report.read_text(encoding="utf-8")
        expected = (
            f"| `{task}` | `{learner}` | 3/3 | 2/3 | 40.0 | 60.0 | 1.50x |"
        )
        marker = "<!-- BENCHMARK-ACCELERATOR:START -->"
        if (
            expected not in updated
            or updated.partition(marker)[0] != original.partition(marker)[0]
            or cpu_path.read_bytes() != snapshot
        ):
            pytest.fail("Incorrect paired summary or modified CPU snapshot.")
        report.write_text(original, encoding="utf-8")
        with patch.object(sys, "argv", ["run.py", "--render"]):
            run.main()
        rendered = report.read_text(encoding="utf-8")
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
def test_paired_workload_emits_json_for_the_report(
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


def test_workload_defaults_to_testing_every_learner_on_cpu() -> None:
    """Check every learner without requiring an algorithm argument."""
    with (
        patch.object(sys, "argv", ["workloads", "test"]),
        patch.object(_validation, "check_update") as check,
    ):
        workload()
    if check.call_args_list != [call(name, "cpu") for name in _ALGORITHMS]:
        pytest.fail("The default test must cover every learner on CPU.")


def test_workload_saves_complete_snapshot_on_a_learning_miss(
    tmp_path: Path,
) -> None:
    """The default suite writes all cases before exiting on a miss."""
    source = run._SNAPSHOT.read_text(encoding="utf-8")  # noqa: SLF001
    snapshot: GymnasiumSnapshot = json.loads(source)
    results = snapshot["results"]
    missed = results[0]
    missed["mean_improvement"] = missed["minimum_improvement"] - 1
    output = tmp_path / "results.json"
    with (
        patch.object(
            sys,
            "argv",
            ["workloads", "benchmark", "--output", str(output)],
        ),
        patch.object(
            _benchmark_suite,
            "benchmark_results",
            return_value=iter(results),
        ) as measure,
        pytest.raises(SystemExit, match="below the learning threshold"),
    ):
        workload()
    measure.assert_called_once_with(
        "cpu",
        "local",
        algorithm=None,
        training_seed=results[0]["training_seed"],
    )
    saved = json.loads(output.read_text(encoding="utf-8"))
    if saved["results"] != results:
        pytest.fail("Expected all results, including the missed case.")
