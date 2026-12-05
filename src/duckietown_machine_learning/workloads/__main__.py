"""Run an ML workload from the installed package."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from typing import TYPE_CHECKING

from . import _ACCELERATOR_DEVICES, _configure_device

if TYPE_CHECKING:
    from collections.abc import Callable


def _test_learner(arguments: argparse.Namespace) -> None:
    from ._validation import check_update  # noqa: PLC0415

    check_update(arguments.algorithm, arguments.device)


def _benchmark_learner(arguments: argparse.Namespace) -> None:
    from ._gym_learning import benchmark  # noqa: PLC0415

    benchmark(arguments.algorithm, arguments.device, arguments.execution)


def _compare_benchmarks(device: str, execution: str) -> None:
    from ._benchmark_suite import (  # noqa: PLC0415
        check_comparison_thresholds,
        measure_comparison,
    )

    comparison = measure_comparison(device, execution)
    report = json.dumps(comparison, allow_nan=False)
    sys.stdout.write(report + "\n")
    check_comparison_thresholds(comparison)


def _simulate_learner(arguments: argparse.Namespace) -> None:
    from ._matrix_learning import (  # noqa: PLC0415
        _SimulationRun,
        _wheel_table,
        execute,
        train,
    )

    run = _SimulationRun(
        arguments.algorithm,
        arguments.device,
        arguments.run,
        arguments.port,
        arguments.steps,
        arguments.seed,
        arguments.poses,
    )
    if arguments.job == "execute":
        execute(run)
    else:
        try:
            wheel_actions = (
                _wheel_table(arguments.wheel_action)
                if arguments.algorithm == "dqn"
                else ()
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        train(run, wheel_actions)


type _Workload = Callable[[argparse.Namespace], None]

_ALGORITHMS = ("a2c", "bc", "dagger", "ddpg", "dqn", "ppo", "sac", "td3")
_WORKLOADS: dict[str, _Workload] = {
    "test": _test_learner,
    "benchmark": _benchmark_learner,
    "train": _simulate_learner,
    "execute": _simulate_learner,
}
_SIMULATION_STEPS = {"train": (2, 2048), "execute": (1, 128)}
_MIN_WHEEL_ACTIONS = 2
_MAX_PORT = 65535
_MAX_SEED = 2**32 - 1


def _run_name(value: str) -> str:
    if re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", value) is None:
        message = (
            "expected a run name of up to 64 lowercase letters, digits, "
            "hyphens or underscores, starting with a letter"
        )
        raise argparse.ArgumentTypeError(message)
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    jobs = parser.add_subparsers(dest="job", required=True)
    for job in _WORKLOADS:
        command = jobs.add_parser(job, allow_abbrev=False)
        command.add_argument(
            "algorithm",
            nargs="?" if job == "benchmark" else None,
        )
        command.add_argument(
            "--device",
            choices=("cpu", *_ACCELERATOR_DEVICES),
            required=True,
        )
        command.add_argument(
            "--execution",
            choices=("local", "host-runner"),
            default="local",
            help="Execution location for benchmark reports.",
        )
        if job == "benchmark":
            command.add_argument(
                "--compare",
                action="store_true",
                help="Compare CPU with the selected accelerator on one host.",
            )
        if job in _SIMULATION_STEPS:
            command.add_argument("--run", type=_run_name, required=True)
            command.add_argument(
                "--port",
                type=int,
                action="append",
                help="Gym Engine DTPS port (repeatable; default 7501).",
            )
            command.add_argument(
                "--seed",
                type=int,
                default=7,
                help="Seed exploration and selection from supplied starts.",
            )
            command.add_argument(
                "--reset-pose",
                type=float,
                nargs=3,
                action="append",
                metavar=("X", "Y", "YAW"),
                help="Start in the Engine's frame (repeat to sample).",
            )
            command.add_argument(
                "--steps",
                type=int,
                default=_SIMULATION_STEPS[job][1],
                help=(
                    "Minimum collected action transitions across all replicas."
                    if job == "train"
                    else "Maximum transitions per replica."
                ),
            )
        if job == "train":
            command.add_argument(
                "--wheel-action",
                type=float,
                nargs=2,
                action="append",
                metavar=("LEFT", "RIGHT"),
                help="Normalized wheel action for DQN (repeatable, required).",
            )
            command.add_argument(
                "--expert",
                choices=("lane",),
                help="Opt in to the simulator lane expert for BC or DAgger.",
            )
    return parser


def _validate_recipe_options(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
) -> None:
    if arguments.algorithm == "dqn":
        if len(arguments.wheel_action or ()) < _MIN_WHEEL_ACTIONS:
            parser.error(
                "DQN requires at least two explicit --wheel-action pairs.",
            )
    elif arguments.wheel_action:
        parser.error("--wheel-action is only supported by DQN.")
    if arguments.algorithm in {"bc", "dagger"}:
        if arguments.expert != "lane":
            parser.error("BC and DAgger training require --expert lane.")
    elif arguments.expert is not None:
        parser.error("--expert is only supported by BC and DAgger.")


def _validate_simulation(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
) -> None:
    minimum_steps, _ = _SIMULATION_STEPS[arguments.job]
    if arguments.steps < minimum_steps:
        parser.error(
            f"--steps must be at least {minimum_steps} "
            f"for {arguments.job}.",
        )
    arguments.port = arguments.port or [7501]
    if any(not 1 <= port <= _MAX_PORT for port in arguments.port):
        parser.error(f"--port must be between 1 and {_MAX_PORT}.")
    if len(set(arguments.port)) != len(arguments.port):
        parser.error("Select each Engine port only once.")
    if not 0 <= arguments.seed <= _MAX_SEED:
        parser.error(f"--seed must be between 0 and {_MAX_SEED}.")
    arguments.poses = []
    for x_position, y_position, yaw in arguments.reset_pose or ():
        finite_coordinates = (
            math.isfinite(value) for value in (x_position, y_position, yaw)
        )
        if not all(finite_coordinates):
            parser.error("--reset-pose coordinates must be finite.")
        arguments.poses.append({"x": x_position, "y": y_position, "yaw": yaw})
    if arguments.job == "train":
        _validate_recipe_options(parser, arguments)


def main() -> None:
    """Resolve workloads before importing their dependencies."""
    parser = _parser()
    arguments = parser.parse_args()
    if arguments.job == "benchmark":
        if arguments.compare:
            if arguments.algorithm is not None:
                parser.error("--compare runs all algorithms.")
            if arguments.device not in _ACCELERATOR_DEVICES:
                parser.error("--compare requires --device cuda, mps, or xpu.")
            _compare_benchmarks(arguments.device, arguments.execution)
            return
        if arguments.algorithm is None:
            parser.error("Select an algorithm or use --compare.")
    if arguments.algorithm not in _ALGORITHMS:
        algorithm_names = ", ".join(_ALGORITHMS)
        parser.error(
            f"Unsupported algorithm {arguments.algorithm!r} "
            f"for {arguments.job}. "
            f"Available algorithms: {algorithm_names}.",
        )
    if arguments.job in _SIMULATION_STEPS:
        _validate_simulation(parser, arguments)
    _configure_device(arguments.device)
    _WORKLOADS[arguments.job](arguments)


if __name__ == "__main__":
    main()
