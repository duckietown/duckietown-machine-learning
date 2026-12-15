"""Run an ML workload from the installed package."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

from . import _ACCELERATOR_DEVICES, _ALGORITHMS, _configure_device

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._domain_randomization import _EpisodeProfile


def _test_learner(arguments: argparse.Namespace) -> None:
    from ._validation import check_update  # noqa: PLC0415

    algorithms = (
        (arguments.algorithm,)
        if arguments.algorithm is not None
        else _ALGORITHMS
    )
    for algorithm in algorithms:
        check_update(algorithm, arguments.device)


def _write_benchmark(snapshot: object, output: str | None) -> None:
    if output is None or output == "-":
        payload = json.dumps(snapshot, allow_nan=False)
        sys.stdout.write(payload + "\n")
        return
    path = Path(output)
    payload = json.dumps(snapshot, indent=2, allow_nan=False)
    try:
        path.write_text(payload + "\n", encoding="utf-8")
    except OSError as error:
        message = f"Could not write benchmark results to {path}: {error}"
        raise SystemExit(message) from error
    sys.stderr.write(f"Benchmark results saved to {path}.\n")


def _benchmark_lane(arguments: argparse.Namespace) -> None:
    from ._matrix_benchmark import (  # noqa: PLC0415
        measure_lane_benchmark,
        render_lane_benchmark,
    )

    with redirect_stdout(sys.stderr):
        snapshot = measure_lane_benchmark(arguments.port)
    if arguments.output is None:
        sys.stdout.write(render_lane_benchmark(snapshot))
    else:
        _write_benchmark(snapshot, arguments.output)


def _benchmark_learner(arguments: argparse.Namespace) -> None:
    if arguments.duckiematrix:
        _benchmark_lane(arguments)
        return

    from ._benchmark_suite import (  # noqa: PLC0415
        check_comparison_thresholds,
        check_thresholds,
        measure_comparison,
        measure_gymnasium,
        measure_multi_seed,
    )

    device, execution = arguments.device, arguments.execution
    output = arguments.output
    if arguments.compare:
        comparison = measure_comparison(device, execution)
        _write_benchmark(comparison, output)
        check_comparison_thresholds(comparison)
    elif arguments.multi_seed:
        sweep = measure_multi_seed(execution)
        _write_benchmark(sweep, output)
        check_thresholds(result for run in sweep["runs"] for result in run)
    elif arguments.algorithm is not None and output is None:
        from ._gym_learning import benchmark  # noqa: PLC0415

        _configure_device(device)
        benchmark(arguments.algorithm, device, execution)
    else:
        snapshot = measure_gymnasium(
            device,
            execution,
            algorithm=arguments.algorithm,
        )
        _write_benchmark(snapshot, output)
        check_thresholds(snapshot["results"])


def _episode_profile(arguments: argparse.Namespace) -> _EpisodeProfile | None:
    if arguments.domain_randomization_record is None:
        return None
    try:
        from duckietown_messages.simulation import (  # noqa: PLC0415
            VehicleDynamics,
        )
        from gym_duckiematrix.episode import (  # noqa: PLC0415
            CameraEffectsSettings,
        )

        from ._domain_randomization import (  # noqa: PLC0415
            _EpisodeProfile,
            _frame_delivery_from_cli,
        )
    except ImportError as error:
        if error.name not in (
            "gym_duckiematrix", "gym_duckiematrix.episode",
            "duckietown_messages", "duckietown_messages.simulation",
        ):
            raise
        message = (
            "Install matching Gym Duckiematrix, SDK, and messages "
            "builds for domain randomization."
        )
        raise SystemExit(message) from error
    exposure = arguments.exposure_ev_range
    delay = arguments.observation_delay_range
    azimuth = arguments.sun_azimuth_deg_range
    elevation = arguments.sun_elevation_deg_range
    motor_profiles = arguments.vehicle_dynamics or ()
    return _EpisodeProfile(
        exposure_ev=(
            (exposure[0], exposure[1]) if exposure is not None else None
        ),
        observation_delay=(delay[0], delay[1]) if delay is not None else None,
        sun_azimuth_deg=(
            (azimuth[0], azimuth[1]) if azimuth is not None else None
        ),
        sun_elevation_deg=(
            (elevation[0], elevation[1]) if elevation is not None else None
        ),
        frame_delivery=_frame_delivery_from_cli(arguments.frame_delivery),
        camera_effects=tuple(
            CameraEffectsSettings.model_validate_json(path.read_bytes())
            for path in arguments.camera_effects or ()
        ),
        vehicle_dynamics=tuple(
            VehicleDynamics(
                motor_constant_left=left,
                motor_constant_right=right,
                trim=trim,
                command_delay_s=delay_s,
            )
            for left, right, trim, delay_s in motor_profiles
        )
        + tuple(
            VehicleDynamics.model_validate_json(path.read_bytes())
            for path in arguments.vehicle_dynamics_profile or ()
        ),
    )


def _simulate_learner(  # noqa: C901, PLR0912
    arguments: argparse.Namespace,
) -> None:
    from duckietown_machine_learning.lane_following import (  # noqa: PLC0415
        ForwardOnlyDrive,
        ForwardOnlyLimits,
        MotionSafetyError,
        WheelCalibration,
    )

    from ._matrix_learning import (  # noqa: PLC0415
        _FORWARD_ACTIONS,
        _action_table,
        _ActionTable,
        _SimulationRun,
        execute,
        train,
    )

    try:
        profile = _episode_profile(arguments)
        run = _SimulationRun(
            arguments.algorithm,
            arguments.device,
            arguments.run,
            arguments.port,
            arguments.steps,
            arguments.seed,
            arguments.poses,
            observation_delay_steps=arguments.observation_delay_steps,
            episode_profile=profile,
            episode_record=arguments.domain_randomization_record,
            lane_starts=arguments.lane_starts,
        )
        calibration = (
            WheelCalibration(*arguments.wheel_calibration)
            if arguments.wheel_calibration is not None
            else None
        )
        drive = None
        action_table: _ActionTable = ()
        if arguments.job == "train":
            if arguments.forward_only is not None and calibration is not None:
                limits = ForwardOnlyLimits(*arguments.forward_only)
                drive = ForwardOnlyDrive(limits, calibration)
            if _ALGORITHMS[run.algorithm].discrete_only:
                action_table = (
                    _FORWARD_ACTIONS
                    if drive is not None
                    else _action_table(arguments.wheel_action)
                )
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    inspector = None
    if arguments.inspector_dir is not None:
        from ._inspector import _Inspector  # noqa: PLC0415

        inspector = _Inspector(
            arguments.inspector_dir, run.run, run.algorithm,
            rate=arguments.inspector_rate,
            history_mib=arguments.inspector_history_mib,
            detail=arguments.inspector_detail,
        )
    try:
        if arguments.job == "execute":
            if arguments.realtime is None:
                execute(run, calibration=calibration, inspector=inspector)
            else:
                from ._realtime import _execute  # noqa: PLC0415

                if calibration is None:
                    message = (
                        "Realtime execution requires --wheel-calibration."
                    )
                    raise SystemExit(message)
                recording = (
                    Path(arguments.record) if arguments.record else None
                )
                _execute(
                    run,
                    arguments.realtime,
                    calibration=calibration,
                    record=recording,
                )
        else:
            train(
                run, action_table, drive=drive, realtime=arguments.realtime,
                inspector=inspector,
            )
    except MotionSafetyError as error:
        message = f"Forward-only run stopped: {error}"
        raise SystemExit(message) from error
    finally:
        if inspector is not None:
            inspector.close()


type _Workload = Callable[[argparse.Namespace], None]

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
_DEFAULT_PORT = 7501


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
            nargs="?" if job in {"test", "benchmark"} else None,
        )
        command.add_argument(
            "--device",
            choices=("cpu", *_ACCELERATOR_DEVICES),
            default="cpu",
            help="PyTorch device (default: cpu).",
        )
        command.add_argument(
            "--execution",
            choices=("local", "host-runner"),
            default="local",
            help="Execution location for benchmark reports.",
        )
        if job == "benchmark":
            mode = command.add_mutually_exclusive_group()
            mode.add_argument(
                "--compare",
                action="store_true",
                help="Compare CPU with the selected accelerator on one host.",
            )
            mode.add_argument(
                "--multi-seed",
                action="store_true",
                help="Repeat all Gymnasium recipes on CPU.",
            )
            mode.add_argument(
                "--duckiematrix",
                action="store_true",
                help="Benchmark the loop map with four environments.",
            )
            command.add_argument(
                "--port",
                type=int,
                help="Local Engine port for --duckiematrix (Gym mode).",
            )
            command.add_argument(
                "--output",
                metavar="FILE",
                help="Write the benchmark JSON to FILE, or '-' for stdout.",
            )
        if job in _SIMULATION_STEPS:
            command.add_argument("--run", type=_run_name, required=True)
            command.add_argument(
                "--port",
                type=int,
                action="append",
                help="Local Engine port (repeatable in Gym; default 7501).",
            )
            command.add_argument(
                "--seed",
                type=int,
                help="Seed exploration, sampled starts, and Gym settings.",
            )
            start = command.add_mutually_exclusive_group()
            start.add_argument(
                "--reset-pose",
                type=float,
                nargs=3,
                action="append",
                metavar=("X", "Y", "YAW"),
                help="Start in the Engine's frame (repeat to sample).",
            )
            start.add_argument(
                "--lane-starts", action="store_true",
                help="Sample authored lane starts on each Engine in Gym mode.",
            )
            command.add_argument(
                "--observation-delay-steps",
                type=int,
                metavar="N",
                help="Delay policy images by N Gym steps (default: 0).",
            )
            command.add_argument(
                "--exposure-ev-range", nargs=2, type=float,
                metavar=("MIN", "MAX"),
                help="Sample an RGB exposure offset in stops per Gym episode.",
            )
            command.add_argument(
                "--observation-delay-range", nargs=2, type=int,
                metavar=("MIN", "MAX"),
                help="Sample an inclusive delay in steps per Gym episode.",
            )
            for axis in ("azimuth", "elevation"):
                command.add_argument(
                    f"--sun-{axis}-deg-range", nargs=2, type=float,
                    metavar=("MIN", "MAX"),
                    help=f"Sample sun {axis} in degrees per Gym episode.",
                )
            command.add_argument(
                "--frame-delivery", nargs=4,
                metavar=("PERIOD", "JITTER", "DROP_PROBABILITY", "MAX_DROPS"),
                help="Thin and delay policy images in Gym steps.",
            )
            command.add_argument(
                "--camera-effects", action="append", type=Path, metavar="JSON",
                help="Sample a policy-image effects profile (repeatable).",
            )
            command.add_argument(
                "--vehicle-dynamics",
                action="append",
                nargs=4,
                type=float,
                metavar=("LEFT", "RIGHT", "TRIM", "DELAY_S"),
                help=(
                    "Sample a measured motor profile per Gym episode "
                    "(repeatable)."
                ),
            )
            command.add_argument(
                "--vehicle-dynamics-profile", action="append", type=Path,
                metavar="JSON", help="Sample a measured motor profile file.",
            )
            command.add_argument(
                "--domain-randomization-record", type=Path, metavar="NEW_FILE",
                help="Write Gym episode settings and poses as JSON Lines.",
            )
            command.add_argument(
                "--steps",
                type=int,
                default=_SIMULATION_STEPS[job][1],
                help=(
                    "Minimum collected action transitions across "
                    "all environments."
                    if job == "train"
                    else "Maximum Gym transitions per environment or "
                    "Realtime decisions."
                ),
            )
            command.add_argument(
                "--wheel-calibration",
                type=float,
                nargs=3,
                metavar=("TRACK_M", "LEFT_MPS", "RIGHT_MPS"),
                help="Track width and wheel speeds at unit command.",
            )
        if job in _SIMULATION_STEPS:
            command.add_argument(
                "--inspector-dir", type=Path, help=argparse.SUPPRESS,
            )
            command.add_argument(
                "--inspector-rate", type=int, choices=range(1, 17),
                help=argparse.SUPPRESS,
            )
            command.add_argument(
                "--inspector-history-mib", type=int,
                choices=(0, 32, 128, 256, 512, 1024), help=argparse.SUPPRESS,
            )
            command.add_argument(
                "--inspector-detail", action="store_true",
                help=argparse.SUPPRESS,
            )
            command.add_argument(
                "--realtime",
                metavar="ENTITY",
                help="Select a Duckiebot on one local Realtime Engine.",
            )
        if job == "execute":
            command.add_argument(
                "--record",
                metavar="FILE",
                help="Save a Realtime camera and policy request archive.",
            )
        if job == "train":
            actions = command.add_mutually_exclusive_group()
            actions.add_argument(
                "--wheel-action",
                type=float,
                nargs=2,
                action="append",
                metavar=("LEFT", "RIGHT"),
                help="Wheel pair for discrete-only learners (repeatable).",
            )
            actions.add_argument(
                "--forward-only",
                type=float,
                nargs=2,
                metavar=("MAX_MPS", "MAX_RADPS"),
                help="Forward/yaw limits; requires --wheel-calibration.",
            )
            command.add_argument(
                "--expert",
                choices=("lane",),
                help="Opt in to the simulator demonstrations for imitation.",
            )
    return parser


def _validate_realtime(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
) -> None:
    entity = arguments.realtime
    record = getattr(arguments, "record", None)
    if record == "":
        parser.error("--record needs a file path.")
    if entity is None:
        if record is not None:
            parser.error("--record requires --realtime ENTITY.")
        return
    if arguments.observation_delay_steps is not None:
        parser.error("--observation-delay-steps requires Gym mode.")
    if re.fullmatch(r"[\w-]+(?:/[\w-]+)*", entity, flags=re.ASCII) is None:
        parser.error(
            "--realtime requires an Engine entity key "
            "such as map_0/vehicle_0.",
        )
    if len(arguments.port) != 1:
        parser.error("Realtime mode takes one Engine port.")
    if arguments.job == "execute":
        if arguments.reset_pose or arguments.seed is not None:
            parser.error("Realtime execution does not reset or seed.")
        if arguments.wheel_calibration is None:
            parser.error("--realtime execution requires --wheel-calibration.")


def _validate_recipe_options(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
) -> None:
    algorithm = _ALGORITHMS[arguments.algorithm]
    display_name = arguments.algorithm.upper()
    if (arguments.forward_only is None) != (
        arguments.wheel_calibration is None
    ):
        parser.error(
            "--forward-only and --wheel-calibration must be used together.",
        )
    if algorithm.discrete_only:
        if (
            arguments.forward_only is None
            and len(arguments.wheel_action or ()) < _MIN_WHEEL_ACTIONS
        ):
            message = (
                f"{display_name} requires at least two explicit "
                "--wheel-action pairs."
            )
            parser.error(message)
    elif arguments.wheel_action:
        parser.error("--wheel-action requires a discrete-only learner.")
    if algorithm.needs_expert:
        if arguments.expert != "lane":
            parser.error(f"{display_name} training requires --expert lane.")
    elif arguments.expert is not None:
        parser.error("--expert is only supported by imitation learners.")


def _validate_randomization(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
) -> None:
    sample_exposure = arguments.exposure_ev_range is not None
    sample_delay = arguments.observation_delay_range is not None
    sample_sun = arguments.sun_azimuth_deg_range is not None
    if sample_sun != (arguments.sun_elevation_deg_range is not None):
        parser.error("Specify both sun angle ranges together.")
    profile = (
        sample_exposure or sample_delay or sample_sun or arguments.lane_starts
        or arguments.frame_delivery is not None
        or arguments.camera_effects is not None
        or arguments.vehicle_dynamics is not None
        or arguments.vehicle_dynamics_profile is not None
    )
    if profile and arguments.realtime is not None:
        parser.error("Domain randomization requires Gym mode.")
    if sample_delay and arguments.observation_delay_steps is not None:
        parser.error(
            "--observation-delay-range conflicts with "
            "--observation-delay-steps.",
        )
    if profile != (arguments.domain_randomization_record is not None):
        parser.error(
            "Specify --domain-randomization-record with a "
            "randomization option.",
        )


def _validate_simulation(  # noqa: C901
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
) -> None:
    minimum_steps, _ = _SIMULATION_STEPS[arguments.job]
    if arguments.steps < minimum_steps:
        parser.error(
            f"--steps must be at least {minimum_steps} "
            f"for {arguments.job}.",
        )
    arguments.port = arguments.port or [_DEFAULT_PORT]
    if any(not 1 <= port <= _MAX_PORT for port in arguments.port):
        parser.error(f"--port must be between 1 and {_MAX_PORT}.")
    if len(set(arguments.port)) != len(arguments.port):
        parser.error("Select each Engine port only once.")
    if (
        arguments.observation_delay_steps is not None
        and arguments.observation_delay_steps < 0
    ):
        parser.error("--observation-delay-steps must be nonnegative.")
    if arguments.realtime is not None and arguments.inspector_dir is not None:
        parser.error("Live inspection requires Gym mode.")
    if arguments.inspector_dir is None and (
        arguments.inspector_rate is not None
        or arguments.inspector_history_mib is not None
        or arguments.inspector_detail
    ):
        parser.error("Gym capture options require --inspector-dir.")
    _validate_randomization(parser, arguments)
    _validate_realtime(parser, arguments)
    if arguments.seed is None:
        arguments.seed = 7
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


def _validate_benchmark(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
) -> None:
    if (
        arguments.compare or arguments.multi_seed or arguments.duckiematrix
    ) and arguments.algorithm is not None:
        parser.error(
            "--compare, --multi-seed and --duckiematrix run all learners.",
        )
    if arguments.compare and arguments.device not in _ACCELERATOR_DEVICES:
        parser.error("--compare requires --device cuda, mps, or xpu.")
    if (
        arguments.multi_seed or arguments.duckiematrix
    ) and arguments.device != "cpu":
        parser.error("--multi-seed and --duckiematrix run on CPU.")
    if arguments.port is not None:
        if not arguments.duckiematrix:
            parser.error("Benchmark --port requires --duckiematrix.")
        if not 1 <= arguments.port <= _MAX_PORT:
            parser.error(f"--port must be between 1 and {_MAX_PORT}.")
    elif arguments.duckiematrix:
        arguments.port = _DEFAULT_PORT
    if arguments.output == "":
        parser.error("--output needs a path or '-'.")


def main() -> None:
    """Resolve workloads before importing their dependencies."""
    parser = _parser()
    arguments = parser.parse_args()
    if arguments.job == "benchmark":
        _validate_benchmark(parser, arguments)
    if (
        arguments.algorithm is not None
        and arguments.algorithm not in _ALGORITHMS
    ):
        algorithm_names = ", ".join(_ALGORITHMS)
        parser.error(
            f"Unsupported algorithm {arguments.algorithm!r} "
            f"for {arguments.job}. "
            f"Available algorithms: {algorithm_names}.",
        )
    if arguments.job in _SIMULATION_STEPS:
        _validate_simulation(parser, arguments)
    if arguments.job != "benchmark":
        _configure_device(arguments.device)
    _WORKLOADS[arguments.job](arguments)


if __name__ == "__main__":
    main()
