"""Measure all learners on the native Duckiematrix loop."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from itertools import product
from math import atan2, cos, isclose, isfinite, pi, sin
from pathlib import Path
from platform import machine, system
from shutil import which
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch

from . import _ALGORITHMS, _configure_device, _counted
from ._benchmark_suite import benchmark_versions
from ._duckiematrix import _connect_engines
from ._matrix_learning import (
    _EPISODE_STEPS,
    _features,
    _lane_expert,
    _load_learner,
    _SimulationRun,
    _train_checkpoint,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from duckietown.sdk.utils.lane_position import LanePositionCalculator
    from gym_duckiematrix.db21j_vector_env import DuckiematrixDB21JVectorEnv
    from numpy.typing import NDArray
    from torch import Tensor

    from ._learning import _Learner

__all__ = ["LaneBenchmark", "measure_lane_benchmark", "render_lane_benchmark"]

_SCHEMA_VERSION = 2
_TILE_SIZE = 0.585
_STEP_SECONDS = 0.025
_TRAINING_SEED = 7
_EVALUATION_SEED = 17
_BUDGET = 2048
_HORIZON = 240
_DEPARTURE_LIMIT = 0.10
_MIN_TURN = pi / 4
_STRAIGHT_PWM = 0.55
_WHEEL_LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)
_WHEEL_ACTIONS = tuple(
    (left, right) for left in _WHEEL_LEVELS for right in _WHEEL_LEVELS
)

type _Pose = tuple[float, float, float]
type _WheelPolicy = Callable[[NDArray[np.uint8]], NDArray[np.float32]]


@dataclass(frozen=True, slots=True)
class _Start:
    name: str
    pose: _Pose
    exit_tile: tuple[int, int]


_STARTS = (
    _Start("east-to-north", (1.208, 0.186, 0.10), (2, 1)),
    _Start("north-to-west", (1.588, 1.218, 1.62), (1, 2)),
    _Start("west-to-south", (0.543, 1.589, -3.0166), (0, 1)),
    _Start("south-to-east", (0.169, 0.552, -1.50), (1, 0)),
)


def _training_poses() -> list[_Pose]:
    # Cover the approach and early, middle, and late corner phases.
    approach_and_turn: tuple[_Pose, ...] = (
        (0.770, 0.197, -0.12),
        (1.090, 0.158, 0.16),
        (1.245, 0.173, 0.23),
        (1.386, 0.247, 0.48),
        (1.527, 0.391, 1.10),
    )
    poses: list[_Pose] = []
    for _ in _STARTS:
        poses.extend(approach_and_turn)
        approach_and_turn = tuple(
            (
                round(3 * _TILE_SIZE - y, 3),
                x,
                round(atan2(sin(yaw + pi / 2), cos(yaw + pi / 2)), 6),
            )
            for x, y, yaw in approach_and_turn
        )
    return poses


def _pose_option(pose: _Pose) -> dict[str, float]:
    x, y, yaw = pose
    return {"x": x, "y": y, "yaw": yaw}


def _protocol() -> dict[str, object]:
    return {
        "map": "loop",
        "device": "cpu",
        "environment_count": len(_STARTS),
        "tile_size_m": _TILE_SIZE,
        "step_seconds": _STEP_SECONDS,
        "training_seed": _TRAINING_SEED,
        "training_budget": _BUDGET,
        "training_horizon_ticks": _EPISODE_STEPS,
        "training_pose_choices": [
            _pose_option(pose) for pose in _training_poses()
        ],
        "evaluation_seed": _EVALUATION_SEED,
        "evaluation_horizon_ticks": _HORIZON,
        "evaluation_starts": [
            {
                "name": start.name,
                "pose": _pose_option(start.pose),
                "exit_tile": list(start.exit_tile),
            }
            for start in _STARTS
        ],
        "departure_limit_m": _DEPARTURE_LIMIT,
        "minimum_turn_rad": _MIN_TURN,
        "straight_wheel_action": [_STRAIGHT_PWM, _STRAIGHT_PWM],
        "discrete_wheel_actions": [list(action) for action in _WHEEL_ACTIONS],
    }


class _Episode(TypedDict):
    start: str
    steps: int
    signed_progress_m: float
    mean_lateral_error_m: float
    max_lateral_error_m: float
    corner_exit_tick: int | None
    departure_tick: int | None
    off_road: bool


class _TrainingResult(TypedDict):
    transitions: int
    updates: int
    expert_labels: int
    expert_driven_transitions: int
    training_wall_seconds: float
    episodes: list[_Episode]


class LaneBenchmark(TypedDict):
    """Per-start results and protocol for the lane benchmark."""

    schema_version: int
    engine_port: int
    engine_image: str | None
    renderer_build: str | None
    training_host: str
    versions: dict[str, str]
    protocol: dict[str, object]
    controls: dict[str, list[_Episode]]
    learners: dict[str, _TrainingResult]


def _lateral_error(
    position: NDArray[np.float64],
    point: NDArray[np.float64],
    tangent: NDArray[np.float64],
) -> float:
    return abs(float(np.dot(position - point, np.cross((0, 1, 0), tangent))))


@dataclass(slots=True)
class _LaneEpisode:
    start: _Start
    lane: LanePositionCalculator
    position: NDArray[np.float64]
    tangent: NDArray[np.float64]
    initial_tangent: NDArray[np.float64]
    lateral_errors: list[float]
    steps: int = 0
    progress: float = 0.0
    corner_exit: int | None = None
    departure: int | None = None
    off_road: bool = False

    @classmethod
    def begin(
        cls,
        start: _Start,
        lane: LanePositionCalculator,
        position: NDArray[np.float64],
    ) -> _LaneEpisode:
        point, tangent = lane.closest_curve_point(position, -start.pose[2])
        if point is None or tangent is None:
            message = f"Start {start.name} is not on the loop."
            raise ValueError(message)
        error = _lateral_error(position, point, tangent)
        if error > _DEPARTURE_LIMIT:
            message = f"Start {start.name} is outside the reference lane."
            raise ValueError(message)
        return cls(start, lane, position, tangent, tangent, [error])

    def _exited(self, position: NDArray[np.float64]) -> bool:
        if self.lane.get_grid_coords(position) != self.start.exit_tile:
            return False
        first, current = self.initial_tangent, self.tangent
        cross = first[0] * current[2] - first[2] * current[0]
        turn = atan2(cross, np.dot(first, current))
        return turn >= _MIN_TURN

    def observe(
        self,
        position: NDArray[np.float64],
        *,
        off_road: bool,
    ) -> None:
        self.steps += 1
        if off_road:
            self.off_road = True
            if self.departure is None:
                self.departure = self.steps
            return
        previous = self.tangent
        # Robot yaw cannot switch the reference to the opposing lane.
        direction = atan2(-previous[2], previous[0])
        point, tangent = self.lane.closest_curve_point(position, direction)
        if point is None or tangent is None:
            message = "No lane geometry for a nonterminal road position."
            raise ValueError(message)
        self.tangent = tangent
        error = _lateral_error(position, point, tangent)
        self.lateral_errors.append(error)
        if self.departure is None:
            if error > _DEPARTURE_LIMIT:
                self.departure = self.steps
            else:
                self.progress += float(
                    np.dot(position - self.position, previous),
                )
                if self.corner_exit is None and self._exited(position):
                    self.corner_exit = self.steps
        self.position = position

    def metrics(self) -> _Episode:
        return {
            "start": self.start.name,
            "steps": self.steps,
            "signed_progress_m": self.progress,
            "mean_lateral_error_m": mean(self.lateral_errors),
            "max_lateral_error_m": max(self.lateral_errors),
            "corner_exit_tick": self.corner_exit,
            "departure_tick": self.departure,
            "off_road": self.off_road,
        }


def _check_engine(environment: DuckiematrixDB21JVectorEnv) -> None:
    replicas = len(_STARTS)
    if environment.num_envs != replicas:
        required = _counted(replicas, "environment")
        message = f"Start a dedicated loop Engine with {required}."
        raise ValueError(message)
    if not isclose(environment._step_seconds, _STEP_SECONDS):  # noqa: SLF001
        message = f"The loop benchmark needs a {_STEP_SECONDS:g} s Gym tick."
        raise ValueError(message)
    expected = {
        (x, y): "straight" if 1 in (x, y) else "curve"
        for x, y in product(range(3), repeat=2)
        if (x, y) != (1, 1)
    }
    for lane in environment._lanes:  # noqa: SLF001
        tiles = lane.map_interpreter.drivable_tiles
        layout = {tuple(tile["coords"]): tile["kind"] for tile in tiles}
        if layout != expected or not isclose(lane.road_tile_size, _TILE_SIZE):
            message = "Use Duckiematrix's embedded loop map."
            raise ValueError(message)


def _evaluate(
    environment: DuckiematrixDB21JVectorEnv,
    policy: _WheelPolicy,
) -> list[_Episode]:
    _check_engine(environment)
    poses = [_pose_option(start.pose) for start in _STARTS]
    frames, info = environment.reset(
        seed=_EVALUATION_SEED,
        options={"poses": poses},
    )
    # Gym pose uses (x, y, up); lane geometry expects (x, up, y).
    episodes = [
        _LaneEpisode.begin(start, lane, position)
        for start, lane, position in zip(
            _STARTS,
            environment._lanes,  # noqa: SLF001
            info["pose"][:, [0, 2, 1]],
            strict=True,
        )
    ]
    done = np.zeros(environment.num_envs, dtype=np.bool_)
    for _ in range(_HORIZON):
        actions = policy(frames)
        actions[done] = 0
        frames, _, terminated, truncated, info = environment.step(actions)
        reset = info["reset_mask"]
        if (reset & ~done).any():
            message = "Gym reset an environment still under evaluation."
            raise RuntimeError(message)
        for slot in np.flatnonzero(~(done | reset)):
            position = info["pose"][slot, [0, 2, 1]]
            episodes[slot].observe(position, off_road=bool(terminated[slot]))
        done |= terminated | truncated
        if done.all():
            break
    if not done.all():
        message = "Not all evaluation episodes reached a Gym boundary."
        raise RuntimeError(message)
    return [episode.metrics() for episode in episodes]


def _straight(frames: NDArray[np.uint8]) -> NDArray[np.float32]:
    return np.full((len(frames), 2), _STRAIGHT_PWM, dtype=np.float32)


def _expert(
    environment: DuckiematrixDB21JVectorEnv,
    _: NDArray[np.uint8],
    /,
) -> NDArray[np.float32]:
    errors, valid = environment.lane_errors()
    commands = _lane_expert(torch.from_numpy(errors), torch.from_numpy(valid))
    return commands.numpy()


def _camera_policy(
    learner: _Learner,
    wheel_table: Tensor,
    frames: NDArray[np.uint8],
) -> NDArray[np.float32]:
    features = _features(frames)
    actions = learner.act(features)
    actions = actions.cpu()
    commands = wheel_table[actions] if wheel_table.numel() else actions
    return commands.numpy()


def _versions() -> dict[str, str]:
    versions = benchmark_versions()
    for package, module_name in (
        ("duckietown-machine-learning", "duckietown_machine_learning"),
        ("gym-duckiematrix", "gym_duckiematrix"),
        ("duckietown-sdk", "duckietown.sdk"),
        ("duckietown-messages", "duckietown_messages"),
    ):
        module = import_module(module_name)
        versions[package] = module.__version__
        if module.__file__ is None:
            continue
        source = Path(module.__file__).resolve()
        for checkout in source.parents:
            if (checkout / ".git").exists() and source.is_relative_to(
                checkout / "src",
            ):
                git = which("git")
                if git is None:
                    message = "Git is required to record source revisions."
                    raise RuntimeError(message)
                revision = subprocess.check_output(  # noqa: S603
                    [git, "-C", str(checkout), "rev-parse", "HEAD"],
                    text=True,
                    timeout=5,
                )
                versions[f"{package}-git"] = revision.strip()
                break
    return versions


def measure_lane_benchmark(
    port: int,
    *,
    engine_image: str | None = None,
    renderer_build: str | None = None,
) -> LaneBenchmark:
    """Train and score learners on a dedicated Engine in Gym mode."""
    _configure_device("cpu")
    versions = _versions()
    with _connect_engines((port,), _HORIZON) as engines:
        environment = engines[0]
        controls = {
            "expert": _evaluate(environment, partial(_expert, environment)),
            "straight": _evaluate(environment, _straight),
        }
    _validate_controls(controls)
    sys.stdout.write("Expert and straight driving validated the course.\n")
    pose_choices = [_pose_option(pose) for pose in _training_poses()]
    learners: dict[str, _TrainingResult] = {}
    with TemporaryDirectory(prefix="duckiematrix-benchmark-") as directory:
        for name, capabilities in sorted(_ALGORITHMS.items()):
            run = _SimulationRun(
                name,
                "cpu",
                name,
                (port,),
                _BUDGET,
                _TRAINING_SEED,
                pose_choices,
            )
            checkpoint = Path(directory) / f"{name}.pt"
            wheel_actions = (
                _WHEEL_ACTIONS if capabilities.discrete_only else ()
            )
            started = perf_counter()
            counts = _train_checkpoint(run, wheel_actions, checkpoint)
            training_seconds = perf_counter() - started
            policy = _load_learner(checkpoint, run.device, algorithm=name)
            table = torch.tensor(policy.actions, dtype=torch.float32)
            with _connect_engines((port,), _HORIZON) as engines:
                episodes = _evaluate(
                    engines[0],
                    partial(_camera_policy, policy.learner, table),
                )
            learners[name] = {
                "transitions": counts.transitions,
                "updates": counts.updates,
                "expert_labels": counts.expert_steps + counts.learner_steps,
                "expert_driven_transitions": counts.expert_steps,
                "training_wall_seconds": training_seconds,
                "episodes": episodes,
            }
            scored = _counted(len(episodes), "held-out start")
            sys.stdout.write(f"{name}: scored {scored}.\n")
    snapshot: LaneBenchmark = {
        "schema_version": _SCHEMA_VERSION,
        "engine_port": port,
        "engine_image": engine_image,
        "renderer_build": renderer_build,
        "training_host": f"{system()} {machine()}",
        "versions": versions,
        "protocol": _protocol(),
        "controls": controls,
        "learners": learners,
    }
    _validate(snapshot)
    return snapshot


def _validate_episodes(episodes: list[_Episode], label: str) -> None:
    if [entry["start"] for entry in episodes] != [s.name for s in _STARTS]:
        message = f"{label}: expected exactly one episode per fixed start."
        raise ValueError(message)
    for entry in episodes:
        steps = entry["steps"]
        departed = entry["departure_tick"]
        corner = entry["corner_exit_tick"]
        off_road = entry["off_road"]
        average = entry["mean_lateral_error_m"]
        maximum = entry["max_lateral_error_m"]
        if (
            not 1 <= steps <= _HORIZON
            or (not off_road and steps != _HORIZON)
            or (off_road and departed is None)
            or (departed is not None and not 1 <= departed <= steps)
            or (corner is not None and not 1 <= corner <= steps)
            or (
                corner is not None
                and departed is not None
                and corner >= departed
            )
            or not isfinite(entry["signed_progress_m"])
            or not 0 <= average <= maximum
            or not isfinite(maximum)
        ):
            message = f"{label}: invalid scoring for {entry['start']}."
            raise ValueError(message)


def _validate_controls(controls: dict[str, list[_Episode]]) -> None:
    if controls.keys() != {"expert", "straight"}:
        message = "Both expert and straight controls are required."
        raise ValueError(message)
    for name, episodes in controls.items():
        _validate_episodes(episodes, name)
    if any(
        ep["corner_exit_tick"] is None or ep["departure_tick"] is not None
        for ep in controls["expert"]
    ) or any(
        ep["corner_exit_tick"] is not None or ep["departure_tick"] is None
        for ep in controls["straight"]
    ):
        message = (
            "The expert must exit every corner; straight driving must depart."
        )
        raise ValueError(message)


def _validate(snapshot: LaneBenchmark) -> None:
    protocol = _protocol()
    if snapshot["schema_version"] == 1:
        protocol["replicas"] = protocol.pop("environment_count")
    if (
        snapshot["schema_version"] not in (1, _SCHEMA_VERSION)
        or snapshot["protocol"] != protocol
    ):
        message = (
            "The recorded Duckiematrix protocol does not match the runner."
        )
        raise ValueError(message)
    _validate_controls(snapshot["controls"])
    learners = snapshot["learners"]
    if learners.keys() != _ALGORITHMS.keys():
        message = "The snapshot must contain every registered learner."
        raise ValueError(message)
    for name, result in learners.items():
        _validate_episodes(result["episodes"], name)
        transitions = result["transitions"]
        expected_labels = transitions if _ALGORITHMS[name].needs_expert else 0
        seconds = result["training_wall_seconds"]
        if (
            not _BUDGET <= transitions < _BUDGET + len(_STARTS)
            or result["expert_labels"] != expected_labels
            or not 0 <= result["expert_driven_transitions"] <= expected_labels
            or result["updates"] < 1
            or not isfinite(seconds)
            or seconds <= 0
        ):
            message = f"{name}: invalid training counts or timing."
            raise ValueError(message)


def _row(
    label: str,
    transitions: str,
    labels: str,
    episodes: list[_Episode],
) -> str:
    progress = 100 * mean(ep["signed_progress_m"] for ep in episodes)
    error = 100 * mean(ep["mean_lateral_error_m"] for ep in episodes)
    exits = sum(ep["corner_exit_tick"] is not None for ep in episodes)
    departures = sum(ep["departure_tick"] is not None for ep in episodes)
    off_road = sum(ep["off_road"] for ep in episodes)
    return (
        f"| `{label}` | {transitions} | {labels} | {exits}/{len(episodes)} | "
        f"{departures} | {off_road} | {progress:+.2f} | {error:.2f} |"
    )


def render_lane_benchmark(snapshot: LaneBenchmark) -> str:
    """Summarize a complete snapshot as a table and scoring notes."""
    _validate(snapshot)
    renderer = "Native Renderer"
    if snapshot["renderer_build"] is not None:
        renderer += f" `{snapshot['renderer_build']}`"
    duration = _HORIZON * _STEP_SECONDS
    lines = [
        "# Native Duckiematrix: camera lane following",
        "",
        f"{renderer}, embedded `loop` map, four environments.",
        (
            f"One CPU training seed ({_TRAINING_SEED}) and "
            f"{_BUDGET:,} requested transitions per learner."
        ),
        (
            "Each saved policy is reloaded and driven from RGB frames "
            f"alone for up to {_HORIZON} ticks ({duration:g} s) "
            "from each of four held-out corner starts."
        ),
        "",
        (
            "| Policy | Transitions | Expert labels | Corner exits | "
            "Departures | Off-road | Mean signed progress (cm) | "
            "Mean lateral error (cm) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, episodes in snapshot["controls"].items():
        lines.append(_row(name, "-", "-", episodes))
    for name, result in sorted(snapshot["learners"].items()):
        lines.append(
            _row(
                name,
                f"{result['transitions']:,}",
                f"{result['expert_labels']:,}",
                result["episodes"],
            ),
        )
    lines.extend(
        [
            "",
            (
                "- A corner exit requires reaching the intended outgoing "
                "straight with at least 45 degrees of forward lane turn and "
                "no prior departure. A policy can still depart after its exit."
            ),
            (
                "- Signed progress projects displacement onto the previous "
                "tracked lane tangent up to (but not including) the first "
                "departure. A departure is more than 10 cm of lateral error "
                "or a Gym off-road termination."
            ),
            (
                "- Lateral error is the mean of per-episode means. "
                "Those means include the start and all road frames, "
                "including after a lateral departure, but not off-road or "
                "reset-only frames."
            ),
            (
                "- The lane expert uses pose-derived errors; equal-wheel "
                "driving holds both wheels at 0.55. Imitation receives one "
                "label per transition; the discrete action space quantizes "
                "each wheel to five evenly spaced values in `[-1, 1]`."
            ),
            "",
            (
                "These are short-horizon results at one budget, not evidence "
                "of full-lap reliability, generalization to new maps, or "
                "learner correctness or superiority."
            ),
            "",
        ],
    )
    return "\n".join(lines)
