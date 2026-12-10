# Copyright (c) 2026 Duckietown contributors

"""Evaluate a lane policy on verified generated circuits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from functools import partial
from math import atan2, floor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from gym_duckiematrix.episode import EpisodeSettings

from ._duckiematrix import _connect_engines
from ._matrix_benchmark import _camera_policy, _expert, _lateral_error
from ._matrix_learning import _load_learner

if TYPE_CHECKING:
    from collections.abc import Sequence

    from duckietown.sdk.utils.lane_position import LanePositionCalculator
    from gym_duckiematrix.db21j_vector_env import DuckiematrixDB21JVectorEnv
    from numpy.typing import NDArray

    from ._matrix_benchmark import _WheelPolicy

_DEPARTURE_M = 0.10
_MAX_PORT = 65535
_TURN_TYPES = ("straight", "left", "right")
_TURN_SIGN = {0: "straight", 1: "left", -1: "right"}
type _Cell = tuple[int, int]
type _Pose = dict[str, float]


@dataclass(frozen=True, slots=True)
class _Route:
    identity: dict[str, str]
    cells: tuple[_Cell, ...]
    starts: tuple[tuple[str, _Pose], ...]

    @classmethod
    def load(cls, directory: Path) -> _Route:
        path = directory / "scenario_manifest.json"
        data = path.read_bytes()
        manifest = json.loads(data)
        try:
            if (
                manifest["format_version"] != 1
                or manifest["generator"] != "straight-curve-v1"
            ):
                message = f"Unsupported route manifest: {path}"
                raise ValueError(message)
            cells = tuple((x, y) for x, y in manifest["route"])
            starts = tuple(
                (name, {axis: pose[axis] for axis in ("x", "y", "yaw")})
                for name, pose in sorted(manifest["starts"].items())
            )
            shape = manifest["route_shape_sha256"]
        except (KeyError, TypeError, AttributeError) as error:
            message = f"Invalid route manifest: {path}"
            raise ValueError(message) from error
        if not cells or len(set(cells)) != len(cells) or not starts:
            message = f"Missing a simple circuit or lane starts in {path}"
            raise ValueError(message)
        return cls(
            {
                "manifest_sha256": hashlib.sha256(data).hexdigest(),
                "route_shape_sha256": shape,
            },
            cells,
            starts,
        )

    def laps(
        self, tile_size: float,
    ) -> tuple[tuple[str, _Pose, tuple[_Cell, ...]], ...]:
        """Select both lane starts at the first authored straight."""
        name, first = self.starts[0]
        cell = floor(first["x"] / tile_size), floor(first["y"] / tile_size)
        index = self.cells.index(cell)
        opposite = next(
            (
                (other_name, pose)
                for other_name, pose in self.starts[1:]
                if (floor(pose["x"] / tile_size), floor(pose["y"] / tile_size))
                == cell
            ),
            None,
        )
        if opposite is None:
            message = f"No opposing lane start for {name!r}."
            raise ValueError(message)
        forward = self.cells[index:] + self.cells[:index]
        reverse = (cell, *reversed(forward[1:]))
        return (
            (name, first, forward),
            (*opposite, reverse),
        )


@dataclass(slots=True)
class _Segment:
    steps: int = 0
    progress_m: float = 0.0
    error_total_m: float = 0.0
    error_samples: int = 0
    peak_error_m: float = 0.0
    departures: int = 0

    def report(self) -> dict[str, int | float | None]:
        return {
            "steps": self.steps,
            "signed_progress_m": self.progress_m,
            "mean_lateral_error_m": (
                self.error_total_m / self.error_samples
                if self.error_samples
                else None
            ),
            "max_lateral_error_m": self.peak_error_m
            if self.error_samples
            else None,
            "departures": self.departures,
        }


@dataclass(slots=True)
class _Lap:
    name: str
    cells: tuple[_Cell, ...]
    lane: LanePositionCalculator
    start: NDArray[np.float64]
    position: NDArray[np.float64]
    tangent: NDArray[np.float64]
    start_tangent: NDArray[np.float64]
    segment: dict[str, _Segment] = field(
        default_factory=lambda: {name: _Segment() for name in _TURN_TYPES},
    )
    crossings: int = 0
    outcome: str | None = None

    @classmethod
    def begin(
        cls,
        name: str,
        cells: tuple[_Cell, ...],
        pose: _Pose,
        lane: LanePositionCalculator,
        position: NDArray[np.float64],
    ) -> _Lap:
        point, tangent = lane.closest_curve_point(position, -pose["yaw"])
        if (
            lane.get_grid_coords(position) != cells[0]
            or point is None
            or tangent is None
            or _lateral_error(position, point, tangent) > _DEPARTURE_M
        ):
            message = f"Reset {name!r} did not put the vehicle on its route."
            raise ValueError(message)
        return cls(name, cells, lane, position, position, tangent, tangent)

    def _segment(self) -> _Segment:
        index = self.crossings % len(self.cells)
        prev_x, prev_y = self.cells[index - 1]
        x, y = self.cells[index]
        next_x, next_y = self.cells[(index + 1) % len(self.cells)]
        turn = (x - prev_x) * (next_y - y) - (y - prev_y) * (next_x - x)
        return self.segment[_TURN_SIGN[turn]]

    def observe(
        self,
        position: NDArray[np.float64],
        *,
        off_road: bool,
        timed_out: bool,
    ) -> None:
        """Count a lap only after crossing its tiles in order."""
        current = self.lane.get_grid_coords(position)
        index = self.crossings % len(self.cells)
        if current == self.cells[(index + 1) % len(self.cells)]:
            self.crossings += 1
        elif current != self.cells[index] and not off_road:
            self.outcome = "left_route"
        segment = self._segment()
        segment.steps += 1
        if off_road or self.outcome is not None:
            self.outcome = self.outcome or "off_road"
            segment.departures += 1
            return
        previous = self.tangent
        point, tangent = self.lane.closest_curve_point(
            position,
            atan2(-previous[2], previous[0]),
        )
        if point is None or tangent is None:
            message = f"No route lane for active lap {self.name!r}."
            raise RuntimeError(message)
        error = _lateral_error(position, point, tangent)
        segment.error_samples += 1
        segment.error_total_m += error
        segment.peak_error_m = max(segment.peak_error_m, error)
        if error > _DEPARTURE_M:
            self.outcome = "lane_departure"
            segment.departures += 1
            return
        segment.progress_m += float(np.dot(position - self.position, previous))
        self.position, self.tangent = position, tangent
        if (
            self.crossings >= len(self.cells)
            and np.dot(
                position - self.start,
                self.start_tangent,
            )
            >= 0
        ):
            self.outcome = "completed"
        elif timed_out:
            self.outcome = "timeout"

    def report(self) -> dict[str, object]:
        progress = sum(segment.progress_m for segment in self.segment.values())
        departures = sum(
            segment.departures for segment in self.segment.values()
        )
        return {
            "start": self.name,
            "outcome": self.outcome,
            "signed_progress_m": progress,
            "departures_per_meter": departures / progress
            if progress > 0
            else None,
            "turns": {
                name: segment.report()
                for name, segment in self.segment.items()
            },
        }


def _run_laps(
    engine: DuckiematrixDB21JVectorEnv,
    laps: Sequence[_Lap],
    frames: NDArray[np.uint8],
    policy: _WheelPolicy,
    budget: int,
) -> None:
    for _ in range(budget):
        commands = policy(frames)
        commands[len(laps) :] = 0
        for slot, lap in enumerate(laps):
            if lap.outcome is not None:
                commands[slot] = 0
        frames, _, terminated, truncated, info = engine.step(commands)
        for slot, lap in enumerate(laps):
            if lap.outcome is not None:
                continue
            if info["reset_mask"][slot]:
                message = f"Gym reset active evaluation lap {lap.name!r}."
                raise RuntimeError(message)
            lap.observe(
                info["pose"][slot, [0, 2, 1]],
                off_road=bool(terminated[slot]),
                timed_out=bool(truncated[slot]),
            )
        if all(lap.outcome is not None for lap in laps):
            return


def _evaluate(  # noqa: PLR0913
    engine: DuckiematrixDB21JVectorEnv,
    route: _Route,
    policy: _WheelPolicy,
    seed: int,
    budget: int,
    *,
    settings: EpisodeSettings | None = None,
) -> list[dict[str, object]]:
    lanes = engine._lanes  # noqa: SLF001
    plans = route.laps(lanes[0].road_tile_size)
    results = []
    for start in range(0, len(plans), engine.num_envs):
        batch = plans[start : start + engine.num_envs]
        poses = [plan[1] for plan in batch]
        poses.extend([poses[0]] * (engine.num_envs - len(poses)))
        options: dict[str, object] = {
            "poses": poses,
            "scenario_manifest_sha256": route.identity["manifest_sha256"],
        }
        if settings is not None:
            options["episode_settings"] = [settings] * engine.num_envs
        frames, info = engine.reset(seed=seed, options=options)
        laps = [
            _Lap.begin(name, cells, pose, lane, position)
            for (name, pose, cells), lane, position in zip(
                batch,
                lanes[: len(batch)],
                info["pose"][: len(batch), [0, 2, 1]],
                strict=True,
            )
        ]
        _run_laps(engine, laps, frames, policy, budget)
        for lap in laps:
            if lap.outcome is None:
                lap.outcome = "timeout"
            results.append(lap.report())
    return results


def _load_routes(
    pairs: Sequence[Sequence[str]], training_maps: Sequence[Path],
) -> tuple[tuple[int, ...], tuple[_Route, ...]]:
    ports = tuple(int(port) for port, _ in pairs)
    if any(not 1 <= port <= _MAX_PORT for port in ports):
        message = f"Engine ports must be in [1, {_MAX_PORT}]."
        raise ValueError(message)
    if len(set(ports)) != len(ports):
        message = "Select each evaluation Engine port only once."
        raise ValueError(message)
    routes = tuple(_Route.load(Path(path)) for _, path in pairs)
    training = {
        _Route.load(path).identity["route_shape_sha256"]
        for path in training_maps
    }
    if any(
        route.identity["route_shape_sha256"] in training for route in routes
    ):
        message = "An evaluation route has the same shape as a training route."
        raise ValueError(message)
    return ports, routes


def _checkpoint_policy(checkpoint: Path | None) -> _WheelPolicy | None:
    if checkpoint is None:
        return None
    loaded = _load_learner(checkpoint, "cpu")
    if loaded.limits is not None:
        message = "Route evaluation expects a wheel-action checkpoint."
        raise ValueError(message)
    table = torch.tensor(loaded.actions, dtype=torch.float32)
    return partial(_camera_policy, loaded.learner, table)


def main(argv: Sequence[str] | None = None) -> None:
    """Run same-budget laps on listed held-out Gym Engines."""
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--expert", action="store_true")
    policy.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--route",
        nargs=2,
        action="append",
        required=True,
        metavar=("PORT", "MAP_DIRECTORY"),
    )
    parser.add_argument(
        "--training-map", type=Path, action="append", default=[],
    )
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--observation-delay-steps", type=int)
    parser.add_argument(
        "--episode-settings", type=Path, metavar="JSON",
        help="Apply the same concrete Gym settings to every evaluated lap.",
    )
    args = parser.parse_args(argv)
    if args.checkpoint is not None and not args.training_map:
        parser.error(
            "Provide the checkpoint's training maps with --training-map.",
        )
    if args.steps <= 0 or args.seed < 0:
        parser.error("--steps must be positive and --seed nonnegative.")
    try:
        ports, routes = _load_routes(args.route, args.training_map)
        settings = (
            EpisodeSettings.model_validate_json(args.episode_settings.read_bytes())
            if args.episode_settings is not None else None
        )
        if (
            settings is not None
            and settings.observation_delay_steps is not None
            and args.observation_delay_steps is not None
        ):
            parser.error(
                "Specify observation delay in the settings or on the CLI, "
                "not both.",
            )
        camera_policy = _checkpoint_policy(args.checkpoint)
        reports = []
        with _connect_engines(
            ports,
            args.steps,
            observation_delay_steps=args.observation_delay_steps,
        ) as engines:
            for engine, route in zip(engines, routes, strict=True):
                if engine.scenario_identity != route.identity:
                    parser.exit(
                        1,
                        f"{parser.prog}: A Gym Engine does not "
                        "match its evaluation manifest.\n",
                    )
            for port, engine, route in zip(
                ports, engines, routes, strict=True,
            ):
                laps = _evaluate(
                    engine,
                    route,
                    camera_policy or partial(_expert, engine),
                    args.seed,
                    args.steps,
                    settings=settings,
                )
                reports.append(
                    {
                        "port": port,
                        **route.identity,
                        "completion_rate": sum(
                            lap["outcome"] == "completed" for lap in laps
                        )
                        / len(laps),
                        "laps": laps,
                    },
                )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    delay = args.observation_delay_steps or 0
    if settings is not None and settings.observation_delay_steps is not None:
        delay = settings.observation_delay_steps
    payload = json.dumps(
        {
            "format_version": 1,
            "policy": str(args.checkpoint or "expert"),
            "steps": args.steps,
            "seed": args.seed,
            "observation_delay_steps": delay,
            "episode_settings": settings.model_dump()
            if settings is not None else None,
            "routes": reports,
        },
        indent=2,
        allow_nan=False,
    )
    sys.stdout.write(payload + "\n")


if __name__ == "__main__":
    main()
