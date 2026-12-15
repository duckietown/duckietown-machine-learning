"""Train or execute a tabular lane follower in Duckiematrix Gym mode."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from duckietown_machine_learning.reinforcement_learning.q_learning import (
    TabularQLearning,
)

from . import _counted
from ._duckiematrix import _EngineGroup, _environments

if TYPE_CHECKING:
    from collections.abc import Generator

    from numpy.typing import NDArray

    from ._duckiematrix import _Step

_FORMAT = "duckiematrix-tabular-lane-v1"
_MAX_PORT = 65535
_EPISODE_STEPS = 128
_TRAINING_TRANSITIONS = 4096
_MIN_RECORD_STEPS = 2
_MAX_RECORD_STEPS = 1024
_MAX_SAMPLE_BYTES = 8 * 1024 * 1024
_MAX_MANIFEST_BYTES = 64 * 1024
_MODEL_REVISION = 0
_RGB_CHANNELS = 3
_FRAME_DIMENSIONS = 3
_LATERAL_EDGES_M = (-0.09, -0.06, -0.035, -0.012, 0.012, 0.035, 0.06, 0.09)
_HEADING_EDGES_RAD = (
    -0.55,
    -0.35,
    -0.20,
    -0.10,
    -0.04,
    0.04,
    0.10,
    0.20,
    0.35,
    0.55,
)
_HEADING_BINS = len(_HEADING_EDGES_RAD) + 1
_OFF_LANE = (len(_LATERAL_EDGES_M) + 1) * _HEADING_BINS
_WHEEL_ACTIONS = np.array(
    [(0.55, 0.55), (0.45, 0.65), (0.65, 0.45), (0.25, 0.75), (0.75, 0.25)],
    dtype=np.float32,
)
_ACTION_LABELS = (
    "Straight", "Mild left", "Mild right", "Strong left", "Strong right",
)


def _bins(edges: tuple[float, ...]) -> list[str]:
    return [
        f"< {edges[0]:g}",
        *(f"[{low:g}, {high:g})" for low, high in pairwise(edges)),
        f">= {edges[-1]:g}",
    ]


def _policy_table(learner: TabularQLearning) -> dict[str, object]:
    return {
        "label": "Q-table",
        "model_revision": _MODEL_REVISION,
        "action_labels": _ACTION_LABELS,
        "state_labels": [
            f"Offset {offset} m; heading {heading} rad"
            for offset in _bins(_LATERAL_EDGES_M)
            for heading in _bins(_HEADING_EDGES_RAD)
        ] + ["Lane not detected"],
        **learner.state_dict(),
    }


def _lane_states(
    errors: NDArray[np.float32], valid: NDArray[np.bool_],
) -> list[int]:
    if not np.isfinite(errors[valid]).all():
        message = "Duckiematrix returned non-finite lane errors."
        raise ValueError(message)
    return [
        (
            bisect_right(_LATERAL_EDGES_M, float(lateral)) * _HEADING_BINS
            + bisect_right(_HEADING_EDGES_RAD, float(heading))
            if in_lane
            else _OFF_LANE
        )
        for (lateral, heading), in_lane in zip(errors, valid, strict=True)
    ]


def _train(
    environments: _EngineGroup,
    learner: TabularQLearning,
    steps: int,
) -> int:
    states = _lane_states(*environments.lane_errors())
    transitions = 0
    while transitions < steps:
        epsilon = max(0.05, 1 - transitions / steps)
        actions = [learner.act(state, epsilon=epsilon) for state in states]
        result = environments.step(_WHEEL_ACTIONS[actions])
        following = _lane_states(*environments.lane_errors())
        # Completed environments reset on the next step.
        for slot in np.flatnonzero(~result.reset_mask):
            learner.update(
                states[slot],
                actions[slot],
                float(result.rewards[slot]),
                following[slot],
                terminated=bool(result.terminated[slot]),
            )
            transitions += 1
        states = following
    return transitions


@dataclass(frozen=True, slots=True)
class _Evaluation:
    transitions: int
    mean_return: float
    terminated: int


@dataclass(slots=True)
class _Recording:
    archive: ZipFile
    session_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=monotonic)
    steps: list[dict[str, object]] = field(default_factory=list)
    progress: float | None = None

    def observe(
        self,
        frame: NDArray[np.uint8],
        features: list[float | None],
        state: int,
        action: int,
        values: tuple[float, ...],
    ) -> dict[str, object]:
        if (
            frame.ndim != _FRAME_DIMENSIONS or frame.shape[2] != _RGB_CHANNELS
            or frame.dtype != np.uint8 or not frame.size
        ):
            message = "Expected an RGB camera frame for the recording."
            raise ValueError(message)
        return {
            "schema_version": 2,
            "session": self.session_id,
            "slot": 0,
            "step": len(self.steps) + 1,
            "time_s": monotonic() - self.started,
            "model_revision": _MODEL_REVISION,
            "features": features,
            "table_state": state,
            "source": "learner",
            "strategy": "greedy Q-table lookup",
            "action": action,
            "action_values": values,
            "wheel_requests": _WHEEL_ACTIONS[action].tolist(),
            "activations": {},
            "frame": {
                "width": frame.shape[1],
                "height": frame.shape[0],
                "rgb": base64.b64encode(frame.tobytes()).decode("ascii"),
            },
        }

    def append(
        self,
        sample: dict[str, object],
        result: _Step,
        episode_return: float,
    ) -> None:
        progress = (
            float(result.lane_progress_m[0])
            if result.lane_progress_m is not None
            else None
        )
        if progress is not None and not isfinite(progress):
            progress = None
        if progress is not None:
            self.progress = (self.progress or 0.0) + progress
        sample["outcome"] = {
            "episode": 1,
            "episode_step": sample["step"],
            "reward": float(result.rewards[0]),
            "episode_return": episode_return,
            "terminated": bool(result.terminated[0]),
            "truncated": bool(result.truncated[0]),
            "lane_progress_m": progress,
            "episode_progress_m": self.progress,
        }
        data = json.dumps(sample, allow_nan=False)
        if len(data) > _MAX_SAMPLE_BYTES:
            message = "A decision exceeds the Viewer recording size limit."
            raise ValueError(message)
        self.archive.writestr(f"samples/{len(self.steps):06d}.json", data)
        self.steps.append({"step": sample["step"], "time_s": sample["time_s"]})


@contextmanager
def _record(
    path: Path | None, environments: _EngineGroup, port: int,
    learner: TabularQLearning,
) -> Generator[_Recording | None, None, None]:
    if path is None:
        yield None
        return
    if environments.replica_count != 1:
        message = "Recording requires exactly one Gym environment."
        raise ValueError(message)
    if path.exists():
        message = f"Recording {path} already exists."
        raise FileExistsError(message)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "recording.zip"
        with ZipFile(temporary, "x", ZIP_DEFLATED) as archive:
            recording = _Recording(archive)
            policy_table = _policy_table(learner)
            yield recording
            if len(recording.steps) < _MIN_RECORD_STEPS:
                message = "A Viewer recording needs at least two decisions."
                raise ValueError(message)
            session = {
                "schema_version": 3,
                "session": recording.session_id,
                "run": "Greedy tabular lane follower",
                "algorithm": "Tabular Q-learning",
                "environments": environments.environment_labels((port,)),
                "observation_labels": [
                    "Lane offset (m)", "Heading error (rad)",
                ],
                "action_space": "discrete",
                "action_mapping": (
                    "Straight, mild left/right, strong left/right"
                ),
                "networks": [],
                "policy_table": policy_table,
            }
            manifest = {
                "format": "duckietown-gym-recording-v1",
                "session": session,
                "slot": 0,
                "steps": recording.steps,
            }
            data = json.dumps(manifest, allow_nan=False)
            if len(data) > _MAX_MANIFEST_BYTES:
                message = "The manifest exceeds the Viewer size limit."
                raise ValueError(message)
            archive.writestr("manifest.json", data)
        path.hardlink_to(temporary)


def _evaluate(
    environments: _EngineGroup,
    learner: TabularQLearning,
    observations: NDArray[np.uint8],
    recording: _Recording | None,
) -> _Evaluation:
    done = np.zeros(environments.replica_count, dtype=np.bool_)
    returns = np.zeros(environments.replica_count)
    transitions = terminated = 0
    while not done.all():
        errors, valid = environments.lane_errors()
        states = _lane_states(errors, valid)
        actions = [learner.act(state) for state in states]
        commands = _WHEEL_ACTIONS[actions]
        commands[done] = 0
        sample = None
        if recording is not None:
            lateral, heading = errors[0]
            sample = recording.observe(
                observations[0],
                [
                    float(lateral) if valid[0] else None,
                    float(heading) if valid[0] else None,
                ],
                states[0],
                actions[0],
                learner.action_values(states[0]),
            )
        result = environments.step(commands)
        active = ~done & ~result.reset_mask
        returns[active] += result.rewards[active]
        if recording is not None and sample is not None and active[0]:
            recording.append(sample, result, float(returns[0]))
        observations = result.observations
        transitions += int(active.sum())
        terminated += int((active & result.terminated).sum())
        done |= result.terminated | result.truncated
    return _Evaluation(transitions, float(returns.mean()), terminated)


def _save(path: Path, learner: TabularQLearning) -> None:
    state = {"format": _FORMAT, **learner.state_dict()}
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "policy.json"
        temporary.write_text(
            json.dumps(state, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        path.hardlink_to(temporary)


def _load(path: Path, learner: TabularQLearning) -> None:
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or state.get("format") != _FORMAT:
        message = "Expected a Duckiematrix tabular lane checkpoint."
        raise ValueError(message)
    learner.load_state_dict(state)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("job", choices=("train", "execute"))
    parser.add_argument("checkpoint", type=Path, help="Q-table JSON file.")
    parser.add_argument("--port", type=int, default=7501, help="Engine port.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--record", type=Path, help="Save execution to a new Viewer ZIP.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="Training transitions across environments or execution horizon.",
    )
    starts = parser.add_mutually_exclusive_group()
    starts.add_argument(
        "--lane-starts",
        action="store_true",
        help="Sample authored starts.",
    )
    starts.add_argument(
        "--reset-pose",
        type=float,
        nargs=3,
        action="append",
        metavar=("X", "Y", "YAW"),
        help="Repeat to sample starting poses.",
    )
    args = parser.parse_args()
    if args.steps is None:
        args.steps = (
            _TRAINING_TRANSITIONS if args.job == "train" else _EPISODE_STEPS
        )
    if args.steps < 1 or not 1 <= args.port <= _MAX_PORT or args.seed < 0:
        parser.error("Use positive steps, valid port, and nonnegative seed.")
    if args.record is not None and (
        args.job != "execute"
        or not _MIN_RECORD_STEPS <= args.steps <= _MAX_RECORD_STEPS
        or args.record.suffix.lower() != ".zip"
    ):
        parser.error(
            "--record requires execute, 2 to 1,024 steps, and a ZIP path.",
        )
    args.poses = []
    for x, y, yaw in args.reset_pose or ():
        if not all(map(isfinite, (x, y, yaw))):
            parser.error("--reset-pose coordinates must be finite.")
        args.poses.append({"x": x, "y": y, "yaw": yaw})
    return args


def main() -> None:
    """Run the simulator-only recipe with a readable JSON checkpoint."""
    args = _arguments()
    training = args.job == "train"
    learner = TabularQLearning(
        _OFF_LANE + 1,
        len(_WHEEL_ACTIONS),
        seed=args.seed,
    )
    try:
        if training:
            if args.checkpoint.exists():
                message = f"Checkpoint {args.checkpoint} already exists."
                raise FileExistsError(message)
            if not args.checkpoint.parent.is_dir():
                message = f"Directory {args.checkpoint.parent} does not exist."
                raise FileNotFoundError(message)
        else:
            _load(args.checkpoint, learner)
        with _environments(
            (args.port,),
            _EPISODE_STEPS if training else args.steps,
            lane_starts=args.lane_starts,
        ) as environments:
            observations = environments.reset(args.seed, args.poses)
            if training:
                transitions = _train(environments, learner, args.steps)
            else:
                with _record(
                    args.record, environments, args.port, learner,
                ) as recording:
                    result = _evaluate(
                        environments, learner, observations, recording,
                    )
        if training:
            _save(args.checkpoint, learner)
            sys.stdout.write(
                f"Saved {args.checkpoint} after "
                f"{_counted(transitions, 'transition')}.\n",
            )
        else:
            sys.stdout.write(
                f"Executed {args.checkpoint}: "
                f"{_counted(result.transitions, 'transition')}, "
                f"mean return {result.mean_return:.2f}, "
                f"{_counted(result.terminated, 'environment')} terminated.\n",
            )
            if args.record is not None:
                sys.stdout.write(f"Saved Viewer recording to {args.record}.\n")
    except (OSError, ValueError) as error:
        message = f"Tabular lane {args.job} failed: {error}"
        raise SystemExit(message) from error


if __name__ == "__main__":
    main()
