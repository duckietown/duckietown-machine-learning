# ruff: noqa: INP001
"""Record a neural policy that reads lane pose from Duckiematrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from duckietown_machine_learning.workloads._duckiematrix import _environments
from duckietown_machine_learning.workloads._inspector import _Inspector
from duckietown_machine_learning.workloads._learning import (
    _evaluate,
    _make_learner,
    _train,
)
from duckietown_machine_learning.workloads._matrix_learning import (
    _MatrixTask,
    _ObservationEncoder,
)

if TYPE_CHECKING:
    from torch import Tensor

    from duckietown_machine_learning.workloads._duckiematrix import (
        _EngineGroup,
    )

_START = {"x": 1.208, "y": 0.186, "yaw": 0.10}
_TRAIN_STEPS = 384
_REPLAY_STEPS = 64
_MIN_SAMPLES = 2
_MAX_PORT = 65535
_FIELDS = [
    {"name": "Lane offset", "unit": "m"},
    {"name": "Heading error", "unit": "rad"},
    {"name": "Lane detected"},
]
_OBSERVATION: dict[str, object] = {
    "kind": "numeric",
    "fields": _FIELDS,
    "source": "Duckiematrix ground truth",
    "coordinate_frame": "Relative to the lane center and tangent",
    "preprocessing": (
        "Right is positive. If no lane is detected, both errors are zero "
        "and Lane detected is 0."
    ),
    "input_networks": ["policy"],
}


def _lane_pose(environments: _EngineGroup) -> Tensor:
    errors, valid = environments.lane_errors()
    if not np.isfinite(errors[valid]).all():
        message = "Duckiematrix returned non-finite lane errors."
        raise ValueError(message)
    return torch.as_tensor(
        np.column_stack((np.where(valid[:, None], errors, 0), valid)),
        dtype=torch.float32,
    )


def _capture(directory: Path, port: int) -> None:
    with _environments((port,), _REPLAY_STEPS) as environments:
        if environments.replica_count != 1:
            message = "Start Duckiematrix with exactly one Gym environment."
            raise ValueError(message)
        adapter = _ObservationEncoder(
            len(_FIELDS), lambda _: _lane_pose(environments),
        )
        task = _MatrixTask(environments, (_START,), (), observation=adapter)
        torch.manual_seed(7)
        inspector = _Inspector(directory, "Lane-pose follower", "BC", rate=120)
        try:
            policy = _make_learner(
                "bc", task.shape, "cpu", inspector=inspector,
            )
            _train(task, policy, _TRAIN_STEPS, 7)
            playback = _MatrixTask(
                environments, (_START,), (), observation=adapter,
                inspector=inspector,
            )
            inspector.start(
                environments.environment_labels((port,)),
                _OBSERVATION,
                "continuous",
                "left / right wheels",
            )
            _evaluate(
                playback, policy, _REPLAY_STEPS, playback.reset(17),
                inspector=inspector,
            )
        finally:
            inspector.close()


def _archive(directory: Path, output: Path) -> int:
    session = json.loads((directory / "session.json").read_bytes())
    history = json.loads((directory / "history.json").read_bytes())
    steps = history["samples"]
    if len(steps) < _MIN_SAMPLES:
        message = "The Viewer replay needs at least two recorded decisions."
        raise ValueError(message)
    manifest = {
        "format": "duckietown-gym-recording-v1",
        "session": session,
        "slot": 0,
        "steps": steps,
    }
    temporary = directory / "replay.zip"
    with ZipFile(temporary, "x", ZIP_DEFLATED) as archive:
        archive.writestr(
            "manifest.json", json.dumps(manifest, allow_nan=False),
        )
        for index, row in enumerate(steps):
            archive.write(
                directory / f"sample-0-{row['step']}.json",
                f"samples/{index:06d}.json",
            )
    output.hardlink_to(temporary)
    return len(steps)


def main() -> None:
    """Write a real Gym recording without replacing an existing file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New Viewer replay ZIP.")
    parser.add_argument("--port", type=int, default=7501, help="Engine port.")
    args = parser.parse_args()
    output: Path = args.output
    if (
        output.suffix.lower() != ".zip" or output.exists()
        or not output.parent.is_dir() or not 1 <= args.port <= _MAX_PORT
    ):
        parser.error("Use a new ZIP in an existing folder and a valid port.")
    try:
        with TemporaryDirectory(dir=output.parent) as directory:
            scratch = Path(directory)
            _capture(scratch, args.port)
            count = _archive(scratch, output)
    except (OSError, ValueError) as error:
        message = f"Could not record the lane-pose replay: {error}"
        raise SystemExit(message) from error
    sys.stdout.write(f"Saved {count} Duckiematrix decisions to {output}.\n")


if __name__ == "__main__":
    main()
