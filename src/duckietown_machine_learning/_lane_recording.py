# Copyright (c) 2026 Duckietown contributors

"""Archive timestamped camera samples and policy requests."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from zipfile import ZipFile

from numpy.lib.format import write_array

if TYPE_CHECKING:
    from collections.abc import Generator
    from concurrent.futures import Future

    from .lane_following import ForwardOnlyDrive, LaneDecision, LaneSample

_MAX_PENDING = 4


class _LaneRecorder:
    def __init__(self, archive: ZipFile, worker: ThreadPoolExecutor) -> None:
        self.archive = archive
        self.worker = worker
        self.pending: deque[Future[None]] = deque()
        self.count = 0

    def require_capacity(self) -> None:
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        if len(self.pending) >= _MAX_PENDING:
            message = "Recording cannot keep up with the control loop."
            raise RuntimeError(message)

    def write(
        self,
        index: int,
        sample: LaneSample,
        decision: LaneDecision,
    ) -> None:
        name = f"samples/{index:06d}"
        frame = sample.frame.copy()
        metadata = {
            "frame_time_s": sample.frame_time_s,
            "pose_time_s": sample.pose_time_s,
            "pose": asdict(sample.pose),
            **asdict(decision),
        }

        def save() -> None:
            with self.archive.open(f"{name}.npy", "w") as target:
                write_array(target, frame, allow_pickle=False)
            self.archive.writestr(
                f"{name}.json",
                dumps(metadata, allow_nan=False),
            )

        self.pending.append(self.worker.submit(save))
        self.count += 1

    def finish(self, drive: ForwardOnlyDrive) -> None:
        for pending in self.pending:
            pending.result()
        self.archive.writestr(
            "manifest.json",
            dumps(
                {
                    "format": "duckietown-lane-recording-v1",
                    "clock": "monotonic",
                    "action_source": "policy_request",
                    "samples": self.count,
                    "forward_limits": asdict(drive.limits),
                    "wheel_calibration": asdict(drive.calibration),
                },
                allow_nan=False,
            ),
        )


@contextmanager
def _record_lane(
    path: Path,
    drive: ForwardOnlyDrive,
) -> Generator[_LaneRecorder, None, None]:
    if path.exists():
        message = f"Lane recording already exists: {path}"
        raise FileExistsError(message)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "lane.zip"
        temporary.touch(mode=0o600, exist_ok=False)
        with (
            ZipFile(temporary, "w") as archive,
            ThreadPoolExecutor(max_workers=1) as worker,
        ):
            recorder = _LaneRecorder(archive, worker)
            yield recorder
            recorder.finish(drive)
        path.hardlink_to(temporary)
