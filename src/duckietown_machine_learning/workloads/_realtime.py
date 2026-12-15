"""Run a camera policy on a free-running local Duckiematrix Engine."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from duckietown_machine_learning.lane_following import (
    LaneSample,
    PhysicalLaneFollower,
    _body_pose,
)

from . import _counted
from ._duckiematrix import _REVERSE_TOLERANCE_M
from ._matrix_learning import _checkpoint

if TYPE_CHECKING:
    from pathlib import Path

    from duckietown.sdk.robots.duckiebot.realtime import (
        RealtimeDuckiebotTopics,
    )

    from duckietown_machine_learning.lane_following import WheelCalibration

    from ._matrix_learning import _SimulationRun

_MAX_SAMPLE_AGE_S = 0.25


def _topics(entity: str, port: int) -> RealtimeDuckiebotTopics:
    try:
        from duckietown.sdk.robots.duckiebot.realtime import (  # noqa: PLC0415
            RealtimeDuckiebotTopics,
        )
    except ModuleNotFoundError as error:
        if error.name not in (
            "duckietown",
            "duckietown.sdk",
            "duckietown.sdk.robots.duckiebot.realtime",
        ):
            raise
        message = "Install the 'realtime' extra with an up-to-date SDK."
        raise SystemExit(message) from error
    return RealtimeDuckiebotTopics(entity, port=port)


def _execute(
    run: _SimulationRun,
    entity: str,
    *,
    calibration: WheelCalibration,
    record: Path | None,
) -> None:
    robot = _topics(entity, run.ports[0])
    path = _checkpoint(run.run)
    try:
        follower = PhysicalLaneFollower(
            path,
            calibration=calibration,
            send_wheels=robot.send_wheels,
            max_sample_age_s=_MAX_SAMPLE_AGE_S,
            reverse_tolerance_m=_REVERSE_TOLERANCE_M,
            device=run.device,
            algorithm=run.algorithm,
        )
    except FileNotFoundError as error:
        message = f"Checkpoint {path} not found. Train --run {run.run} first."
        raise SystemExit(message) from error
    except (TypeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    try:
        with robot.feedback() as read:
            def read_sample(timeout: float) -> LaneSample:
                sample = read(timeout)
                p, q = sample.pose.position, sample.pose.rotation
                pose = _body_pose((p.x, p.y, p.z), (q.w, q.x, q.y, q.z))
                return LaneSample(
                    sample.frame,
                    pose,
                    sample.frame_time_s,
                    sample.pose_time_s,
                )

            follower.run(read_sample, steps=run.steps, record=record)
    except (OSError, ValueError) as error:
        message = f"Realtime execution failed for {entity}: {error}"
        raise SystemExit(message) from error
    sys.stdout.write(
        f"Executed {path} in Realtime on {entity}: "
        f"{_counted(run.steps, 'decision')}.\n",
    )
