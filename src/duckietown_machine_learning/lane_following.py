# Copyright (c) 2026 Duckietown contributors

"""Portable forward-only controls for a camera lane-following policy."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from math import atan2, cos, isclose, isfinite, remainder, sin, tau
from sys import exception
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

_IMAGE_DIMENSIONS = 3
_RGB_CHANNELS = 3


class MotionSafetyError(RuntimeError):
    """Motion or feedback is unsafe for a forward-only run."""


@dataclass(frozen=True, slots=True)
class ForwardOnlyLimits:
    """Forward speed in metres/s and yaw rate in radians/s."""

    max_forward_mps: float
    max_yaw_radps: float

    def __post_init__(self) -> None:
        """Require positive, finite limits."""
        if not all(
            isfinite(value) and value > 0
            for value in (self.max_forward_mps, self.max_yaw_radps)
        ):
            message = "Forward and yaw limits must be positive and finite."
            raise ValueError(message)

    def decode(self, throttle: float, turn: float) -> tuple[float, float]:
        """Convert normalized controls to forward speed and yaw rate."""
        if not (-1 <= throttle <= 1 and -1 <= turn <= 1):
            message = "Normalized throttle and turn must be in [-1, 1]."
            raise ValueError(message)
        return (
            (0.5 * (throttle + 1)) * self.max_forward_mps,
            turn * self.max_yaw_radps,
        )

    def encode(
        self,
        forward_mps: float,
        yaw_radps: float,
    ) -> tuple[float, float]:
        """Encode measured or expert targets for a demonstration."""
        if not (
            0 <= forward_mps <= self.max_forward_mps
            and -self.max_yaw_radps <= yaw_radps <= self.max_yaw_radps
        ):
            message = (
                "Demonstration target is outside the forward-only limits."
            )
            raise ValueError(message)
        return (
            2 * (forward_mps / self.max_forward_mps) - 1,
            yaw_radps / self.max_yaw_radps,
        )


@dataclass(frozen=True, slots=True)
class WheelCalibration:
    """Wheel track and wheel speeds at the backend's unit command."""

    track_width_m: float
    left_full_mps: float
    right_full_mps: float

    def __post_init__(self) -> None:
        """Require a usable track width and linear wheel gains."""
        if not all(
            isfinite(value) and value > 0
            for value in (
                self.track_width_m,
                self.left_full_mps,
                self.right_full_mps,
            )
        ):
            message = "Wheel track and speeds must be positive and finite."
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class ForwardOnlyDrive:
    """Translate portable actions into normalized wheel commands."""

    limits: ForwardOnlyLimits
    calibration: WheelCalibration

    def __post_init__(self) -> None:
        """Reject calibrations that would clip any admissible action."""
        calibration = self.calibration
        required = self.limits.max_forward_mps + (
            calibration.track_width_m / 2 * self.limits.max_yaw_radps
        )
        if required > min(
            calibration.left_full_mps,
            calibration.right_full_mps,
        ):
            message = (
                "Forward and yaw limits exceed the calibrated wheel speeds "
                f"(need {required:g} m/s on each wheel). Reduce the limits."
            )
            raise ValueError(message)

    def wheel_commands(
        self,
        throttle: float,
        turn: float,
    ) -> tuple[float, float]:
        """Decode the action without clipping the wheels."""
        forward, yaw = self.limits.decode(throttle, turn)
        calibration = self.calibration
        differential = calibration.track_width_m / 2 * yaw
        return (
            (forward - differential) / calibration.left_full_mps,
            (forward + differential) / calibration.right_full_mps,
        )


@dataclass(frozen=True, slots=True)
class PlanarPose:
    """Fixed-frame position and yaw, counterclockwise from +x."""

    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self) -> None:
        """Reject poses that cannot describe measured motion."""
        if not all(
            isfinite(value) for value in (self.x_m, self.y_m, self.yaw_rad)
        ):
            message = "Odometry pose must be finite."
            raise ValueError(message)


def _body_pose(
    position: tuple[float, float, float],
    quaternion: tuple[float, float, float, float],
) -> PlanarPose:
    if not all(isfinite(value) for value in (*position, *quaternion)):
        message = "Odometry pose must be finite."
        raise MotionSafetyError(message)
    w, x, y, z = quaternion
    if not isclose(w * w + x * x + y * y + z * z, 1, rel_tol=0.001):
        message = "Odometry returned a non-unit pose quaternion."
        raise MotionSafetyError(message)
    yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return PlanarPose(position[0], position[1], yaw)


@dataclass(frozen=True, slots=True)
class LaneSample:
    """Camera and measured pose with monotonic acquisition times."""

    frame: NDArray[np.uint8]
    pose: PlanarPose
    frame_time_s: float
    pose_time_s: float


@dataclass(frozen=True, slots=True)
class LaneDecision:
    """A timestamped policy request, not measured actuation."""

    normalized_action: tuple[float, float]
    wheel_commands: tuple[float, float]
    command_time_s: float


def check_forward_motion(
    previous: PlanarPose,
    current: PlanarPose,
    tolerance_m: float,
) -> None:
    """Reject backward displacement in the robot's frame."""
    if not isfinite(tolerance_m) or tolerance_m < 0:
        message = "Reverse tolerance must be finite and nonnegative."
        raise ValueError(message)
    yaw = remainder(previous.yaw_rad, tau)
    turn = remainder(remainder(current.yaw_rad, tau) - yaw, tau)
    middle = yaw + 0.5 * turn
    distance = (current.x_m - previous.x_m) * cos(middle) + (
        (current.y_m - previous.y_m) * sin(middle)
    )
    if not isfinite(distance) or distance < -tolerance_m:
        message = f"Unsafe signed forward displacement: {distance:g} m."
        raise MotionSafetyError(message)


class PhysicalLaneFollower:
    """Run a forward-only policy with a calibrated robot driver.

    Call step and stop serially. The driver must stop on command loss.
    Use measured odometry, not an estimate derived from commands.
    """

    def __init__(  # noqa: PLR0913
        self,
        checkpoint: Path,
        *,
        calibration: WheelCalibration,
        send_wheels: Callable[[float, float], None],
        max_sample_age_s: float,
        reverse_tolerance_m: float,
        device: str = "cpu",
        algorithm: str | None = None,
    ) -> None:
        """Load a policy and configure its sensor limits."""
        from .workloads._matrix_learning import (  # noqa: PLC0415
            _load_forward_policy,
        )

        if not isfinite(max_sample_age_s) or max_sample_age_s <= 0:
            message = "Maximum sample age must be positive and finite."
            raise ValueError(message)
        if not isfinite(reverse_tolerance_m) or reverse_tolerance_m < 0:
            message = "Reverse tolerance must be finite and nonnegative."
            raise ValueError(message)
        limits, self._predict = _load_forward_policy(
            checkpoint,
            device,
            algorithm=algorithm,
        )
        self._drive = ForwardOnlyDrive(limits, calibration)
        self._send_wheels = send_wheels
        self._max_sample_age_s = max_sample_age_s
        self._reverse_tolerance_m = reverse_tolerance_m
        self._previous: tuple[PlanarPose, float, float] | None = None
        self._stopped = False

    def _check_fresh(self, frame_time_s: float, pose_time_s: float) -> None:
        now = monotonic()
        if not all(
            0 <= now - sample <= self._max_sample_age_s
            for sample in (frame_time_s, pose_time_s)
        ):
            message = "Camera or odometry timestamp is stale or invalid."
            raise MotionSafetyError(message)

    def step(
        self,
        frame: NDArray[np.uint8],
        pose: PlanarPose,
        *,
        frame_time_s: float,
        pose_time_s: float,
    ) -> LaneDecision:
        """Drive once and return the request sent to the driver."""
        if self._stopped:
            message = (
                "Lane follower is stopped; create a new one before driving."
            )
            raise MotionSafetyError(message)
        sent = False
        try:
            self._check_fresh(frame_time_s, pose_time_s)
            if not isinstance(pose, PlanarPose):
                message = "Expected a measured PlanarPose."
                raise TypeError(message)
            if (
                frame.ndim != _IMAGE_DIMENSIONS
                or frame.shape[-1] != _RGB_CHANNELS
                or not all(frame.shape[:2])
                or frame.dtype.name != "uint8"
            ):
                message = "Expected a nonempty uint8 RGB camera frame."
                raise ValueError(message)
            if self._previous is not None:
                previous_pose, previous_frame_time, previous_pose_time = (
                    self._previous
                )
                if (
                    frame_time_s <= previous_frame_time
                    or pose_time_s <= previous_pose_time
                ):
                    message = "Camera and odometry samples must both advance."
                    raise MotionSafetyError(message)
                check_forward_motion(
                    previous_pose,
                    pose,
                    self._reverse_tolerance_m,
                )
            action = self._predict(frame)
            commands = self._drive.wheel_commands(*action)
            self._check_fresh(frame_time_s, pose_time_s)
            decision = LaneDecision(action, commands, monotonic())
            self._send_wheels(*commands)
            self._previous = (pose, frame_time_s, pose_time_s)
            sent = True
        finally:
            if not sent and (error := exception()) is not None:
                self._stop_after_failure(error)
        return decision

    def run(
        self,
        read_sample: Callable[[float], LaneSample],
        *,
        steps: int,
        record: Path | None = None,
    ) -> None:
        """Run a bounded feedback loop, then stop the robot.

        The reader must return fresh feedback within the given timeout
        (seconds) or raise. The driver still needs its own watchdog.
        Finalize recordings only after sending the zero command.
        """
        completed = False
        with ExitStack() as stack:
            try:
                if steps < 1:
                    message = "Expected at least one lane-following step."
                    raise ValueError(message)
                recorder = None
                if record is not None:
                    from ._lane_recording import _record_lane  # noqa: PLC0415

                    recorder = stack.enter_context(
                        _record_lane(record, self._drive),
                    )
                for index in range(steps):
                    sample = read_sample(self._max_sample_age_s)
                    if recorder is not None:
                        recorder.require_capacity()
                    decision = self.step(
                        sample.frame,
                        sample.pose,
                        frame_time_s=sample.frame_time_s,
                        pose_time_s=sample.pose_time_s,
                    )
                    if recorder is not None:
                        recorder.write(index, sample, decision)
                completed = True
            finally:
                if not self._stopped:
                    if completed:
                        self.stop()
                    elif (error := exception()) is not None:
                        self._stop_after_failure(error)

    def _stop_after_failure(self, error: BaseException) -> None:
        stopped = False
        try:
            self.stop()
            stopped = True
        finally:
            if not stopped and (stop_error := exception()) is not None:
                message = "Lane-following step and zero-command stop failed."
                raise BaseExceptionGroup(
                    message,
                    [error, stop_error],
                ) from None

    def stop(self) -> None:
        """Send zero commands and latch this instance stopped."""
        self._stopped = True
        self._send_wheels(0.0, 0.0)
