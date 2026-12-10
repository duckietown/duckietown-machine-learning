# Copyright (c) 2026 Duckietown contributors

"""Offline evidence for traction and command delivery profiles."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby, pairwise
from math import cos, fsum, isfinite, pi, remainder, sin, sqrt, tau
from operator import itemgetter
from statistics import median, quantiles
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from duckietown_machine_learning.lane_following import PlanarPose


@dataclass(frozen=True, slots=True)
class WheelGeometry:
    """Track width and effective rolling radii in meters."""

    track_width_m: float
    left_radius_m: float
    right_radius_m: float

    def __post_init__(self) -> None:
        """Require finite, positive dimensions."""
        if not all(
            isfinite(value) and value > 0
            for value in (
                self.track_width_m,
                self.left_radius_m,
                self.right_radius_m,
            )
        ):
            message = "Wheel dimensions must be finite and positive."
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class WheelChassisSample:
    """Time-aligned independent axle pose and signed wheel angles."""

    time_s: float
    pose: PlanarPose
    left_angle_rad: float
    right_angle_rad: float

    def __post_init__(self) -> None:
        """Reject invalid timestamps and angles in the input trace."""
        if not all(
            isfinite(value)
            for value in (
                self.time_s,
                self.left_angle_rad,
                self.right_angle_rad,
            )
        ):
            message = "Wheel trace times and angles must be finite."
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class TractionFit:
    """Effective rolling ratios and held-out travel errors, not grip."""

    uniform_ratio: float
    left_ratio: float
    right_ratio: float
    validation_intervals: int
    validation_nominal_rmse_m: float
    validation_uniform_rmse_m: float
    validation_per_wheel_rmse_m: float
    validation_lateral_rmse_m: float


@dataclass(frozen=True, slots=True)
class _Travel:
    rolled_m: tuple[float, float]
    ground_m: tuple[float, float]
    lateral_m: float


def _trace_travel(
    samples: Iterable[WheelChassisSample],
    geometry: WheelGeometry,
) -> list[_Travel]:
    trace = []
    for before, after in pairwise(samples):
        if after.time_s <= before.time_s:
            message = "Wheel/chassis sample times must strictly increase."
            raise ValueError(message)
        heading = remainder(before.pose.yaw_rad, tau)
        turn = remainder(remainder(after.pose.yaw_rad, tau) - heading, tau)
        if abs(turn) == pi:
            message = "A half-turn between chassis samples is ambiguous."
            raise ValueError(message)
        half_turn = turn / 2
        middle = heading + half_turn
        dx = after.pose.x_m - before.pose.x_m
        dy = after.pose.y_m - before.pose.y_m
        chord = dx * cos(middle) + dy * sin(middle)
        # Convert the axle chord to arc length for a short turn.
        center = chord * (half_turn / sin(half_turn) if half_turn else 1)
        differential = geometry.track_width_m * half_turn
        travel = _Travel(
            rolled_m=(
                (after.left_angle_rad - before.left_angle_rad)
                * geometry.left_radius_m,
                (after.right_angle_rad - before.right_angle_rad)
                * geometry.right_radius_m,
            ),
            ground_m=(center - differential, center + differential),
            lateral_m=-dx * sin(middle) + dy * cos(middle),
        )
        if not all(
            isfinite(value)
            for value in (*travel.rolled_m, *travel.ground_m, travel.lateral_m)
        ):
            message = "Wheel/chassis displacement exceeds the numeric range."
            raise ValueError(message)
        trace.append(travel)
    return trace


def _wheel_terms(
    trace: Sequence[_Travel],
    wheel: int,
    min_travel_m: float,
) -> tuple[float, float]:
    pairs = [
        (sample.rolled_m[wheel], sample.ground_m[wheel])
        for sample in trace
        if abs(sample.rolled_m[wheel]) >= min_travel_m
    ]
    if not pairs:
        message = "The fit trace must show measurable travel on each wheel."
        raise ValueError(message)
    return fsum(rolled * ground for rolled, ground in pairs), fsum(
        rolled**2 for rolled, _ in pairs
    )


def _travel_rmse(
    trace: Sequence[_Travel],
    ratio: tuple[float, float],
) -> float:
    squared_error = fsum(
        (rolled * scale - ground) ** 2
        for sample in trace
        for rolled, scale, ground in zip(
            sample.rolled_m,
            ratio,
            sample.ground_m,
            strict=True,
        )
    )
    return sqrt(squared_error / (2 * len(trace)))


def fit_traction(
    training: Iterable[WheelChassisSample],
    validation: Iterable[WheelChassisSample],
    *,
    geometry: WheelGeometry,
    min_wheel_travel_m: float,
) -> TractionFit:
    """Fit effective wheel travel and compare it with pure rolling.

    Supply separate aligned runs, with unwrapped signed wheel angles
    and independent poses at the axle center. Low-rotation intervals
    are excluded from the fit but still count in the validation error.
    """
    if training is validation:
        message = "Use separate fit and validation traces."
        raise ValueError(message)
    if not isfinite(min_wheel_travel_m) or min_wheel_travel_m <= 0:
        message = "The minimum wheel travel must be finite and positive."
        raise ValueError(message)
    train = _trace_travel(training, geometry)
    left_product, left_squared = _wheel_terms(train, 0, min_wheel_travel_m)
    right_product, right_squared = _wheel_terms(train, 1, min_wheel_travel_m)
    test = _trace_travel(validation, geometry)
    if not all(
        any(
            abs(sample.rolled_m[wheel]) >= min_wheel_travel_m
            for sample in test
        )
        for wheel in (0, 1)
    ):
        message = "The validation trace needs measurable travel on each wheel."
        raise ValueError(message)
    left = left_product / left_squared
    right = right_product / right_squared
    uniform = (left_product + right_product) / (left_squared + right_squared)
    if not all(isfinite(ratio) for ratio in (left, right, uniform)):
        message = "The wheel travel fit is not finite."
        raise ValueError(message)
    return TractionFit(
        uniform_ratio=uniform,
        left_ratio=left,
        right_ratio=right,
        validation_intervals=len(test),
        validation_nominal_rmse_m=_travel_rmse(test, (1, 1)),
        validation_uniform_rmse_m=_travel_rmse(test, (uniform, uniform)),
        validation_per_wheel_rmse_m=_travel_rmse(test, (left, right)),
        validation_lateral_rmse_m=sqrt(
            fsum(sample.lateral_m**2 for sample in test) / len(test),
        ),
    )


@dataclass(frozen=True, slots=True)
class CommandTiming:
    """Issue and pre-actuator receipt of one complete wheel command."""

    sequence: int
    issued_s: float
    received_s: float | None

    def __post_init__(self) -> None:
        """Check sequence numbers and timestamps."""
        if (
            not isinstance(self.sequence, int)
            or isinstance(self.sequence, bool)
            or self.sequence < 0
        ):
            message = "The command sequence must be a nonnegative integer."
            raise ValueError(message)
        if not isfinite(self.issued_s):
            message = "The command issue time must be finite."
            raise ValueError(message)
        if self.received_s is not None and (
            not isfinite(self.received_s) or self.received_s < self.issued_s
        ):
            message = "Command receipt cannot precede issue on the same clock."
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class CommandLinkReport:
    """One-epoch pre-actuator delivery statistics."""

    issued: int
    received: int
    late_arrivals: int
    unreceived_past_deadline: int
    unresolved: int
    out_of_order_arrivals: int
    longest_missed_deadline_run: int
    median_delay_s: float | None
    p95_delay_s: float | None
    max_delay_s: float | None


def _check_command_trace(
    trace: Sequence[CommandTiming],
    observed_through_s: float,
    max_age_s: float,
) -> None:
    if not trace or not isfinite(observed_through_s):
        message = "Provide a nonempty trace and its finite observation end."
        raise ValueError(message)
    if not isfinite(max_age_s) or max_age_s <= 0:
        message = "The command freshness budget must be finite and positive."
        raise ValueError(message)
    if any(
        current.sequence != previous.sequence + 1
        or current.issued_s < previous.issued_s
        for previous, current in pairwise(trace)
    ):
        message = "Command sequences must be contiguous and in issue order."
        raise ValueError(message)
    if any(
        item.issued_s > observed_through_s
        or (
            item.received_s is not None
            and item.received_s > observed_through_s
        )
        for item in trace
    ):
        message = "The trace contains events after observation ended."
        raise ValueError(message)


def _count_reordered(arrivals: Sequence[tuple[float, int]]) -> int:
    newest = -1
    count = 0
    for _, group in groupby(sorted(arrivals), key=itemgetter(0)):
        sequences = [sequence for _, sequence in group]
        # Receipts with equal timestamps have no known internal order.
        count += sum(sequence < newest for sequence in sequences)
        newest = max(newest, *sequences)
    return count


def analyze_command_link(
    trace: Sequence[CommandTiming],
    *,
    observed_through_s: float,
    max_age_s: float,
) -> CommandLinkReport:
    """Measure a normal-command link without assuming actuator delay.

    Keep outstanding commands at the end of the observation distinct
    from commands that missed a deadline. Use one uninterrupted epoch
    with all issue records and synchronized pre-actuator receipts.
    """
    _check_command_trace(trace, observed_through_s, max_age_s)
    arrivals = []
    delays = []
    late = missing = unresolved = streak = longest = 0
    for item in trace:
        receipt = item.received_s
        deadline = item.issued_s + max_age_s
        if receipt is not None:
            arrivals.append((receipt, item.sequence))
            delays.append(receipt - item.issued_s)
            missed = receipt > deadline
            late += missed
        else:
            missed = observed_through_s >= deadline
            missing += missed
            unresolved += not missed
        streak = streak + 1 if missed else 0
        longest = max(longest, streak)
    maximum = max(delays, default=None)
    return CommandLinkReport(
        issued=len(trace),
        received=len(arrivals),
        late_arrivals=late,
        unreceived_past_deadline=missing,
        unresolved=unresolved,
        out_of_order_arrivals=_count_reordered(arrivals),
        longest_missed_deadline_run=longest,
        median_delay_s=median(delays) if delays else None,
        p95_delay_s=(
            quantiles(delays, n=100, method="inclusive")[94]
            if len(delays) > 1
            else maximum
        ),
        max_delay_s=maximum,
    )
