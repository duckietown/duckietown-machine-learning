# Copyright (c) 2026 Duckietown contributors

"""Verify offline fits against independent synthetic measurements."""

from math import cos, remainder, sin, sqrt, tau

import numpy as np
import pytest

from duckietown_machine_learning.lane_following import PlanarPose
from duckietown_machine_learning.motion_calibration import (
    CommandTiming,
    WheelChassisSample,
    WheelGeometry,
    analyze_command_link,
    fit_traction,
)

_GEOMETRY = WheelGeometry(
    track_width_m=0.14,
    left_radius_m=0.031,
    right_radius_m=0.033,
)


def _trace(
    wheel_travel: list[tuple[float, float]],
    ratios: tuple[float, float],
) -> list[WheelChassisSample]:
    x = y = left_angle = right_angle = 0.0
    heading = 3.1
    samples = [WheelChassisSample(0, PlanarPose(x, y, heading), 0, 0)]
    for step, (roll_l, roll_r) in enumerate(wheel_travel, start=1):
        left_angle += roll_l / _GEOMETRY.left_radius_m
        right_angle += roll_r / _GEOMETRY.right_radius_m
        left, right = roll_l * ratios[0], roll_r * ratios[1]
        turn = (right - left) / _GEOMETRY.track_width_m
        center = (left + right) / 2
        if turn:
            x += center * (sin(heading + turn) - sin(heading)) / turn
            y += center * (cos(heading) - cos(heading + turn)) / turn
        else:
            x += center * cos(heading)
            y += center * sin(heading)
        heading += turn
        pose = PlanarPose(x, y, remainder(heading, tau))
        sample = WheelChassisSample(
            step * 0.05,
            pose,
            left_angle,
            right_angle,
        )
        samples.append(sample)
    return samples


@pytest.mark.parametrize("ratios", [(1.0, 1.0), (0.8, 0.6), (1.1, 0.9)])
def test_traction_separates_wheel_rotation_from_chassis_motion(
    ratios: tuple[float, float],
) -> None:
    """Recover rolling ratios across turns, a pivot, and reversal."""
    train = _trace(
        [(0.06, 0.12), (0.12, 0.06), (-0.08, -0.08), (-0.05, 0.05)],
        ratios,
    )
    test = _trace([(0.09, 0.09), (0.11, 0.07)], ratios)
    result = fit_traction(
        train,
        test,
        geometry=_GEOMETRY,
        min_wheel_travel_m=0.001,
    )
    expected_uniform = sum(ratios) / 2
    np.testing.assert_allclose(
        [result.left_ratio, result.right_ratio, result.uniform_ratio],
        [*ratios, expected_uniform],
        atol=1e-12,
    )
    # The validation travel has different wheel energy than the fit.
    left_energy = 0.09**2 + 0.11**2
    right_energy = 0.09**2 + 0.07**2
    expected_errors = []
    for ratio in (1, expected_uniform):
        error_l = left_energy * (ratio - ratios[0]) ** 2
        error_r = right_energy * (ratio - ratios[1]) ** 2
        expected_errors.append(sqrt((error_l + error_r) / 4))
    np.testing.assert_allclose(
        [result.validation_nominal_rmse_m, result.validation_uniform_rmse_m],
        expected_errors,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [result.validation_per_wheel_rmse_m, result.validation_lateral_rmse_m],
        0,
        atol=1e-12,
    )


def test_traction_counts_stopped_wheel_skid_in_validation() -> None:
    """Keep skids with stopped wheels in the validation error."""
    nominal = (1.0, 1.0)
    train = _trace([(0.05, 0.05)], nominal)
    validation = _trace([(0.06, 0.06)], nominal)
    stopped = validation[-1]
    pose = stopped.pose
    skid_distance = 0.04
    skid_pose = PlanarPose(
        pose.x_m + skid_distance * cos(pose.yaw_rad),
        pose.y_m + skid_distance * sin(pose.yaw_rad),
        pose.yaw_rad,
    )
    skid = WheelChassisSample(
        0.1,
        skid_pose,
        stopped.left_angle_rad,
        stopped.right_angle_rad,
    )
    validation.append(skid)
    fit = fit_traction(
        train,
        validation,
        geometry=_GEOMETRY,
        min_wheel_travel_m=0.001,
    )
    np.testing.assert_allclose(
        fit.validation_uniform_rmse_m,
        skid_distance / sqrt(2),
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="measurable travel on each wheel"):
        fit_traction(
            validation[1:],
            train,
            geometry=_GEOMETRY,
            min_wheel_travel_m=0.001,
        )


def test_command_link_separates_misses_and_unresolved_commands() -> None:
    """Distinguish deadline misses, reordering, and censored tails."""
    trace = [
        CommandTiming(10, 0.0, 0.0625),
        CommandTiming(11, 0.125, 0.375),
        CommandTiming(12, 0.25, 0.3125),
        CommandTiming(13, 0.375, None),
        CommandTiming(14, 0.5, 0.75),
        CommandTiming(15, 0.625, None),
        CommandTiming(16, 0.75, None),
        CommandTiming(17, 0.8125, 0.8125),
    ]
    report = analyze_command_link(
        trace,
        observed_through_s=0.8125,
        max_age_s=0.125,
    )
    np.testing.assert_equal(
        (
            report.received,
            report.late_arrivals,
            report.unreceived_past_deadline,
            report.unresolved,
            report.out_of_order_arrivals,
            report.longest_missed_deadline_run,
        ),
        (5, 2, 2, 1, 1, 3),
    )
    np.testing.assert_equal(
        (report.median_delay_s, report.p95_delay_s, report.max_delay_s),
        (0.0625, 0.25, 0.25),
    )
    trace[1] = CommandTiming(11, 0.125, 0.3125)
    simultaneous = analyze_command_link(
        trace[:3],
        observed_through_s=0.3125,
        max_age_s=0.125,
    )
    np.testing.assert_equal(simultaneous.out_of_order_arrivals, 0)


def test_command_link_without_receipts_has_no_latency_estimate() -> None:
    """A wholly missing receiver trace does not imply zero delay."""
    report = analyze_command_link(
        [CommandTiming(1, 0.0, None), CommandTiming(2, 0.125, None)],
        observed_through_s=0.25,
        max_age_s=0.25,
    )
    np.testing.assert_equal(
        (
            report.received,
            report.unreceived_past_deadline,
            report.unresolved,
            report.median_delay_s,
            report.p95_delay_s,
            report.max_delay_s,
        ),
        (0, 1, 1, None, None, None),
    )


def test_command_link_rejects_bad_clock_alignment_and_missing_issues() -> None:
    """Reject publisher log gaps and incompatible clocks."""
    with pytest.raises(ValueError, match="cannot precede issue"):
        CommandTiming(4, 0.125, 0.0)
    with pytest.raises(ValueError, match="must be contiguous"):
        analyze_command_link(
            [CommandTiming(4, 0, 0), CommandTiming(6, 1, None)],
            observed_through_s=2,
            max_age_s=0.125,
        )
