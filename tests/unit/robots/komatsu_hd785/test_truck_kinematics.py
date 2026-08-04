"""Pure kinematic contracts for the articulated haul truck."""

from __future__ import annotations

import math

import pytest

from robots.komatsu_hd785 import truck_rig


def test_wheel_speed_round_trips_through_ground_speed() -> None:
    assert truck_rig.wheel_speed_for_ground_speed(0.0) == 0.0
    speed = truck_rig.wheel_speed_for_ground_speed(6.64)
    assert speed == pytest.approx(5.0, abs=1.0e-3)
    assert truck_rig.ground_speed_for_wheel_speed(speed) == pytest.approx(6.64)


def test_straight_ahead_leaves_both_front_wheels_parallel() -> None:
    assert truck_rig.ackermann_steer_angles(0.0) == (0.0, 0.0)
    assert truck_rig.turn_radius_m(0.0) == math.inf


def test_inside_wheel_turns_further_than_outside_wheel() -> None:
    left, right = truck_rig.ackermann_steer_angles(math.radians(20.0))
    assert left > right > 0.0
    left_r, right_r = truck_rig.ackermann_steer_angles(math.radians(-20.0))
    assert left_r == pytest.approx(-right)
    assert right_r == pytest.approx(-left)


def test_ackermann_angles_agree_with_a_common_turn_centre() -> None:
    angle = math.radians(18.0)
    left, right = truck_rig.ackermann_steer_angles(angle)
    radius = truck_rig.turn_radius_m(angle)
    half_track = 0.5 * truck_rig.FRONT_TRACK_M
    assert math.atan(truck_rig.WHEELBASE_M / (radius - half_track)) == pytest.approx(left)
    assert math.atan(truck_rig.WHEELBASE_M / (radius + half_track)) == pytest.approx(right)


def test_steer_command_is_clamped_to_the_authored_joint_limit() -> None:
    left, right = truck_rig.ackermann_steer_angles(math.radians(90.0))
    assert abs(left) <= truck_rig.STEER_LIMIT_RAD + 1.0e-12
    assert abs(right) <= truck_rig.STEER_LIMIT_RAD + 1.0e-12


@pytest.mark.parametrize(
    ("command", "expected"),
    ((0.0, 0.0), (1.0, truck_rig.BED_TILT_LIMIT_RAD), (-5.0, 0.0), (5.0, truck_rig.BED_TILT_LIMIT_RAD)),
)
def test_bed_command_is_clamped_to_the_authored_range(command: float, expected: float) -> None:
    assert truck_rig.bed_tilt_angle_rad(command) == pytest.approx(expected)


def test_command_helpers_cover_every_actuated_joint() -> None:
    targets = truck_rig.joint_position_targets(math.radians(10.0), 0.5)
    targets.update(truck_rig.wheel_velocity_targets(3.0))
    assert set(targets) == set(truck_rig.JOINT_NAMES)
