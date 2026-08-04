"""Pure geometry contracts for the excavator platform, ramp, and truck."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from robots.mathscavator9000.constants import (
    DUMP_POINT,
    EXCAVATOR_TRACK_MAX_XY,
    EXCAVATOR_TRACK_MIN_XY,
    FOLD,
    JOINT_LOWER,
    JOINT_UPPER,
    PLATFORM_CLEARANCE,
    PLATFORM_ELEVATION,
    POD_CENTER,
    POD_HEIGHT,
    POD_SIZE,
    RAMP_ANGLE,
    RAMP_BOTTOM_Y,
    RAMP_CENTER,
    RAMP_COS,
    RAMP_LENGTH,
    RAMP_ORIENTATION_XYZW,
    RAMP_RUN,
    RAMP_SIN,
    RAMP_THICKNESS,
    RAMP_TOP_Y,
    RAMP_WIDTH,
    TRUCK_AABB_HI,
    TRUCK_AABB_LO,
    TRUCK_FORWARD_DIRECTION_XY,
    TRUCK_FORWARD_SHIFT_M,
    TRUCK_LADLE_BED_HI,
    TRUCK_LADLE_BED_LO,
    TRUCK_SCENE_OFFSET_XY,
    TRUCK_TRANSLATION,
)


def test_initial_pose_is_compact_and_within_joint_limits() -> None:
    np.testing.assert_allclose(FOLD, (0.0, 0.764, 0.467, -2.0), atol=1.0e-6)
    assert np.all(FOLD >= JOINT_LOWER)
    assert np.all(FOLD <= JOINT_UPPER)


def test_default_camera_is_in_front_of_excavator_and_behind_truck(repo_root: Path) -> None:
    source = (repo_root / "robots" / "mathscavator9000" / "env_cfg.py").read_text(encoding="utf-8")
    assert "viewer_eye = (0.0, 24.0, 8.5)" in source
    assert "viewer_target = (0.0, 0.0, 3.8)" in source


def test_platform_contains_complete_track_footprint_with_clearance() -> None:
    deck_lo = np.asarray(POD_CENTER[:2]) - 0.5 * np.asarray(POD_SIZE[:2])
    deck_hi = np.asarray(POD_CENTER[:2]) + 0.5 * np.asarray(POD_SIZE[:2])
    np.testing.assert_allclose(EXCAVATOR_TRACK_MIN_XY - deck_lo, PLATFORM_CLEARANCE, atol=1.0e-5)
    np.testing.assert_allclose(deck_hi - EXCAVATOR_TRACK_MAX_XY, PLATFORM_CLEARANCE, atol=1.0e-5)


def test_ramp_holds_complete_track_footprint() -> None:
    track_size = EXCAVATOR_TRACK_MAX_XY - EXCAVATOR_TRACK_MIN_XY
    assert RAMP_WIDTH >= float(track_size[0] + 2.0 * PLATFORM_CLEARANCE)
    assert RAMP_RUN >= float(track_size[1] + 2.0 * PLATFORM_CLEARANCE)


def test_ramp_joins_elevated_deck_and_ground() -> None:
    top_y = RAMP_CENTER[1] + 0.5 * RAMP_LENGTH * RAMP_COS - 0.5 * RAMP_THICKNESS * RAMP_SIN
    top_z = RAMP_CENTER[2] + 0.5 * RAMP_LENGTH * RAMP_SIN + 0.5 * RAMP_THICKNESS * RAMP_COS
    bottom_y = RAMP_CENTER[1] - 0.5 * RAMP_LENGTH * RAMP_COS - 0.5 * RAMP_THICKNESS * RAMP_SIN
    bottom_z = RAMP_CENTER[2] - 0.5 * RAMP_LENGTH * RAMP_SIN + 0.5 * RAMP_THICKNESS * RAMP_COS
    np.testing.assert_allclose((top_y, top_z), (RAMP_TOP_Y, PLATFORM_ELEVATION + POD_HEIGHT), atol=1.0e-6)
    np.testing.assert_allclose((bottom_y, bottom_z), (RAMP_BOTTOM_Y, 0.0), atol=1.0e-6)


def test_ramp_uses_isaac_lab_xyzw_quaternion() -> None:
    expected = (math.sin(0.5 * RAMP_ANGLE), 0.0, 0.0, math.cos(0.5 * RAMP_ANGLE))
    np.testing.assert_allclose(RAMP_ORIENTATION_XYZW, expected, atol=1.0e-8)


def test_environment_does_not_spawn_pile_walls(repo_root: Path) -> None:
    source = (repo_root / "robots" / "mathscavator9000" / "env.py").read_text(encoding="utf-8")
    assert 'box("pit_wall_' not in source


def test_truck_and_task_bounds_share_the_one_metre_forward_offset() -> None:
    expected_offset = np.array([0.0, -1.0], dtype=np.float32)
    np.testing.assert_allclose(TRUCK_FORWARD_SHIFT_M * TRUCK_FORWARD_DIRECTION_XY, expected_offset)
    np.testing.assert_allclose(TRUCK_SCENE_OFFSET_XY, expected_offset)
    np.testing.assert_allclose(TRUCK_TRANSLATION, (-7.16, -6.12, 0.0), atol=1.0e-6)
    np.testing.assert_allclose(TRUCK_AABB_LO, (-10.40, -10.86, 0.0), atol=1.0e-6)
    np.testing.assert_allclose(TRUCK_AABB_HI, (-3.44, -0.63, 5.91), atol=1.0e-6)
    np.testing.assert_allclose(TRUCK_LADLE_BED_LO, (-9.827, -10.218), atol=1.0e-6)
    np.testing.assert_allclose(TRUCK_LADLE_BED_HI, (-4.490, -0.628), atol=1.0e-6)
    np.testing.assert_allclose(DUMP_POINT, (-5.2, -4.7, 5.4), atol=1.0e-6)
