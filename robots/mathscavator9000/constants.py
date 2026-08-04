"""Pure-Python constants for the excavator BC-Transformer experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_ROOT = PROJECT_ROOT / "assets"
EXCAVATOR_USD = ASSETS_ROOT / "mathscavator9000" / "mathscavator9000_runtime.usd"
KINEMATIC_TRUCK_USD = ASSETS_ROOT / "komatsu_hd785" / "haul_truck_kinematic.usd"
STONE_USD = ASSETS_ROOT / "props" / "stone_unit.usda"

JOINT_NAMES = [
    "base_chassis_joint",
    "chassis_boom_joint",
    "boom_stick_joint",
    "stick_bucket_joint",
]
JOINT_LOWER = np.array([-3.1416, -0.559, -0.818, -2.269], dtype=np.float32)
JOINT_UPPER = np.array([3.1416, 1.242, 1.082, 0.0], dtype=np.float32)
# Compact game/teleop reset pose. The former (0.0, 1.2, 1.0, -2.0)
# configuration placed the bucket almost 12 m high. This keeps the bucket's
# lowest point about 0.26 m above the roughly 6.23 m cab roof.
FOLD = np.array([0.0, 0.764, 0.467, -2.0], dtype=np.float32)
BUCKET_LINK = "stick_bucket_link"
BUCKET_ANGLE_RANGE = 2.269
PLATFORM_ELEVATION = 1.0
EXCAVATOR_BASE_Z = 2.795 + PLATFORM_ELEVATION

BUCKET_LOCAL_BOX_MIN = np.array([-0.570, -1.835, -1.011], dtype=np.float32)
BUCKET_LOCAL_BOX_MAX = np.array([0.578, 0.124, 1.207], dtype=np.float32)
BUCKET_LOCAL_CORNERS = np.array(
    [
        [x, y, z]
        for x in (BUCKET_LOCAL_BOX_MIN[0], BUCKET_LOCAL_BOX_MAX[0])
        for y in (BUCKET_LOCAL_BOX_MIN[1], BUCKET_LOCAL_BOX_MAX[1])
        for z in (BUCKET_LOCAL_BOX_MIN[2], BUCKET_LOCAL_BOX_MAX[2])
    ],
    dtype=np.float32,
)

PIT_CENTER = np.array([0.0, 6.0, 0.30], dtype=np.float32)

# The base-link render bounds were measured from mathscavator9000_base.usd.
# They include both tracks and do not change as the upper articulation moves.
EXCAVATOR_TRACK_MIN_XY = np.array([-2.4000, -4.6196], dtype=np.float32)
EXCAVATOR_TRACK_MAX_XY = np.array([2.4000, 1.8196], dtype=np.float32)
PLATFORM_CLEARANCE = 0.60
POD_HEIGHT = 1.5
POD_SIZE = (
    float(EXCAVATOR_TRACK_MAX_XY[0] - EXCAVATOR_TRACK_MIN_XY[0] + 2.0 * PLATFORM_CLEARANCE),
    float(EXCAVATOR_TRACK_MAX_XY[1] - EXCAVATOR_TRACK_MIN_XY[1] + 2.0 * PLATFORM_CLEARANCE),
    POD_HEIGHT,
)
POD_CENTER = (
    float(0.5 * (EXCAVATOR_TRACK_MIN_XY[0] + EXCAVATOR_TRACK_MAX_XY[0])),
    float(0.5 * (EXCAVATOR_TRACK_MIN_XY[1] + EXCAVATOR_TRACK_MAX_XY[1])),
    PLATFORM_ELEVATION + POD_HEIGHT * 0.5,
)
# The access ramp can hold the complete track footprint with the same clearance
# as the deck. Its upper edge joins the deck's south edge and its lower upper
# surface terminates at ground level instead of hanging at PLATFORM_ELEVATION.
RAMP_RUN = POD_SIZE[1]
RAMP_WIDTH = POD_SIZE[0]
RAMP_THICKNESS = 0.28
RAMP_TOP_Y = POD_CENTER[1] - POD_SIZE[1] * 0.5
RAMP_BOTTOM_Y = RAMP_TOP_Y - RAMP_RUN
RAMP_RISE = PLATFORM_ELEVATION + POD_HEIGHT
RAMP_ANGLE = float(np.arctan2(RAMP_RISE, RAMP_RUN))
RAMP_LENGTH = float(np.sqrt(RAMP_RUN * RAMP_RUN + RAMP_RISE * RAMP_RISE))
RAMP_SIN = float(np.sin(RAMP_ANGLE))
RAMP_COS = float(np.cos(RAMP_ANGLE))
RAMP_CENTER = (
    POD_CENTER[0],
    0.5 * (RAMP_TOP_Y + RAMP_BOTTOM_Y) + 0.5 * RAMP_THICKNESS * RAMP_SIN,
    0.5 * RAMP_RISE - 0.5 * RAMP_THICKNESS * RAMP_COS,
)
# Isaac Lab 3 beta's shape backend consumes quaternions as (x, y, z, w).
RAMP_ORIENTATION_XYZW = (float(np.sin(0.5 * RAMP_ANGLE)), 0.0, 0.0, float(np.cos(0.5 * RAMP_ANGLE)))

# Park the truck 1 m forward along its departure direction (world -Y). Every
# task-space bound below derives from the same offset so visuals, collisions,
# load counting, and reward targets remain aligned.
TRUCK_FORWARD_SHIFT_M = 1.0
TRUCK_FORWARD_DIRECTION_XY = np.array([0.0, -1.0], dtype=np.float32)
TRUCK_SCENE_OFFSET_XY = TRUCK_FORWARD_SHIFT_M * TRUCK_FORWARD_DIRECTION_XY
_TRUCK_SCENE_OFFSET_XYZ = np.array([*TRUCK_SCENE_OFFSET_XY, 0.0], dtype=np.float32)
_TRUCK_BASE_TRANSLATION = np.array([-7.16, -5.12, 0.0], dtype=np.float32)
TRUCK_TRANSLATION = tuple(round(float(value), 3) for value in _TRUCK_BASE_TRANSLATION + _TRUCK_SCENE_OFFSET_XYZ)
TRUCK_AABB_LO = np.array([-10.40, -9.86, 0.0], dtype=np.float32) + _TRUCK_SCENE_OFFSET_XYZ
TRUCK_AABB_HI = np.array([-3.44, 0.37, 5.91], dtype=np.float32) + _TRUCK_SCENE_OFFSET_XYZ
TRUCK_LADLE_BED_LO = np.array([-9.827, -9.218], dtype=np.float32) + TRUCK_SCENE_OFFSET_XY
TRUCK_LADLE_BED_HI = np.array([-4.490, 0.372], dtype=np.float32) + TRUCK_SCENE_OFFSET_XY
BED_COUNT_MARGIN = 0.10
BED_COUNT_LO = TRUCK_LADLE_BED_LO - BED_COUNT_MARGIN
BED_COUNT_HI = TRUCK_LADLE_BED_HI + BED_COUNT_MARGIN
BED_COUNT_CENTER = 0.5 * (BED_COUNT_LO + BED_COUNT_HI)
BED_HALF = 0.5 * (BED_COUNT_HI - BED_COUNT_LO)
TRUCK_BED_FLOOR_Z = 2.05
BED_RIM_Z = 4.0
BED_Z_LO = 1.95
BED_Z_HI = 4.65
# PhysX resolves contacts at a small positive separation (the contact-offset
# envelope), so a penetration-only test never observes ordinary truck contact.
# The running scene consistently settles at about 0.0201 m on contact.
TRUCK_COLLISION_CLEARANCE_M = 0.03
TRUCK_CONTACT_FORCE_THRESHOLD_N = 1.0
DUMP_POINT = np.array([-5.2, -3.7, 5.4], dtype=np.float32) + _TRUCK_SCENE_OFFSET_XYZ

# Observation schema v4 keeps the 50D v3 signal layout but makes episode
# progress a fixed 25-second task clock. V3 derived progress from the simulator
# timeout (45 seconds during Mimic generation), which silently changed at eval.
LEGACY_OBS_DIM = 35
PREVIOUS_OBS_SCHEMA_VERSION = 3
OBS_SCHEMA_VERSION = 4
OBS_DIM = 50
OBS_NAMES = (
    "joint_pos_swing",
    "joint_pos_boom",
    "joint_pos_stick",
    "joint_pos_bucket",
    "joint_vel_swing",
    "joint_vel_boom",
    "joint_vel_stick",
    "joint_vel_bucket",
    "bucket_pos_x",
    "bucket_pos_y",
    "bucket_pos_z",
    "bucket_vel_x",
    "bucket_vel_y",
    "bucket_vel_z",
    "bucket_low_z",
    "bucket_curl",
    "bucket_mass",
    "delivered_mass",
    "pit_delta_x",
    "pit_delta_y",
    "pit_delta_z",
    "dump_delta_x",
    "dump_delta_y",
    "dump_delta_z",
    "dump_distance",
    "pit_xy_distance",
    "truck_collision",
    "in_material",
    "over_bed",
    "bucket_path_length",
    "episode_progress",
    "filtered_action_swing",
    "filtered_action_boom",
    "filtered_action_stick",
    "filtered_action_bucket",
    "cylinder_load_boom",
    "cylinder_load_stick",
    "cylinder_load_bucket",
    "bucket_reaction_force",
    "imu_accel_x",
    "imu_accel_y",
    "imu_accel_z",
    "imu_gyro_x",
    "imu_gyro_y",
    "imu_gyro_z",
    "target_error_swing",
    "target_error_boom",
    "target_error_stick",
    "target_error_bucket",
    "truck_signed_distance",
)
# V4 policies predict the executed normalized joint-rate command directly.
# V3 "rate" actions are the raw pre-EMA commands retained for old checkpoints.
ACTION_SCHEMA_VERSION = 4
RAW_RATE_ACTION_SCHEMA_VERSION = 3
LEGACY_ACTION_SCHEMA_VERSION = 2
ACTION_MODE_RATE_DIRECT = "rate_direct"
ACTION_MODE_RATE = "rate"
ACTION_MODE_LEGACY_DELTA = "legacy_delta"
ACTION_MODES = (ACTION_MODE_RATE_DIRECT, ACTION_MODE_RATE, ACTION_MODE_LEGACY_DELTA)
# Maximum operator command rates. Normal teleop occupies half of the normalized
# action range; Shift boost reaches the boundary without clipping.
MAX_JOINT_RATE_RAD_S = np.array([1.30, 1.10, 1.10, 1.10], dtype=np.float32)


def action_schema_version(action_mode: str) -> int:
    """Return the dataset contract version for one configured action mode."""

    mode = str(action_mode).strip().lower()
    if mode == ACTION_MODE_RATE_DIRECT:
        return ACTION_SCHEMA_VERSION
    if mode == ACTION_MODE_RATE:
        return RAW_RATE_ACTION_SCHEMA_VERSION
    if mode == ACTION_MODE_LEGACY_DELTA:
        return LEGACY_ACTION_SCHEMA_VERSION
    raise ValueError(f"action_mode must be one of {ACTION_MODES}; got {action_mode!r}")


CYLINDER_JOINT_NAMES = JOINT_NAMES[1:]
POLICY_HZ = 10
PHYSICS_HZ = 60
DEFAULT_EPISODE_S = 24.0
