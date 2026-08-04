"""Versioned contracts shared by student collection, training, and evaluation."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TEACHER_CHECKPOINT = (
    ROOT
    / "models"
    / "mathscavator9000"
    / "teacher_bc_transformer"
    / "runs"
    / "bc_xfmr_mimic500_return_complete_v4_canonical_left_rw15"
    / "20260726084024"
    / "models"
    / "model_epoch_1600.pth"
)
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
DEFAULT_COLLECTION_DATASET = (
    ROOT
    / "datasets"
    / "mathscavator9000"
    / "work"
    / "multimodal_perception"
    / "student_teacher1600_front_left_right_rgbd_lidar64x512_320x192.hdf5"
)
DEFAULT_TRAINING_DATASET = (
    ROOT
    / "datasets"
    / "mathscavator9000"
    / "curated"
    / "multimodal_perception"
    / "teacher_labeled_loading_cycles_525"
    / "teacher_labeled_loading_cycles_525.hdf5"
)
# Backward-compatible name used by collection and augmentation entry points.
DEFAULT_DATASET = DEFAULT_COLLECTION_DATASET
DEFAULT_OUTPUT = ROOT / "models" / "mathscavator9000" / "student_bc_transformer" / "runs"

STUDENT_OBS_SCHEMA_VERSION = 2
STUDENT_DATASET_SCHEMA_VERSION = 2
STUDENT_PROPRIO_DIM = 18
TEACHER_OBS_DIM = 50
ACTION_DIM = 4

RGB_WIDTH = 320
RGB_HEIGHT = 192
DEPTH_MAX_M = 40.0
LIDAR_CHANNELS = 64
LIDAR_AZIMUTH_BINS = 512
LIDAR_MAX_M = 40.0
POLICY_HZ = 10

# The environment times out at `episode_length_buf >= max_episode_length - 1`
# and resets inside the same `env.step` call, so a rollout of exactly
# `horizon_s * POLICY_HZ` steps records a post-reset scene as its final sample:
# empty bed, reset pose, zero delivered mass.  That silently fails every
# mass-based acceptance gate and poisons the last frame of every episode.
# `models/mathscavator9000/teacher_bc_transformer/eval_policy.py` reserves the same two-second margin, so the
# student path must reserve it to reproduce the selected teacher's results.
EPISODE_LENGTH_MARGIN_S = 2.0

# The student gets only quantities that exist on the real machine: joint
# encoders, previous commands, and cab IMU.  It never gets the privileged
# bucket, pit, truck, grain, load, or phase channels.
STUDENT_PROPRIO_INDICES = (
    0,
    1,
    2,
    3,  # joint position
    4,
    5,
    6,
    7,  # joint velocity
    31,
    32,
    33,
    34,  # previous executed action
    39,
    40,
    41,  # cab linear acceleration
    42,
    43,
    44,  # cab angular velocity
)
STUDENT_PROPRIO_NAMES = (
    "joint_pos_swing",
    "joint_pos_boom",
    "joint_pos_stick",
    "joint_pos_bucket",
    "joint_vel_swing",
    "joint_vel_boom",
    "joint_vel_stick",
    "joint_vel_bucket",
    "previous_action_swing",
    "previous_action_boom",
    "previous_action_stick",
    "previous_action_bucket",
    "imu_linear_accel_x",
    "imu_linear_accel_y",
    "imu_linear_accel_z",
    "imu_angular_vel_x",
    "imu_angular_vel_y",
    "imu_angular_vel_z",
)


def episode_length_s(horizon_s: float) -> float:
    """Environment episode length that lets a full horizon run without a reset."""

    horizon = float(horizon_s)
    if not math.isfinite(horizon) or horizon <= 0.0:
        raise ValueError(f"horizon_s must be finite and positive; got {horizon_s!r}")
    return horizon + EPISODE_LENGTH_MARGIN_S


def student_proprio_from_teacher_obs(values: np.ndarray) -> np.ndarray:
    """Select the non-privileged 18-D proprioceptive observation.

    Pass the physical-frame 50-D environment observation for student inputs.
    The same selector can be used on canonical observations for diagnostics,
    but collection deliberately uses physical values for deployment.
    """

    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 0 or array.shape[-1] != TEACHER_OBS_DIM:
        raise ValueError(
            f"teacher observations need trailing dimension {TEACHER_OBS_DIM}; "
            f"got {array.shape}"
        )
    return np.ascontiguousarray(array[..., list(STUDENT_PROPRIO_INDICES)])


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Hash a checkpoint without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(int(chunk_size)):
            digest.update(chunk)
    return digest.hexdigest()


def sensor_contract(
    *,
    rgb_width: int = RGB_WIDTH,
    rgb_height: int = RGB_HEIGHT,
    lidar_channels: int = LIDAR_CHANNELS,
    lidar_azimuth_bins: int = LIDAR_AZIMUTH_BINS,
) -> dict[str, Any]:
    """Serializable real-machine-oriented sensor contract."""

    return {
        "rgb_shape_hwc": [int(rgb_height), int(rgb_width), 3],
        "rgb_dtype": "uint8",
        "rgb_streams": {
            "rgb": "front_rgbd_camera",
            "rgb_left": "cab_left_rgb_camera",
            "rgb_right": "cab_right_rgb_camera",
        },
        "rgb_synchronization": "same_policy_step",
        "depth_shape_chw": [2, int(rgb_height), int(rgb_width)],
        "depth_channels": ["range_normalized", "validity"],
        "depth_max_m": float(DEPTH_MAX_M),
        "lidar_shape_chw": [2, int(lidar_channels), int(lidar_azimuth_bins)],
        "lidar_channels": ["range_normalized", "validity"],
        "lidar_max_m": float(LIDAR_MAX_M),
        "policy_hz": int(POLICY_HZ),
        "coordinate_frame": "physical_cab_sensor_frame",
    }
