"""Left/right symmetry transforms for the privileged excavator policy.

The physical task is reflected across the world Y-Z plane when the truck moves
between the left and right sides of the excavator.  Policies are trained in a
canonical left-side frame:

* left-side samples pass through unchanged;
* right-side observations and labels are reflected into the left-side frame;
* canonical policy actions are reflected back before execution on the right.

Every transform is an involution.  This is important both for testing and for
keeping offline dataset conversion and online inference on one contract.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .constants import OBS_DIM

CANONICAL_TRUCK_SIDE = "left"
SIDE_CANONICALIZATION_VERSION = 1
SIDE_CANONICALIZATION_MODE = "reflect_world_x_right_to_left"

# Observation channels that change sign under x -> -x.
#
#  0  swing position                 31  previous executed swing action
#  4  swing velocity                 39  cab-frame linear acceleration x
#  8  bucket position x              43  cab-frame angular velocity y
# 11  bucket velocity x              44  cab-frame angular velocity z
# 18  pit delta x                    45  swing target error
# 21  dump delta x
#
# Angular velocity is an axial vector, so a reflection through the Y-Z plane
# maps (wx, wy, wz) -> (wx, -wy, -wz).  The cab normally has only wz, but wy is
# included to make the transform complete.
OBSERVATION_SIGN_FLIP_INDICES = (0, 4, 8, 11, 18, 21, 31, 39, 43, 44, 45)
ACTION_SIGN_FLIP_INDICES = (0,)
JOINT_SIGN_FLIP_INDICES = (0,)
BUCKET_POSITION_SIGN_FLIP_INDICES = (0,)
IMU_LINEAR_ACCEL_SIGN_FLIP_INDICES = (0,)
IMU_ANGULAR_VELOCITY_SIGN_FLIP_INDICES = (1, 2)
JOINT_EFFORT_SIGN_FLIP_INDICES = (0,)


def validate_truck_side(side: str) -> str:
    """Return a normalized physical side or raise a useful error."""

    normalized = str(side).strip().lower()
    if normalized not in {"left", "right"}:
        raise ValueError(f"truck side must be 'left' or 'right'; got {side!r}")
    return normalized


def needs_reflection(side: str, canonical_side: str = CANONICAL_TRUCK_SIDE) -> bool:
    """Whether ``side`` must be reflected to reach ``canonical_side``."""

    return validate_truck_side(side) != validate_truck_side(canonical_side)


def _flip_last_axis(values: np.ndarray, width: int, indices: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 0 or array.shape[-1] != int(width):
        raise ValueError(f"expected trailing dimension {width}; got shape {array.shape}")
    result = array.copy()
    result[..., list(indices)] *= -1
    return result


def reflect_observations(values: np.ndarray) -> np.ndarray:
    """Reflect one observation or a batch of observations across world X."""

    return _flip_last_axis(values, OBS_DIM, OBSERVATION_SIGN_FLIP_INDICES)


def canonicalize_observations(
    values: np.ndarray,
    side: str,
    canonical_side: str = CANONICAL_TRUCK_SIDE,
) -> np.ndarray:
    """Map physical observations into the configured canonical-side frame."""

    array = np.asarray(values)
    return reflect_observations(array) if needs_reflection(side, canonical_side) else array.copy()


def reflect_actions(values: np.ndarray) -> np.ndarray:
    """Reflect normalized joint-rate actions across world X."""

    return _flip_last_axis(values, 4, ACTION_SIGN_FLIP_INDICES)


def canonicalize_actions(
    values: np.ndarray,
    side: str,
    canonical_side: str = CANONICAL_TRUCK_SIDE,
) -> np.ndarray:
    """Map physical actions into the canonical-side frame."""

    array = np.asarray(values)
    return reflect_actions(array) if needs_reflection(side, canonical_side) else array.copy()


def physicalize_actions(
    values: np.ndarray,
    side: str,
    canonical_side: str = CANONICAL_TRUCK_SIDE,
) -> np.ndarray:
    """Map canonical policy actions back to the physical scene.

    Reflection is self-inverse, so this intentionally shares the exact
    operation used by :func:`canonicalize_actions`.
    """

    return canonicalize_actions(values, side, canonical_side)


def canonicalize_joint_values(
    values: np.ndarray,
    side: str,
    canonical_side: str = CANONICAL_TRUCK_SIDE,
) -> np.ndarray:
    array = np.asarray(values)
    return (
        _flip_last_axis(array, 4, JOINT_SIGN_FLIP_INDICES)
        if needs_reflection(side, canonical_side)
        else array.copy()
    )


def canonicalize_bucket_positions(
    values: np.ndarray,
    side: str,
    canonical_side: str = CANONICAL_TRUCK_SIDE,
) -> np.ndarray:
    array = np.asarray(values)
    return (
        _flip_last_axis(array, 3, BUCKET_POSITION_SIGN_FLIP_INDICES)
        if needs_reflection(side, canonical_side)
        else array.copy()
    )


def canonicalize_imu_linear_acceleration(
    values: np.ndarray,
    side: str,
    canonical_side: str = CANONICAL_TRUCK_SIDE,
) -> np.ndarray:
    array = np.asarray(values)
    return (
        _flip_last_axis(array, 3, IMU_LINEAR_ACCEL_SIGN_FLIP_INDICES)
        if needs_reflection(side, canonical_side)
        else array.copy()
    )


def canonicalize_imu_angular_velocity(
    values: np.ndarray,
    side: str,
    canonical_side: str = CANONICAL_TRUCK_SIDE,
) -> np.ndarray:
    array = np.asarray(values)
    return (
        _flip_last_axis(array, 3, IMU_ANGULAR_VELOCITY_SIGN_FLIP_INDICES)
        if needs_reflection(side, canonical_side)
        else array.copy()
    )


def canonicalize_joint_effort(
    values: np.ndarray,
    side: str,
    canonical_side: str = CANONICAL_TRUCK_SIDE,
) -> np.ndarray:
    array = np.asarray(values)
    return (
        _flip_last_axis(array, 4, JOINT_EFFORT_SIGN_FLIP_INDICES)
        if needs_reflection(side, canonical_side)
        else array.copy()
    )


def canonicalization_metadata(canonical_side: str = CANONICAL_TRUCK_SIDE) -> dict[str, Any]:
    """Return the versioned metadata embedded in datasets and checkpoints."""

    side = validate_truck_side(canonical_side)
    return {
        "side_canonicalization_version": int(SIDE_CANONICALIZATION_VERSION),
        "side_canonicalization_mode": SIDE_CANONICALIZATION_MODE,
        "canonical_truck_side": side,
        "observation_sign_flip_indices": list(OBSERVATION_SIGN_FLIP_INDICES),
        "action_sign_flip_indices": list(ACTION_SIGN_FLIP_INDICES),
    }


def validate_canonicalization_metadata(metadata: dict[str, Any]) -> str:
    """Validate a serialized contract and return its canonical side."""

    version = int(metadata.get("side_canonicalization_version", 0))
    mode = str(metadata.get("side_canonicalization_mode", ""))
    side = validate_truck_side(str(metadata.get("canonical_truck_side", "")))
    if version != SIDE_CANONICALIZATION_VERSION:
        raise ValueError(
            f"side canonicalization v{version} is unsupported; "
            f"expected v{SIDE_CANONICALIZATION_VERSION}"
        )
    if mode != SIDE_CANONICALIZATION_MODE:
        raise ValueError(
            f"side canonicalization mode {mode!r} is unsupported; "
            f"expected {SIDE_CANONICALIZATION_MODE!r}"
        )
    if side != CANONICAL_TRUCK_SIDE:
        raise ValueError(
            f"canonical truck side {side!r} is unsupported; expected {CANONICAL_TRUCK_SIDE!r}"
        )
    return side
