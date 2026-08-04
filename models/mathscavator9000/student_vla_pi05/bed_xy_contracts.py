"""Contracts and QA helpers for the 21-D bed-X/Y VLA state."""

from __future__ import annotations

import numpy as np

from models.mathscavator9000.student_vla_pi05.clearance_contracts import (
    PROPRIO_NAMES as CLEARANCE_PROPRIO_NAMES,
)

BED_XY_SCALE_M = 10.0
STATE_DIM = 21
BED_XY_FEATURE_NAMES = (
    "estimated_bed_center_minus_bucket_x_div_10m",
    "estimated_bed_center_minus_bucket_y_div_10m",
)
PROPRIO_NAMES = (*CLEARANCE_PROPRIO_NAMES, *BED_XY_FEATURE_NAMES)


def append_bed_xy_state(
    clearance_state: np.ndarray,
    error_xy_m: np.ndarray,
) -> np.ndarray:
    state = np.asarray(clearance_state, np.float32)
    error = np.clip(
        np.asarray(error_xy_m, np.float32) / BED_XY_SCALE_M,
        -2.0,
        2.0,
    ).astype(np.float32)
    if state.shape[-1] != 19:
        raise ValueError(
            f"expected 19-D clearance state, got {state.shape}"
        )
    if error.shape != (*state.shape[:-1], 2):
        raise ValueError(
            f"bed X/Y shape must be {(*state.shape[:-1], 2)}, "
            f"got {error.shape}"
        )
    return np.concatenate((state, error), axis=-1)


__all__ = [
    "BED_XY_SCALE_M",
    "BED_XY_FEATURE_NAMES",
    "PROPRIO_NAMES",
    "STATE_DIM",
    "append_bed_xy_state",
]
