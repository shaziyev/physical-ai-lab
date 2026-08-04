"""Pure trajectory-segmentation and stitching utilities."""

from __future__ import annotations

import numpy as np

from robots.mathscavator9000.constants import FOLD, JOINT_LOWER, JOINT_UPPER


def split_joint_targets(
    joint_targets: np.ndarray,
    dig_end: int,
    dump_end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split targets using inclusive dig and dump end indexes."""
    total = int(joint_targets.shape[0])
    if not 0 <= int(dig_end) < int(dump_end) < total:
        raise ValueError(f"Expected 0 <= dig_end < dump_end < {total}; got dig_end={dig_end}, dump_end={dump_end}")
    dig_stop = int(dig_end) + 1
    dump_stop = int(dump_end) + 1
    return (
        joint_targets[:dig_stop].copy(),
        joint_targets[dig_stop:dump_stop].copy(),
        joint_targets[dump_stop:].copy(),
    )


def build_plan(segments: list[np.ndarray], start: np.ndarray, max_step: float | np.ndarray) -> np.ndarray:
    """Join trajectory segments with bounded, non-duplicated interpolation."""
    step_limit = np.asarray(max_step, dtype=np.float32)
    if step_limit.ndim == 0:
        step_limit = np.full(4, float(step_limit), dtype=np.float32)
    if step_limit.shape != (4,) or not np.all(np.isfinite(step_limit)) or np.any(step_limit <= 0.0):
        raise ValueError(f"max_step must be a positive scalar or shape-(4,) vector; got {max_step}")

    pieces: list[np.ndarray] = []
    current = np.asarray(start, dtype=np.float32)
    for segment in segments:
        segment = np.asarray(segment, dtype=np.float32)
        if segment.shape[0] == 0:
            continue
        normalized_gap = float(np.max(np.abs(segment[0] - current) / step_limit))
        interpolation_steps = int(np.clip(np.ceil(normalized_gap), 3, 60))
        # Exclude alpha=1 because segment[0] is appended immediately afterward.
        alpha = np.linspace(0.0, 1.0, interpolation_steps + 1, dtype=np.float32)[1:-1]
        if alpha.size:
            pieces.append(current[None, :] * (1.0 - alpha[:, None]) + segment[0][None, :] * alpha[:, None])
        pieces.append(segment)
        current = segment[-1]

    if not pieces:
        return np.asarray(FOLD, dtype=np.float32)[None, :]
    return np.clip(np.concatenate(pieces, axis=0), JOINT_LOWER, JOINT_UPPER).astype(np.float32)
