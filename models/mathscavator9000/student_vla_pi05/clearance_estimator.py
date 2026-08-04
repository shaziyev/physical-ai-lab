"""Deployable bucket-to-bed-rim clearance estimation.

The estimator intentionally avoids ``raw_env.states`` and the privileged
50-dimensional teacher observation:

* bucket-low height comes from encoder-driven robot forward kinematics; and
* the local ground plane comes from the calibrated cab LiDAR point cloud.

The current task does not randomize bed elevation, so the configured truck rim
height above the local ground plane is a calibrated machine/task parameter.
The same interface can later replace that constant with a detected truck-rim
plane without changing the VLA observation contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from isaaclab.utils.math import quat_apply

from robots.mathscavator9000.constants import BED_RIM_Z, BUCKET_LOCAL_CORNERS
from robots.mathscavator9000.sensors import LIDAR_MAX_M, lidar_origin

CLEARANCE_SCALE_M = 4.0
GROUND_HISTOGRAM_BIN_M = 0.02
GROUND_Z_MIN_RELATIVE_M = -15.0
GROUND_Z_MAX_RELATIVE_M = -0.25


def _tensor(value) -> torch.Tensor:
    if hasattr(value, "torch"):
        tensor = value.torch
        return tensor() if callable(tensor) else tensor
    return torch.as_tensor(value)


@dataclass(frozen=True)
class ClearanceEstimate:
    clearance_m: np.ndarray
    bucket_low_z_w_m: np.ndarray
    bed_rim_z_w_m: np.ndarray
    ground_z_w_m: np.ndarray
    ground_confidence: np.ndarray


def _bucket_low_z_from_fk(raw_env) -> np.ndarray:
    """Return bucket-low world Z from articulation FK, not task state."""

    body_pos = _tensor(raw_env._robot.data.body_pos_w)[:, raw_env._bucket_id, :]
    body_quat = _tensor(raw_env._robot.data.body_quat_w)[:, raw_env._bucket_id, :]
    corners = torch.as_tensor(
        BUCKET_LOCAL_CORNERS,
        device=body_pos.device,
        dtype=body_pos.dtype,
    )
    expanded = corners[None, :, :].expand(body_pos.shape[0], -1, -1)
    quaternions = body_quat[:, None, :].expand(
        -1,
        expanded.shape[1],
        -1,
    )
    world = body_pos[:, None, :] + quat_apply(
        quaternions.reshape(-1, 4),
        expanded.reshape(-1, 3),
    ).reshape_as(expanded)
    return world[:, :, 2].amin(dim=1).detach().cpu().numpy().astype(np.float32)


def _ground_from_lidar(raw_env) -> tuple[np.ndarray, np.ndarray]:
    """Estimate local ground Z from the dominant horizontal LiDAR return."""

    lidar = raw_env.scene.sensors["cab_lidar"]
    hits_w = _tensor(lidar.data.ray_hits_w)
    origin_w, _ = lidar_origin(raw_env)
    ranges = torch.linalg.vector_norm(hits_w - origin_w[:, None, :], dim=-1)
    relative_z = hits_w[:, :, 2] - origin_w[:, None, 2]
    valid = (
        torch.isfinite(relative_z)
        & torch.isfinite(ranges)
        & (ranges > 0.0)
        & (ranges <= float(LIDAR_MAX_M))
    )

    relative_z_np = relative_z.detach().cpu().numpy()
    valid_np = valid.detach().cpu().numpy()
    origin_z_np = origin_w[:, 2].detach().cpu().numpy()
    edges = np.arange(
        GROUND_Z_MIN_RELATIVE_M,
        GROUND_Z_MAX_RELATIVE_M + GROUND_HISTOGRAM_BIN_M,
        GROUND_HISTOGRAM_BIN_M,
        dtype=np.float32,
    )
    ground_z = np.full(origin_z_np.shape, np.nan, dtype=np.float32)
    confidence = np.zeros(origin_z_np.shape, dtype=np.float32)

    for index in range(relative_z_np.shape[0]):
        values = relative_z_np[index][valid_np[index]]
        values = values[
            (values >= GROUND_Z_MIN_RELATIVE_M)
            & (values <= GROUND_Z_MAX_RELATIVE_M)
        ]
        if values.size == 0:
            continue
        histogram, _ = np.histogram(values, edges)
        peak = int(np.argmax(histogram))
        lo = float(edges[peak])
        hi = float(edges[peak + 1])
        inlier = values[(values >= lo) & (values < hi)]
        relative_ground = float(np.median(inlier))
        ground_z[index] = float(origin_z_np[index]) + relative_ground
        confidence[index] = float(inlier.size) / float(values.size)
    return ground_z, confidence


def estimate_clearance(raw_env) -> ClearanceEstimate:
    """Estimate bucket-low clearance above the calibrated truck-bed rim."""

    bucket_low_z = _bucket_low_z_from_fk(raw_env)
    ground_z, confidence = _ground_from_lidar(raw_env)
    bed_rim_z = ground_z + float(BED_RIM_Z)
    clearance = bucket_low_z - bed_rim_z
    return ClearanceEstimate(
        clearance_m=clearance.astype(np.float32),
        bucket_low_z_w_m=bucket_low_z.astype(np.float32),
        bed_rim_z_w_m=bed_rim_z.astype(np.float32),
        ground_z_w_m=ground_z.astype(np.float32),
        ground_confidence=confidence.astype(np.float32),
    )


def normalized_clearance(clearance_m: np.ndarray | float) -> np.ndarray:
    """Scale clearance for the VLA source-state contract."""

    values = np.asarray(clearance_m, dtype=np.float32)
    return np.clip(values / CLEARANCE_SCALE_M, -2.0, 2.0).astype(np.float32)


def append_clearance_state(
    proprio: np.ndarray,
    clearance_m: np.ndarray | float,
) -> np.ndarray:
    """Append one normalized deployable clearance scalar to 18-D proprio."""

    base = np.asarray(proprio, dtype=np.float32)
    clearance = normalized_clearance(clearance_m)
    if base.ndim == 1:
        return np.concatenate((base, np.asarray([clearance], dtype=np.float32)))
    if clearance.shape != base.shape[:-1]:
        raise ValueError(
            f"clearance shape must match proprio prefix {base.shape[:-1]}; "
            f"got {clearance.shape}"
        )
    return np.concatenate((base, clearance[..., None]), axis=-1)
