"""Dependency-light phase inference for student demonstrations."""

from __future__ import annotations

import h5py
import numpy as np

from data_pipeline.mathscavator9000.contracts.subtasks import infer_cycle_phases


def infer_student_cycle_phases(group: h5py.Group) -> tuple[list[str], dict[str, int]]:
    """Infer phases from signals already stored in a student demonstration."""

    delivered_mass = np.asarray(group["delivered_mass_kg"], dtype=np.float32)
    bucket_mass = np.asarray(group["bucket_mass_kg"], dtype=np.float32)
    proprio = np.asarray(group["obs/proprio"], dtype=np.float32)
    if proprio.ndim != 2 or proprio.shape[1] < 4:
        raise ValueError(f"student proprio must be [T,>=4], got {proprio.shape}")
    if delivered_mass.shape != bucket_mass.shape or delivered_mass.shape[0] != proprio.shape[0]:
        raise ValueError(
            "student phase signals are not aligned: "
            f"delivered={delivered_mass.shape}, bucket={bucket_mass.shape}, "
            f"proprio={proprio.shape}"
        )

    # Positive retained mass is equivalent to a positive bed count when
    # locating the first delivery event. The load array is shape-only input.
    load_shape_only = np.zeros_like(delivered_mass, dtype=np.float32)
    in_bed_proxy = (delivered_mass > 0.0).astype(np.float32)
    return infer_cycle_phases(
        load_shape_only,
        in_bed_proxy,
        bucket_mass,
        proprio[:, 0],
        proprio[:, 3],
    )
