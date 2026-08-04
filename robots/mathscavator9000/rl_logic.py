"""Observation construction and per-environment metric state."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import (
    BUCKET_ANGLE_RANGE,
    DUMP_POINT,
    JOINT_LOWER,
    JOINT_UPPER,
    OBS_DIM,
    PIT_CENTER,
)


@dataclass
class EnvState:
    joint_pos: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    joint_vel: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    bucket_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    bucket_low: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    bucket_vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    filtered_action: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    load: int = 0
    in_bed: int = 0
    peak_load: int = 0
    peak_bed: int = 0
    prev_peak_load: int = 0
    prev_peak_bed: int = 0
    high_heap: int = 0
    path_length: float = 0.0
    step_index: int = 0
    collision_steps: int = 0
    truck_collision: bool = False
    truck_contact_force_n: float = 0.0
    truck_signed_distance_m: float = 0.0
    in_material: bool = False
    over_bed: bool = False
    bucket_mass_kg: float = 0.0
    delivered_mass_kg: float = 0.0
    bucket_reaction_force_n: float = 0.0
    cylinder_load_proxy: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    pressure_proxy_bar: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    imu_lin_acc_b: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    imu_ang_vel_b: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))

    def reset_episode(self) -> None:
        self.bucket_vel[:] = 0.0
        self.filtered_action[:] = 0.0
        self.peak_load = int(self.load)
        self.peak_bed = int(self.in_bed)
        self.prev_peak_load = self.peak_load
        self.prev_peak_bed = self.peak_bed
        self.high_heap = 0
        self.path_length = 0.0
        self.step_index = 0
        self.collision_steps = 0
        self.truck_collision = False
        self.truck_contact_force_n = 0.0
        self.truck_signed_distance_m = 0.0
        self.in_material = False
        self.over_bed = False
        self.bucket_mass_kg = 0.0
        self.delivered_mass_kg = 0.0
        self.bucket_reaction_force_n = 0.0
        self.cylinder_load_proxy[:] = 0.0
        self.pressure_proxy_bar[:] = 0.0
        self.imu_lin_acc_b[:] = 0.0
        self.imu_ang_vel_b[:] = 0.0


def build_observations(
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    bucket_pos: np.ndarray,
    bucket_vel: np.ndarray,
    bucket_low_z: np.ndarray,
    filtered_action: np.ndarray,
    truck_collision: np.ndarray,
    in_material: np.ndarray,
    over_bed: np.ndarray,
    path_length: np.ndarray,
    step_index: np.ndarray,
    cylinder_load_proxy: np.ndarray,
    bucket_mass_kg: np.ndarray,
    delivered_mass_kg: np.ndarray,
    bucket_reaction_force_n: np.ndarray,
    imu_lin_acc_b: np.ndarray,
    imu_ang_vel_b: np.ndarray,
    normalized_target_error: np.ndarray,
    truck_signed_distance_m: np.ndarray,
    episode_steps: float,
    bucket_mass_ref_kg: float,
    bucket_force_ref_n: float,
    pit_center: np.ndarray | None = None,
    dump_point: np.ndarray | None = None,
) -> np.ndarray:
    n = int(joint_pos.shape[0])
    pit_center = (
        np.broadcast_to(PIT_CENTER[None, :], (n, 3))
        if pit_center is None
        else np.broadcast_to(np.asarray(pit_center, dtype=np.float32), (n, 3))
    )
    dump_point = (
        np.broadcast_to(DUMP_POINT[None, :], (n, 3))
        if dump_point is None
        else np.broadcast_to(np.asarray(dump_point, dtype=np.float32), (n, 3))
    )
    obs = np.empty((n, OBS_DIM), dtype=np.float32)
    obs[:, 0:4] = 2.0 * (joint_pos - JOINT_LOWER) / np.maximum(JOINT_UPPER - JOINT_LOWER, 1.0e-6) - 1.0
    obs[:, 4:8] = np.clip(joint_vel / 2.0, -5.0, 5.0)
    obs[:, 8:11] = bucket_pos / np.array([10.0, 10.0, 8.0], dtype=np.float32)
    obs[:, 11:14] = np.clip(bucket_vel / 5.0, -5.0, 5.0)
    obs[:, 14] = bucket_low_z / 5.0
    obs[:, 15] = np.clip(-joint_pos[:, 3] / BUCKET_ANGLE_RANGE, 0.0, 1.0)
    mass_ref = max(float(bucket_mass_ref_kg), 1.0)
    obs[:, 16] = np.clip(bucket_mass_kg / mass_ref, 0.0, 5.0)
    obs[:, 17] = np.clip(delivered_mass_kg / mass_ref, 0.0, 5.0)
    obs[:, 18:21] = (pit_center - bucket_pos) / np.array([8.0, 8.0, 5.0], dtype=np.float32)
    rel_dump = dump_point - bucket_pos
    obs[:, 21:24] = rel_dump / np.array([10.0, 10.0, 8.0], dtype=np.float32)
    obs[:, 24] = np.linalg.norm(rel_dump, axis=1) / 12.0
    obs[:, 25] = np.linalg.norm(bucket_pos[:, :2] - pit_center[:, :2], axis=1) / 5.0
    obs[:, 26] = truck_collision
    obs[:, 27] = in_material
    obs[:, 28] = over_bed
    obs[:, 29] = np.minimum(path_length / 30.0, 5.0)
    obs[:, 30] = step_index.astype(np.float32) / max(float(episode_steps), 1.0)
    obs[:, 31:35] = np.clip(filtered_action, -1.0, 1.0)
    obs[:, 35:38] = np.clip(cylinder_load_proxy, -1.0, 1.0)
    obs[:, 38] = np.clip(bucket_reaction_force_n / max(float(bucket_force_ref_n), 1.0), 0.0, 5.0)
    # A real accelerometer reports proper acceleration: approximately +1 g at
    # rest. Angular velocity is normalized by a conservative 2 rad/s cab rate.
    obs[:, 39:42] = np.clip(imu_lin_acc_b / 9.80665, -5.0, 5.0)
    obs[:, 42:45] = np.clip(imu_ang_vel_b / 2.0, -5.0, 5.0)
    obs[:, 45:49] = np.clip(normalized_target_error, -1.0, 1.0)
    obs[:, 49] = np.clip(truck_signed_distance_m / 2.0, -1.0, 5.0)
    return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
