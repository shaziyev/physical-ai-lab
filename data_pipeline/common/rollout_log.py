"""Shared in-memory recorder for batched Isaac Lab dataset rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _tensor(value):
    return value.torch if hasattr(value, "torch") else value


@dataclass(frozen=True)
class RolloutArrays:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    joint_targets: np.ndarray
    joint_positions: np.ndarray
    bucket_positions: np.ndarray
    loads: np.ndarray
    in_bed: np.ndarray
    collision_steps: np.ndarray
    bucket_masses_kg: np.ndarray
    delivered_masses_kg: np.ndarray
    bucket_reaction_forces_n: np.ndarray
    pressure_proxies_bar: np.ndarray
    imu_lin_acc_b: np.ndarray
    imu_ang_vel_b: np.ndarray
    joint_efforts_nm: np.ndarray


class RolloutRecorder:
    """Record the common arrays used by conversion and augmentation."""

    def __init__(self, initial_observations: dict):
        self._observations = [initial_observations["policy"].detach().cpu().numpy().copy()]
        self._actions: list[np.ndarray] = []
        self._rewards: list[np.ndarray] = []
        self._joint_targets: list[np.ndarray] = []
        self._joint_positions: list[np.ndarray] = []
        self._bucket_positions: list[np.ndarray] = []
        self._loads: list[np.ndarray] = []
        self._in_bed: list[np.ndarray] = []
        self._collision_steps: list[np.ndarray] = []
        self._bucket_masses_kg: list[np.ndarray] = []
        self._delivered_masses_kg: list[np.ndarray] = []
        self._bucket_reaction_forces_n: list[np.ndarray] = []
        self._pressure_proxies_bar: list[np.ndarray] = []
        self._imu_lin_acc_b: list[np.ndarray] = []
        self._imu_ang_vel_b: list[np.ndarray] = []
        self._joint_efforts_nm: list[np.ndarray] = []

    def append(self, observations: dict, rewards, actions, raw_env) -> None:
        self._observations.append(observations["policy"].detach().cpu().numpy().copy())
        self._actions.append(actions.detach().cpu().numpy().copy())
        self._rewards.append(rewards.detach().cpu().numpy().copy().astype(np.float32))
        self._joint_targets.append(raw_env._cmd_target.detach().cpu().numpy().copy())
        joint_positions = _tensor(raw_env._robot.data.joint_pos)[:, raw_env._joint_idx]
        self._joint_positions.append(joint_positions.detach().cpu().numpy().copy())
        self._bucket_positions.append(np.stack([state.bucket_pos for state in raw_env.states]).copy())
        self._loads.append(np.asarray([state.load for state in raw_env.states], dtype=np.int64))
        self._in_bed.append(np.asarray([state.in_bed for state in raw_env.states], dtype=np.int64))
        self._collision_steps.append(np.asarray([state.collision_steps for state in raw_env.states], dtype=np.int64))
        self._bucket_masses_kg.append(
            np.asarray([getattr(state, "bucket_mass_kg", 0.0) for state in raw_env.states], dtype=np.float32)
        )
        self._delivered_masses_kg.append(
            np.asarray([getattr(state, "delivered_mass_kg", 0.0) for state in raw_env.states], dtype=np.float32)
        )
        self._bucket_reaction_forces_n.append(
            np.asarray([getattr(state, "bucket_reaction_force_n", 0.0) for state in raw_env.states], dtype=np.float32)
        )
        self._pressure_proxies_bar.append(
            np.stack(
                [
                    np.asarray(getattr(state, "pressure_proxy_bar", np.zeros(3)), dtype=np.float32)
                    for state in raw_env.states
                ]
            )
        )
        self._imu_lin_acc_b.append(
            np.stack(
                [np.asarray(getattr(state, "imu_lin_acc_b", np.zeros(3)), dtype=np.float32) for state in raw_env.states]
            )
        )
        self._imu_ang_vel_b.append(
            np.stack(
                [np.asarray(getattr(state, "imu_ang_vel_b", np.zeros(3)), dtype=np.float32) for state in raw_env.states]
            )
        )
        applied_torque = getattr(raw_env._robot.data, "applied_torque", None)
        if applied_torque is None:
            effort = np.zeros((len(raw_env.states), 4), dtype=np.float32)
        else:
            effort = _tensor(applied_torque)[:, raw_env._joint_idx].detach().cpu().numpy().copy().astype(np.float32)
        self._joint_efforts_nm.append(effort)

    def stack(self) -> RolloutArrays:
        if not self._actions:
            raise ValueError("Cannot stack an empty rollout")
        return RolloutArrays(
            observations=np.stack(self._observations, axis=0),
            actions=np.stack(self._actions, axis=0),
            rewards=np.stack(self._rewards, axis=0),
            joint_targets=np.stack(self._joint_targets, axis=0),
            joint_positions=np.stack(self._joint_positions, axis=0),
            bucket_positions=np.stack(self._bucket_positions, axis=0),
            loads=np.stack(self._loads, axis=0),
            in_bed=np.stack(self._in_bed, axis=0),
            collision_steps=np.stack(self._collision_steps, axis=0),
            bucket_masses_kg=np.stack(self._bucket_masses_kg, axis=0),
            delivered_masses_kg=np.stack(self._delivered_masses_kg, axis=0),
            bucket_reaction_forces_n=np.stack(self._bucket_reaction_forces_n, axis=0),
            pressure_proxies_bar=np.stack(self._pressure_proxies_bar, axis=0),
            imu_lin_acc_b=np.stack(self._imu_lin_acc_b, axis=0),
            imu_ang_vel_b=np.stack(self._imu_ang_vel_b, axis=0),
            joint_efforts_nm=np.stack(self._joint_efforts_nm, axis=0),
        )
