"""Dependency-light checks for the privileged observation vector."""

from __future__ import annotations

import numpy as np
import pytest

from robots.mathscavator9000.constants import OBS_DIM
from robots.mathscavator9000.rl_logic import build_observations


def _observation(**signals) -> np.ndarray:
    defaults = {
        "cylinder_load_proxy": np.array([[0.25, -0.50, 1.50]], dtype=np.float32),
        "bucket_mass_kg": np.array([5_000.0], dtype=np.float32),
        "delivered_mass_kg": np.array([2_000.0], dtype=np.float32),
        "bucket_reaction_force_n": np.array([250_000.0], dtype=np.float32),
        "imu_lin_acc_b": np.array([[0.0, 0.0, 9.80665]], dtype=np.float32),
        "imu_ang_vel_b": np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        "normalized_target_error": np.array([[0.10, -0.20, 0.30, -0.40]], dtype=np.float32),
        "truck_signed_distance_m": np.array([0.50], dtype=np.float32),
    }
    defaults.update(signals)
    return build_observations(
        joint_pos=np.zeros((1, 4), dtype=np.float32),
        joint_vel=np.zeros((1, 4), dtype=np.float32),
        bucket_pos=np.zeros((1, 3), dtype=np.float32),
        bucket_vel=np.zeros((1, 3), dtype=np.float32),
        bucket_low_z=np.zeros(1, dtype=np.float32),
        filtered_action=np.array([[0.10, -0.20, 0.30, -0.40]], dtype=np.float32),
        truck_collision=np.zeros(1, dtype=np.float32),
        in_material=np.zeros(1, dtype=np.float32),
        over_bed=np.zeros(1, dtype=np.float32),
        path_length=np.zeros(1, dtype=np.float32),
        step_index=np.zeros(1, dtype=np.float32),
        episode_steps=100.0,
        bucket_mass_ref_kg=20_000.0,
        bucket_force_ref_n=1_000_000.0,
        **defaults,
    )


def test_mass_actuator_and_imu_signals_are_normalized() -> None:
    obs = _observation()
    assert obs.shape == (1, OBS_DIM)
    assert float(obs[0, 16]) == pytest.approx(0.25)
    assert float(obs[0, 17]) == pytest.approx(0.10)
    np.testing.assert_allclose(obs[0, 31:35], (0.10, -0.20, 0.30, -0.40))
    np.testing.assert_allclose(obs[0, 35:38], (0.25, -0.50, 1.0))
    assert float(obs[0, 38]) == pytest.approx(0.25)
    np.testing.assert_allclose(obs[0, 39:42], (0.0, 0.0, 1.0), atol=1.0e-6)
    np.testing.assert_allclose(obs[0, 42:45], (0.0, 0.0, 0.5), atol=1.0e-6)
    np.testing.assert_allclose(obs[0, 45:49], (0.10, -0.20, 0.30, -0.40))
    assert float(obs[0, 49]) == pytest.approx(0.25)
