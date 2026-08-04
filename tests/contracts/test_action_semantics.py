from __future__ import annotations

import unittest

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="action semantics use Torch tensors")
pytestmark = pytest.mark.requires_torch

from data_pipeline.mathscavator9000.replay.replay_common import (
    action_delta_per_control_step,
    action_from_joint_rate,
    solve_action,
)
from robots.mathscavator9000.constants import (
    ACTION_SCHEMA_VERSION,
    LEGACY_ACTION_SCHEMA_VERSION,
    RAW_RATE_ACTION_SCHEMA_VERSION,
    action_schema_version,
)


class _Cfg:
    action_mode = "rate"
    max_joint_rate_rad_s = (1.30, 1.10, 1.10, 1.10)
    action_scale = 0.102
    action_filter_alpha = 0.0
    decimation = 6


class _Env:
    cfg = _Cfg()
    device = "cpu"
    physics_dt = 1.0 / 60.0
    step_dt = 0.1
    actions = torch.zeros((1, 4), dtype=torch.float32)
    _cmd_target = torch.zeros((1, 4), dtype=torch.float32)


class ActionSemanticsTests(unittest.TestCase):
    def test_rate_mode_is_decimation_independent_velocity_control(self):
        env = _Env()
        scale = action_delta_per_control_step(env)
        np.testing.assert_allclose(scale.numpy(), (0.13, 0.11, 0.11, 0.11), atol=1.0e-7)
        action = action_from_joint_rate(np.asarray([0.65, 0.55, -0.55, 1.10], dtype=np.float32), env)
        np.testing.assert_allclose(action, (0.5, 0.5, -0.5, 1.0), atol=1.0e-6)

    def test_solver_uses_per_joint_rate_scale(self):
        env = _Env()
        desired = torch.tensor([[0.065, 0.055, -0.055, 0.110]], dtype=torch.float32)
        np.testing.assert_allclose(solve_action(desired, env).numpy(), ((0.5, 0.5, -0.5, 1.0),), atol=1.0e-6)

    def test_legacy_mode_retains_old_delta_gain(self):
        env = _Env()
        env.cfg = _Cfg()
        env.cfg.action_mode = "legacy_delta"
        np.testing.assert_allclose(
            action_delta_per_control_step(env).numpy(),
            np.full(4, 0.612, dtype=np.float32),
            atol=1.0e-7,
        )
        self.assertEqual(action_schema_version("legacy_delta"), LEGACY_ACTION_SCHEMA_VERSION)
        self.assertEqual(action_schema_version("rate"), RAW_RATE_ACTION_SCHEMA_VERSION)
        self.assertEqual(action_schema_version("rate_direct"), ACTION_SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main()
