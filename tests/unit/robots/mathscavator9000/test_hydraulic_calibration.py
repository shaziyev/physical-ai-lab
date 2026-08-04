"""Regression tests for the stock-bucket MathWorks hydraulic calibration."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="hydraulic calibration uses Torch tensors")
pytestmark = pytest.mark.requires_torch

from robots.mathscavator9000.hydraulics import (  # noqa: E402
    BUCKET_NOMINAL_PAYLOAD_KG,
    BUCKET_RATED_VOLUME_M3,
    CYLINDER_PRESSURE_LIMIT_BAR,
    EMPTY_BUCKET_MASS_KG,
    JOINT_EFFORT_LIMIT_NM,
    JOINT_VELOCITY_LIMIT_RAD_S,
    MATERIAL_DENSITY_KG_M3,
    cylinder_moment_arms,
    cylinder_pressure_bar,
    hydraulic_effort_bounds,
    hydraulic_velocity_bounds,
)


def test_stock_bucket_reference_values() -> None:
    assert BUCKET_RATED_VOLUME_M3 == 2.0
    assert MATERIAL_DENSITY_KG_M3 == 2_500.0
    assert BUCKET_NOMINAL_PAYLOAD_KG == 5_000.0
    assert EMPTY_BUCKET_MASS_KG == pytest.approx(5_119.51057768466)
    assert CYLINDER_PRESSURE_LIMIT_BAR == (350.0, 400.0, 400.0)


def test_zero_pose_moment_arms_match_pin_geometry() -> None:
    arms = cylinder_moment_arms(torch.zeros((1, 3), dtype=torch.float64))[0]
    torch.testing.assert_close(
        arms,
        torch.tensor((0.9276987658, 1.0395092913, 0.6288847729), dtype=torch.float64),
        atol=2.0e-5,
        rtol=2.0e-5,
    )


def test_directional_pressure_conversion_and_limits() -> None:
    joint_pos = torch.zeros((1, 4), dtype=torch.float64)
    negative_effort, positive_effort = hydraulic_effort_bounds(joint_pos)
    half_pressure = cylinder_pressure_bar(0.5 * positive_effort[:, 1:], joint_pos[:, 1:])
    torch.testing.assert_close(half_pressure, torch.tensor([[175.0, 200.0, 200.0]], dtype=torch.float64))
    static_limit = torch.tensor(JOINT_EFFORT_LIMIT_NM, dtype=torch.float64)
    assert torch.all(negative_effort <= static_limit * 1.001)
    assert torch.all(positive_effort <= static_limit * 1.001)


def test_flow_envelope_stays_inside_physx_guards() -> None:
    joint_pos = torch.tensor(
        [[0.0, -0.559, -0.818, -2.269], [0.0, 0.0, 0.0, 0.0], [0.0, 1.242, 1.082, -1.0]],
        dtype=torch.float64,
    )
    negative_velocity, positive_velocity = hydraulic_velocity_bounds(joint_pos)
    static_limit = torch.tensor(JOINT_VELOCITY_LIMIT_RAD_S, dtype=torch.float64)
    assert torch.all(torch.isfinite(negative_velocity))
    assert torch.all(torch.isfinite(positive_velocity))
    assert torch.all(negative_velocity <= static_limit * 1.001)
    assert torch.all(positive_velocity <= static_limit * 1.001)


def test_environment_keeps_hydraulic_enforcement_optional(repo_root: Path) -> None:
    env_source = (repo_root / "robots" / "mathscavator9000" / "env.py").read_text(encoding="utf-8")
    cfg_source = (repo_root / "robots" / "mathscavator9000" / "env_cfg.py").read_text(encoding="utf-8")
    assert "hydraulic_velocity_bounds(actual)" in env_source
    assert "hydraulic_effort_bounds(actual)" in env_source
    assert "if bool(self.cfg.enforce_hydraulic_limits):" in env_source
    assert "cylinder_pressure_bar(applied_torque[:, 1:4], joint_pos[:, 1:4])" in env_source
    assert "grain_density = MATERIAL_DENSITY_KG_M3" in cfg_source
    assert "bucket_mass_ref_kg = BUCKET_NOMINAL_PAYLOAD_KG" in cfg_source
    assert "enforce_hydraulic_limits = False" in cfg_source
    assert "stiffness=5.0e7" in cfg_source
    assert "damping=5.0e6" in cfg_source
    assert "effort_limit_sim=5.0e6" in cfg_source
