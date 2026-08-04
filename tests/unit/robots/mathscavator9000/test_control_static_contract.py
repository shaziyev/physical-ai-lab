"""Static contracts for simulator-bound control integration points."""

from __future__ import annotations

from pathlib import Path


def test_joint_target_integrator_has_contact_anti_windup(repo_root: Path) -> None:
    cfg_source = (repo_root / "robots" / "mathscavator9000" / "env_cfg.py").read_text(encoding="utf-8")
    env_source = (repo_root / "robots" / "mathscavator9000" / "env.py").read_text(encoding="utf-8")
    assert "max_target_tracking_error_rad = (0.20, 0.10, 0.10, 0.10)" in cfg_source
    assert "tracking_lo = actual - self._max_target_error" in env_source
    assert "tracking_hi = actual + self._max_target_error" in env_source
    assert "integration_start = torch.where(reversing, actual, self._cmd_target)" in env_source
    assert "requested_delta = self.actions * self._max_joint_rate * float(self.physics_dt)" in env_source
    assert "action_mode = ACTION_MODE_RATE" in cfg_source
    assert "max_joint_rate_rad_s = tuple(float(value) for value in MAX_JOINT_RATE_RAD_S)" in cfg_source
