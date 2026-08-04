"""Shared Isaac Lab environment factory and EMA-inversion helpers."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

from data_pipeline.common.config_utils import parse_value, set_nested_attr
from robots.mathscavator9000.constants import ACTION_MODE_RATE, ACTION_MODE_RATE_DIRECT, ACTION_MODES


def build_env_cfg(
    task_cfg: dict[str, Any],
    task_name: str,
    num_envs: int,
    episode_length_s: float,
    seed: int,
    device: str,
    extra_overrides: dict[str, Any] | None = None,
):
    """Create a validated environment config shared by every simulation script."""
    if int(num_envs) <= 0:
        raise ValueError(f"num_envs must be positive; got {num_envs}")
    if float(episode_length_s) <= 0.0:
        raise ValueError(f"episode_length_s must be positive; got {episode_length_s}")

    env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
    for key, value in task_cfg.get("environment", {}).get("default_overrides", {}).items():
        if str(key).startswith("env."):
            set_nested_attr(env_cfg, key, parse_value(value))
    env_cfg.reset_joint_noise = 0.0
    env_cfg.terminate_on_success = False
    env_cfg.episode_length_s = float(episode_length_s)
    env_cfg.scene.num_envs = int(num_envs)
    env_cfg.seed = int(seed)
    env_cfg.sim.device = str(device)
    for key, value in (extra_overrides or {}).items():
        set_nested_attr(env_cfg, key, value)
    return env_cfg


def make_replay_env(
    task_cfg: dict[str, Any],
    task_name: str,
    num_envs: int,
    episode_length_s: float,
    seed: int,
    device: str,
    extra_overrides: dict[str, Any] | None = None,
):
    env_cfg = build_env_cfg(
        task_cfg,
        task_name,
        num_envs,
        episode_length_s,
        seed,
        device,
        extra_overrides,
    )
    return gym.make(task_name, cfg=env_cfg, render_mode=None)


def solve_action(desired_target: torch.Tensor, raw_env) -> torch.Tensor:
    """Invert one filtered target-integration step for the current env state."""
    return torch.clamp(solve_action_unclipped(desired_target, raw_env), -1.0, 1.0)


def solve_action_unclipped(desired_target: torch.Tensor, raw_env) -> torch.Tensor:
    """Return the unconstrained action needed to reach one target step."""

    alpha = min(max(float(getattr(raw_env.cfg, "action_filter_alpha", 0.0) or 0.0), 0.0), 0.99)
    scale = action_delta_per_control_step(raw_env)
    filtered_needed = (desired_target - raw_env._cmd_target) / torch.clamp(scale, min=1.0e-8)
    return (filtered_needed - alpha * raw_env.actions) / max(1.0 - alpha, 1.0e-6)


def action_delta_per_control_step(raw_env) -> torch.Tensor:
    """Return per-joint target displacement caused by a unit filtered action."""

    mode = str(getattr(raw_env.cfg, "action_mode", "")).strip().lower()
    if mode not in ACTION_MODES:
        raise ValueError(f"action_mode must be one of {ACTION_MODES}; got {mode!r}")
    if mode in {ACTION_MODE_RATE_DIRECT, ACTION_MODE_RATE}:
        rates = torch.as_tensor(
            raw_env.cfg.max_joint_rate_rad_s,
            device=raw_env.device,
            dtype=torch.float32,
        )
        return rates * float(raw_env.physics_dt) * float(raw_env.cfg.decimation)
    return torch.full(
        (4,),
        float(raw_env.cfg.action_scale) * float(raw_env.cfg.decimation),
        device=raw_env.device,
        dtype=torch.float32,
    )


def action_from_joint_rate(rate_rad_s: np.ndarray, raw_env) -> np.ndarray:
    """Map a desired joint-rate vector to normalized action coordinates."""

    rate = np.asarray(rate_rad_s, dtype=np.float32)
    if rate.shape != (4,):
        raise ValueError(f"rate_rad_s must have shape (4,); got {rate.shape}")
    scale = action_delta_per_control_step(raw_env).detach().cpu().numpy()
    desired_delta = rate * float(raw_env.step_dt)
    return np.clip(desired_delta / np.maximum(scale, 1.0e-8), -1.0, 1.0).astype(np.float32)
