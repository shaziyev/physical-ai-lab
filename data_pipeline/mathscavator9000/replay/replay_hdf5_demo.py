"""Replay one BC-ready HDF5 demonstration in the excavator environment."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
sys.path.insert(0, str(ROOT))

# Load HDF5 before Kit on Windows so its bundled DLL cannot take precedence.
import h5py  # noqa: E402
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.dataset_paths import WORK_PRIVILEGED_STATE_ROOT  # noqa: E402

DEFAULT_DATASET = WORK_PRIVILEGED_STATE_ROOT / "isaac_mimic_smoke10_50d_v3b.hdf5"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay one 10 Hz HDF5 excavator demonstration.")
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--demo", type=str, default="demo_0")
    parser.add_argument("--tail_steps", type=int, default=15)
    parser.add_argument("--speed", type=float, default=1.0, help="Wall-clock playback speed; zero is uncapped.")
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--print_every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--env_override", action="append", default=[], help="Config override as env.key=value.")
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_pipeline.common.config_utils import (  # noqa: E402
    load_task_config,
    parse_overrides,
    validate_nonnegative,
)
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    OBS_SCHEMA_VERSION,
    PLATFORM_ELEVATION,
    POLICY_HZ,
    PREVIOUS_OBS_SCHEMA_VERSION,
    action_schema_version,
)
from robots.mathscavator9000.side_canonicalization import (  # noqa: E402
    canonicalize_bucket_positions,
    canonicalize_joint_values,
    physicalize_actions,
    validate_canonicalization_metadata,
)


def _decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _load_demo(
    path: Path,
    name: str,
) -> tuple[dict[str, np.ndarray], dict[str, object], dict[str, object], int]:
    with h5py.File(path, "r") as hdf5_file:
        data = hdf5_file.get("data")
        if data is None or name not in data:
            available = sorted(data.keys()) if data is not None else []
            raise KeyError(f"Demo {name!r} not found in {path}; available={available}")
        observation_schema = int(data.attrs.get("observation_schema_version", -1))
        if observation_schema not in {PREVIOUS_OBS_SCHEMA_VERSION, OBS_SCHEMA_VERSION}:
            raise ValueError(
                f"Dataset observation schema v{observation_schema} is not supported; "
                f"expected v{PREVIOUS_OBS_SCHEMA_VERSION} or v{OBS_SCHEMA_VERSION}"
            )
        env_args = json.loads(str(_decode(data.attrs.get("env_args", "{}"))))
        group = data[name]
        arrays = {
            key: np.asarray(group[key], dtype=np.float32)
            for key in ("actions", "joint_pos", "joint_target", "bucket_pos", "delivered_mass_kg")
        }
        attrs = {str(key): _decode(value) for key, value in group.attrs.items()}
    return arrays, attrs, env_args, observation_schema


def main() -> None:
    validate_nonnegative("--tail_steps", int(args_cli.tail_steps))
    validate_nonnegative("--speed", float(args_cli.speed))
    validate_nonnegative("--max_steps", int(args_cli.max_steps))
    validate_nonnegative("--print_every", int(args_cli.print_every))
    dataset_path = Path(args_cli.dataset)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    arrays, attrs, env_args, observation_schema = _load_demo(dataset_path, str(args_cli.demo))
    actions_np = arrays["actions"]
    if actions_np.ndim != 2 or actions_np.shape[1] != 4:
        raise ValueError(f"Demo actions must have shape (N, 4); got {actions_np.shape}")

    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    overrides = parse_overrides(args_cli.env_override)
    dataset_kwargs = env_args.get("env_kwargs", {}) if isinstance(env_args, dict) else {}
    canonical_side = None
    if int(dataset_kwargs.get("side_canonicalization_version", 0)) > 0:
        canonical_side = validate_canonicalization_metadata(dataset_kwargs)
    action_mode = str(dataset_kwargs.get("action_mode", "rate"))
    overrides["env.action_mode"] = action_mode
    overrides["env.action_filter_alpha"] = float(
        dataset_kwargs.get("action_filter_alpha", 0.58 if action_mode == "rate" else 0.0)
    )
    overrides["env.episode_progress_horizon_s"] = float(
        dataset_kwargs.get(
            "episode_progress_horizon_s",
            45.0 if observation_schema == PREVIOUS_OBS_SCHEMA_VERSION else 25.0,
        )
    )
    dataset_action_schema = int(dataset_kwargs.get("action_schema_version", -1))
    expected_action_schema = action_schema_version(action_mode)
    if dataset_action_schema != expected_action_schema:
        raise ValueError(
            f"Dataset action schema v{dataset_action_schema} does not match {action_mode!r} mode "
            f"schema v{expected_action_schema}"
        )

    total_steps = len(actions_np) + int(args_cli.tail_steps)
    if int(args_cli.max_steps) > 0:
        total_steps = min(total_steps, int(args_cli.max_steps))
    horizon_s = total_steps / float(POLICY_HZ) + 2.0
    env = make_replay_env(
        task_cfg,
        task_name,
        num_envs=1,
        episode_length_s=horizon_s,
        seed=int(args_cli.seed),
        device=str(args_cli.device),
        extra_overrides=overrides,
    )
    raw_env = env.unwrapped
    layout = TruckLayout(
        side=str(attrs.get("truck_side", "left")),
        lateral_offset_m=float(attrs.get("truck_lateral_offset_m", 0.0)),
        longitudinal_offset_m=float(attrs.get("truck_longitudinal_offset_m", 0.0)),
        yaw_deg=float(attrs.get("truck_yaw_deg", 0.0)),
    )
    ramp_elevation_m = float(attrs.get("ramp_elevation_m", PLATFORM_ELEVATION))
    physical_actions_np = (
        physicalize_actions(actions_np, layout.side, canonical_side)
        if canonical_side is not None
        else actions_np
    )
    actions = torch.as_tensor(physical_actions_np, device=raw_env.device, dtype=torch.float32)
    zero_action = torch.zeros((1, 4), device=raw_env.device, dtype=torch.float32)

    try:
        env.reset()
        raw_env.set_ramp_elevation(ramp_elevation_m)
        raw_env.set_truck_layout(layout)
        env.reset()
        print(
            f"[hdf5-replay] dataset={dataset_path} demo={args_cli.demo} "
            f"recorded_steps={len(actions_np)} total_steps={total_steps} speed={float(args_cli.speed):g} "
            f"truck={layout.side} canonical_side={canonical_side or 'none'}",
            flush=True,
        )
        replay_joint_positions: list[np.ndarray] = []
        replay_bucket_positions: list[np.ndarray] = []
        replay_delivered_mass: list[float] = []
        with torch.inference_mode():
            for step in range(total_steps):
                if not simulation_app.is_running():
                    break
                start = time.perf_counter()
                action = actions[step : step + 1] if step < len(actions) else zero_action
                env.step(action)
                state = raw_env.states[0]
                joint_pos = raw_env._robot.data.joint_pos.torch[0, raw_env._joint_idx]
                replay_joint_positions.append(joint_pos.detach().cpu().numpy().copy())
                replay_bucket_positions.append(np.asarray(state.bucket_pos, dtype=np.float32))
                replay_delivered_mass.append(float(state.delivered_mass_kg))
                if int(args_cli.print_every) > 0 and (
                    step % int(args_cli.print_every) == 0 or step == total_steps - 1
                ):
                    print(
                        f"[hdf5-replay] step={step:04d}/{total_steps - 1:04d} "
                        f"bucket_mass={state.bucket_mass_kg:.1f}kg "
                        f"delivered={state.delivered_mass_kg:.1f}kg bed={state.in_bed}",
                        flush=True,
                    )
                if float(args_cli.speed) > 0.0:
                    target_dt = float(raw_env.step_dt) / float(args_cli.speed)
                    remaining = target_dt - (time.perf_counter() - start)
                    if remaining > 0.0:
                        time.sleep(remaining)

        compare_steps = min(len(actions_np), len(replay_joint_positions))
        if compare_steps:
            replay_joint = np.asarray(replay_joint_positions[:compare_steps])
            replay_bucket = np.asarray(replay_bucket_positions[:compare_steps])
            if canonical_side is not None:
                replay_joint = canonicalize_joint_values(
                    replay_joint,
                    layout.side,
                    canonical_side,
                )
                replay_bucket = canonicalize_bucket_positions(
                    replay_bucket,
                    layout.side,
                    canonical_side,
                )
            joint_rmse = float(np.sqrt(np.mean((replay_joint - arrays["joint_pos"][:compare_steps]) ** 2)))
            bucket_rmse = float(np.sqrt(np.mean((replay_bucket - arrays["bucket_pos"][:compare_steps]) ** 2)))
            recorded_mass = float(arrays["delivered_mass_kg"][compare_steps - 1])
            replay_mass = float(replay_delivered_mass[compare_steps - 1])
            print(
                f"[hdf5-replay] comparison steps={compare_steps} joint_rmse={joint_rmse:.4f}rad "
                f"bucket_rmse={bucket_rmse:.3f}m recorded_delivered={recorded_mass:.1f}kg "
                f"replay_delivered={replay_mass:.1f}kg",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
