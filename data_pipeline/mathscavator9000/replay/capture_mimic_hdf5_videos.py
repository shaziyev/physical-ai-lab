"""Replay generated Isaac Mimic HDF5 episodes and record annotated MP4s."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "mimic_return_audit_videos"
sys.path.insert(0, str(ROOT))

# Load HDF5 before Kit on Windows so its bundled DLL cannot take precedence.
import h5py  # noqa: E402
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.dataset_paths import PRIVILEGED_DATASET  # noqa: E402

DEFAULT_DATASET = PRIVILEGED_DATASET


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--demo", action="append", required=True, help="Repeat for each demo key.")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--video_fps", type=float, default=10.0)
    parser.add_argument("--min_return_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--env_override", action="append", default=[])
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_pipeline.common.config_utils import (  # noqa: E402
    load_task_config,
    parse_overrides,
    validate_positive,
    write_json_atomic,
)
from data_pipeline.mathscavator9000.contracts.subtasks import infer_cycle_phases  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    OBS_SCHEMA_VERSION,
    PLATFORM_ELEVATION,
    POLICY_HZ,
    PREVIOUS_OBS_SCHEMA_VERSION,
    action_schema_version,
)
from robots.mathscavator9000.sensors import browser_rgb  # noqa: E402
from robots.mathscavator9000.side_canonicalization import (  # noqa: E402
    physicalize_actions,
    validate_canonicalization_metadata,
)


def _decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _load_dataset(path: Path, demo_names: list[str]):
    episodes = []
    with h5py.File(path, "r") as hdf5_file:
        data = hdf5_file.get("data")
        if data is None:
            raise ValueError(f"Dataset has no /data group: {path}")
        observation_schema = int(data.attrs.get("observation_schema_version", -1))
        if observation_schema not in {PREVIOUS_OBS_SCHEMA_VERSION, OBS_SCHEMA_VERSION}:
            raise ValueError(f"Unsupported observation schema v{observation_schema}: {path}")
        env_args = json.loads(str(_decode(data.attrs.get("env_args", "{}"))))
        for name in demo_names:
            if name not in data:
                raise KeyError(f"Demo {name!r} is not present in {path}")
            group = data[name]
            arrays = {
                key: np.asarray(group[key])
                for key in (
                    "actions",
                    "joint_pos",
                    "load",
                    "in_bed",
                    "bucket_mass_kg",
                    "delivered_mass_kg",
                )
            }
            attrs = {str(key): _decode(value) for key, value in group.attrs.items()}
            phases, _ = infer_cycle_phases(
                arrays["load"],
                arrays["in_bed"],
                arrays["bucket_mass_kg"],
                arrays["joint_pos"][:, 0],
                arrays["joint_pos"][:, 3],
            )
            return_steps = sum(phase == "RETURN" for phase in phases)
            capped = bool(attrs.get("episode_capped", False))
            passed = return_steps >= int(args_cli.min_return_steps) and not capped
            reasons = []
            if return_steps < int(args_cli.min_return_steps):
                reasons.append(f"return {return_steps}/{int(args_cli.min_return_steps)} steps")
            if capped:
                reasons.append("25 s cap")
            episodes.append(
                {
                    "name": name,
                    "arrays": arrays,
                    "attrs": attrs,
                    "phases": phases,
                    "return_steps": return_steps,
                    "capped": capped,
                    "passed": passed,
                    "reasons": reasons,
                }
            )
    return episodes, env_args, observation_schema


def _annotated_frame(episode: dict, step: int, state) -> np.ndarray:
    rgb = browser_rgb(state["raw_env"])[0].detach().cpu().numpy()
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (width, 70), (10, 16, 22), -1)
    status = "SATISFIES RETURN RULE" if episode["passed"] else "DOES NOT SATISFY RETURN RULE"
    status_color = (90, 220, 130) if episode["passed"] else (80, 80, 245)
    phase = episode["phases"][min(step, len(episode["phases"]) - 1)]
    cv2.putText(
        frame,
        f"ISAAC MIMIC {episode['name']}  |  {status}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        status_color,
        2,
        cv2.LINE_AA,
    )
    stored_mass = float(episode["arrays"]["delivered_mass_kg"][min(step, len(episode["phases"]) - 1)])
    detail = (
        f"phase={phase}  t={(step + 1) / float(POLICY_HZ):04.1f}s  "
        f"stored bed={stored_mass:6.0f}kg  replay bed={float(state['sim'].delivered_mass_kg):6.0f}kg  "
        f"return={episode['return_steps']} steps"
    )
    if episode["reasons"]:
        detail += "  |  " + ", ".join(episode["reasons"])
    cv2.putText(
        frame,
        detail,
        (12, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (235, 241, 247),
        1,
        cv2.LINE_AA,
    )
    return np.ascontiguousarray(frame)


def main() -> None:
    validate_positive("--video_fps", float(args_cli.video_fps))
    validate_positive("--min_return_steps", int(args_cli.min_return_steps))
    dataset_path = Path(args_cli.dataset)
    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)
    demo_names = [str(name) for name in args_cli.demo]
    if len(set(demo_names)) != len(demo_names):
        raise ValueError("--demo values must be unique")
    episodes, env_args, observation_schema = _load_dataset(dataset_path, demo_names)

    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    overrides = parse_overrides(args_cli.env_override)
    overrides["enable_browser_camera"] = True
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
    expected_schema = action_schema_version(action_mode)
    if int(dataset_kwargs.get("action_schema_version", -1)) != expected_schema:
        raise ValueError(f"Dataset action schema does not match action mode {action_mode!r}")

    max_steps = max(len(episode["arrays"]["actions"]) for episode in episodes)
    env = make_replay_env(
        task_cfg,
        task_name,
        num_envs=1,
        episode_length_s=max_steps / float(POLICY_HZ) + 2.0,
        seed=int(args_cli.seed),
        device=str(args_cli.device),
        extra_overrides=overrides,
    )
    raw_env = env.unwrapped
    output_dir = Path(args_cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    try:
        for episode in episodes:
            attrs = episode["attrs"]
            physical_side = str(attrs.get("physical_truck_side", attrs.get("truck_side", "left")))
            layout = TruckLayout(
                side=physical_side,
                lateral_offset_m=float(attrs.get("truck_lateral_offset_m", 0.0)),
                longitudinal_offset_m=float(attrs.get("truck_longitudinal_offset_m", 0.0)),
                yaw_deg=float(attrs.get("truck_yaw_deg", 0.0)),
            )
            raw_env.set_ramp_elevation(float(attrs.get("ramp_elevation_m", PLATFORM_ELEVATION)))
            raw_env.set_truck_layout(layout)
            env.reset()
            actions_np = np.asarray(episode["arrays"]["actions"], dtype=np.float32)
            if canonical_side is not None:
                actions_np = physicalize_actions(actions_np, physical_side, canonical_side)
            actions = torch.as_tensor(actions_np, device=raw_env.device, dtype=torch.float32)

            slug = "satisfies" if episode["passed"] else "fails"
            reason_slug = ""
            if episode["reasons"]:
                reason_slug = "_" + "_".join(
                    reason.lower().replace(" ", "-").replace("/", "-")
                    for reason in episode["reasons"]
                )
            output_path = output_dir / f"{slug}_{episode['name']}_{physical_side}{reason_slug}.mp4"
            temp_path = output_path.with_name(f".{output_path.stem}.tmp.mp4")
            writer = None
            replay_final_mass = 0.0
            print(
                f"[mimic-video] capturing demo={episode['name']} steps={len(actions)} "
                f"side={physical_side} pass={bool(episode['passed'])}",
                flush=True,
            )
            try:
                for step in range(len(actions)):
                    env.step(actions[step : step + 1])
                    sim_state = raw_env.states[0]
                    replay_final_mass = float(sim_state.delivered_mass_kg)
                    frame = _annotated_frame(
                        episode,
                        step,
                        {"raw_env": raw_env, "sim": sim_state},
                    )
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(temp_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            float(args_cli.video_fps),
                            (int(width), int(height)),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"Unable to open video writer: {temp_path}")
                    writer.write(frame)
            finally:
                if writer is not None:
                    writer.release()
            temp_path.replace(output_path)
            record = {
                "demo": episode["name"],
                "source": "isaac_lab_mimic_generated_hdf5",
                "physical_truck_side": physical_side,
                "satisfies_return_rule": bool(episode["passed"]),
                "return_steps": int(episode["return_steps"]),
                "episode_capped": bool(episode["capped"]),
                "failure_reasons": list(episode["reasons"]),
                "recorded_retained_bed_mass_kg": float(attrs.get("retained_bed_mass_kg", 0.0)),
                "replay_final_delivered_mass_kg": replay_final_mass,
                "video": str(output_path.resolve()),
            }
            manifest.append(record)
            print(f"[mimic-video] {json.dumps(record, sort_keys=True)}", flush=True)
    finally:
        env.close()

    manifest_path = output_dir / "manifest.json"
    write_json_atomic(
        manifest_path,
        {
            "dataset": str(dataset_path.resolve()),
            "min_return_steps": int(args_cli.min_return_steps),
            "episodes": manifest,
        },
    )
    print(f"[mimic-video] manifest -> {manifest_path.resolve()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # Isaac Kit shutdown can hide the normal interpreter traceback on
        # Windows, so emit it before closing the application.
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        simulation_app.close()
