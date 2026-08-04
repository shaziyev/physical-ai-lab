"""Replay a recorded joint-target reference in the excavator env."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.dataset_paths import CANONICAL_LOADING_REFERENCE  # noqa: E402

DEFAULT_REFERENCE = CANONICAL_LOADING_REFERENCE


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay a 60 Hz excavator reference CSV through the 10 Hz MDP env.")
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--reference", type=str, default=str(DEFAULT_REFERENCE))
    parser.add_argument("--tail_steps", type=int, default=15)
    parser.add_argument("--speed", type=float, default=1.0, help="Wall-clock playback speed; set 0 for uncapped.")
    parser.add_argument("--max_steps", type=int, default=0, help="Optional policy-step cap for smoke tests.")
    parser.add_argument("--print_every", type=int, default=25)
    parser.add_argument(
        "--diagnostics_output",
        type=str,
        default="",
        help="Optional CSV path for action, velocity, tracking, re-anchor, and clipping diagnostics.",
    )
    parser.add_argument("--env_override", action="append", default=[], help="Config override as env.key=value.")
    parser.add_argument("--seed", type=int, default=7)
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
    write_json_atomic,
)
from data_pipeline.mathscavator9000.replay.reference import load_reference  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env, solve_action_unclipped  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout  # noqa: E402
from robots.mathscavator9000.constants import PLATFORM_ELEVATION, POLICY_HZ  # noqa: E402

JOINT_SHORT_NAMES = ("swing", "boom", "stick", "bucket")


def _write_csv_atomic(path: Path, rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent), text=True)
    try:
        with os.fdopen(handle, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_name, path)
    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _diagnostic_summary(rows: list[dict[str, float | int]], raw_env) -> dict[str, object]:
    summary: dict[str, object] = {
        "steps": len(rows),
        "action_mode": str(raw_env.cfg.action_mode),
        "max_joint_rate_rad_s": [float(value) for value in raw_env.cfg.max_joint_rate_rad_s],
        "action_filter_alpha": float(raw_env.cfg.action_filter_alpha),
        "joints": {},
    }
    joints: dict[str, object] = {}
    for name in JOINT_SHORT_NAMES:
        raw = np.abs(np.asarray([row[f"raw_action_{name}"] for row in rows], dtype=np.float64))
        inverted = np.abs(np.asarray([row[f"inverted_action_{name}"] for row in rows], dtype=np.float64))
        filtered = np.abs(np.asarray([row[f"filtered_action_{name}"] for row in rows], dtype=np.float64))
        velocity = np.abs(np.asarray([row[f"joint_velocity_{name}_rad_s"] for row in rows], dtype=np.float64))
        error = np.abs(np.asarray([row[f"tracking_error_{name}_rad"] for row in rows], dtype=np.float64))
        joints[name] = {
            "raw_action_p95_abs": float(np.percentile(raw, 95)),
            "raw_action_max_abs": float(np.max(raw)),
            "raw_action_saturation_fraction": float(np.mean(raw >= 0.999)),
            "inverted_action_p95_abs": float(np.percentile(inverted, 95)),
            "inverted_action_max_abs": float(np.max(inverted)),
            "inverted_action_out_of_range_fraction": float(np.mean(inverted > 1.0)),
            "filtered_action_p95_abs": float(np.percentile(filtered, 95)),
            "actual_velocity_p95_abs_rad_s": float(np.percentile(velocity, 95)),
            "actual_velocity_max_abs_rad_s": float(np.max(velocity)),
            "tracking_error_max_abs_rad": float(np.max(error)),
            "reanchored_steps": int(sum(int(row[f"reanchored_{name}"]) for row in rows)),
            "target_clipped_steps": int(sum(int(row[f"target_clipped_{name}"]) for row in rows)),
        }
    summary["joints"] = joints
    return summary


def main() -> None:
    validate_nonnegative("--tail_steps", int(args_cli.tail_steps))
    validate_nonnegative("--speed", float(args_cli.speed))
    validate_nonnegative("--max_steps", int(args_cli.max_steps))
    validate_nonnegative("--print_every", int(args_cli.print_every))
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    ref = load_reference(args_cli.reference)
    overrides = parse_overrides(args_cli.env_override)

    horizon_s = ref.duration_s + ref.dt + int(args_cli.tail_steps) / float(POLICY_HZ) + 2.0
    env = make_replay_env(task_cfg, task_name, 1, horizon_s, args_cli.seed, args_cli.device, extra_overrides=overrides)
    raw_env = env.unwrapped
    device = torch.device(raw_env.device)
    targets = torch.as_tensor(ref.targets, device=device, dtype=torch.float32)
    sample_stride = int(round(float(raw_env.step_dt) / float(ref.dt)))
    if sample_stride <= 0 or not np.isclose(sample_stride * ref.dt, float(raw_env.step_dt), rtol=0.02, atol=1.0e-5):
        env.close()
        raise ValueError(f"Reference dt={ref.dt:g}s does not divide the policy step {float(raw_env.step_dt):g}s")
    total_steps = int(np.ceil(ref.num_frames / sample_stride)) + int(args_cli.tail_steps)
    if int(args_cli.max_steps) > 0:
        total_steps = min(total_steps, int(args_cli.max_steps))

    env.reset()
    metadata_path = Path(args_cli.reference).with_name("metadata.json")
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )
    scene = metadata.get("scene_randomization", {})
    if isinstance(scene, dict) and scene:
        layout = TruckLayout(
            side=str(scene.get("truck_side", "left")),
            lateral_offset_m=float(scene.get("truck_lateral_offset_m", 0.0)),
            longitudinal_offset_m=float(scene.get("truck_longitudinal_offset_m", 0.0)),
            yaw_deg=float(scene.get("truck_yaw_deg", 0.0)),
        )
        raw_env.set_ramp_elevation(float(scene.get("ramp_elevation_m", PLATFORM_ELEVATION)))
        raw_env.set_truck_layout(layout)
        env.reset()
    print(
        f"[replay] reference={ref.source} frames={ref.num_frames} policy_steps={total_steps} "
        f"speed={float(args_cli.speed):g} "
        f"scene={'recorded' if isinstance(scene, dict) and scene else 'nominal'}",
        flush=True,
    )
    diagnostics: list[dict[str, float | int]] = []
    try:
        with torch.inference_mode():
            for k in range(total_steps):
                if not simulation_app.is_running():
                    break
                t0 = time.perf_counter()
                frame = min((k + 1) * sample_stride - 1, ref.num_frames - 1)
                inverted_action = solve_action_unclipped(targets[frame : frame + 1], raw_env)
                action = torch.clamp(inverted_action, -1.0, 1.0)
                env.step(action)
                joint_pos = raw_env._robot.data.joint_pos.torch[0, raw_env._joint_idx].detach().cpu().numpy()
                joint_vel = raw_env._robot.data.joint_vel.torch[0, raw_env._joint_idx].detach().cpu().numpy()
                joint_target = raw_env._cmd_target[0].detach().cpu().numpy()
                filtered_action = raw_env.actions[0].detach().cpu().numpy()
                reanchored = raw_env._action_reanchored[0].detach().cpu().numpy()
                target_clipped = raw_env._action_target_clipped[0].detach().cpu().numpy()
                row: dict[str, float | int] = {
                    "step": int(k),
                    "reference_frame": int(frame),
                    "time_s": float((k + 1) * raw_env.step_dt),
                }
                for axis, name in enumerate(JOINT_SHORT_NAMES):
                    row[f"desired_target_{name}_rad"] = float(targets[frame, axis].detach().cpu())
                    row[f"joint_target_{name}_rad"] = float(joint_target[axis])
                    row[f"joint_position_{name}_rad"] = float(joint_pos[axis])
                    row[f"joint_velocity_{name}_rad_s"] = float(joint_vel[axis])
                    row[f"tracking_error_{name}_rad"] = float(joint_target[axis] - joint_pos[axis])
                    row[f"raw_action_{name}"] = float(action[0, axis].detach().cpu())
                    row[f"inverted_action_{name}"] = float(inverted_action[0, axis].detach().cpu())
                    row[f"filtered_action_{name}"] = float(filtered_action[axis])
                    row[f"reanchored_{name}"] = int(reanchored[axis])
                    row[f"target_clipped_{name}"] = int(target_clipped[axis])
                diagnostics.append(row)
                if int(args_cli.print_every) > 0 and (k % int(args_cli.print_every) == 0 or k == total_steps - 1):
                    s = raw_env.states[0]
                    print(
                        f"[replay] step={k:04d} frame={frame:04d} load={s.load} bed={s.in_bed} "
                        f"peak_bed={s.peak_bed} collisions={s.collision_steps}",
                        flush=True,
                    )
                if float(args_cli.speed) > 0.0:
                    target_dt = float(raw_env.step_dt) / float(args_cli.speed)
                    sleep_s = target_dt - (time.perf_counter() - t0)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
    finally:
        if diagnostics:
            summary = _diagnostic_summary(diagnostics, raw_env)
            for name, values in summary["joints"].items():
                print(
                    f"[replay] {name}: raw_p95={values['raw_action_p95_abs']:.3f} "
                    f"inverted_p95={values['inverted_action_p95_abs']:.3f} "
                    f"vel_p95={values['actual_velocity_p95_abs_rad_s']:.3f}rad/s "
                    f"err_max={values['tracking_error_max_abs_rad']:.3f}rad "
                    f"reanchor={values['reanchored_steps']} clipped={values['target_clipped_steps']}",
                    flush=True,
                )
            if args_cli.diagnostics_output:
                diagnostics_path = Path(args_cli.diagnostics_output)
                _write_csv_atomic(diagnostics_path, diagnostics)
                summary_path = diagnostics_path.with_suffix(".summary.json")
                write_json_atomic(summary_path, summary)
                print(f"[replay] diagnostics -> {diagnostics_path} and {summary_path}", flush=True)
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
