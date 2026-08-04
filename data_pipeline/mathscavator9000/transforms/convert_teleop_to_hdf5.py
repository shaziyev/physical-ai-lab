"""Convert 60 Hz teleop CSV recordings to 10 Hz robomimic HDF5 demos."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402, F401
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
    SUCCESS_METRIC_NAME,
    SUCCESS_METRIC_SCHEMA_VERSION,
)
from data_pipeline.mathscavator9000.dataset_paths import (  # noqa: E402
    RAW_TELEOP_ROOT,
    WORK_PRIVILEGED_STATE_ROOT,
)

DEFAULT_TELEOP_ROOT = RAW_TELEOP_ROOT
DEFAULT_OUTPUT = WORK_PRIVILEGED_STATE_ROOT / "source_teleop_50d_v4.hdf5"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert teleop CSV references to robomimic HDF5.")
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--teleop_root", type=str, default=str(DEFAULT_TELEOP_ROOT))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--tail_steps", type=int, default=15)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10,
        help="Maximum number of full physics replay environments instantiated at once.",
    )
    parser.add_argument(
        "--include_unaccepted",
        action="store_true",
        help="Also replay raw references that did not pass the teleop collection quality gate.",
    )
    parser.add_argument(
        "--min_success_delivered_mass_kg",
        type=float,
        default=MIN_SUCCESS_DELIVERED_MASS_KG,
        help="Minimum final retained bed mass for the successful filter (default: 500 kg).",
    )
    parser.add_argument("--valid_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--action_mode",
        choices=("rate_direct", "rate", "legacy_delta"),
        default="rate_direct",
        help="Use rate_direct for v4; rate and legacy_delta are retained for old datasets.",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_pipeline.common.config_utils import (  # noqa: E402
    load_task_config,
    validate_fraction,
    validate_nonnegative,
    validate_positive,
    write_json_atomic,
)
from data_pipeline.common.rollout_log import RolloutRecorder  # noqa: E402
from data_pipeline.mathscavator9000.contracts.subtasks import detect_boundaries  # noqa: E402
from data_pipeline.mathscavator9000.replay.reference import load_reference  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env, solve_action_unclipped  # noqa: E402
from data_pipeline.mathscavator9000.transforms.dataset_io import DemoRecord, DemoWriter  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    OBS_NAMES,
    OBS_SCHEMA_VERSION,
    PLATFORM_ELEVATION,
    POLICY_HZ,
    action_schema_version,
)


def _recorded_layout(reference_path: Path) -> TruckLayout:
    metadata_path = reference_path.with_name("metadata.json")
    if not metadata_path.exists():
        return TruckLayout()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    scene = metadata.get("scene_randomization", {})
    if not isinstance(scene, dict) or "truck_side" not in scene:
        return TruckLayout()
    return TruckLayout(
        side=str(scene["truck_side"]),
        lateral_offset_m=float(scene.get("truck_lateral_offset_m", 0.0)),
        longitudinal_offset_m=float(scene.get("truck_longitudinal_offset_m", 0.0)),
        yaw_deg=float(scene.get("truck_yaw_deg", 0.0)),
    )


def _recorded_ramp_elevation(reference_path: Path) -> float:
    metadata_path = reference_path.with_name("metadata.json")
    if not metadata_path.exists():
        return float(PLATFORM_ELEVATION)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    scene = metadata.get("scene_randomization", {})
    if not isinstance(scene, dict):
        return float(PLATFORM_ELEVATION)
    return float(scene.get("ramp_elevation_m", PLATFORM_ELEVATION))


def _accepted_reference_paths(teleop_root: Path) -> list[Path]:
    """Find captures that passed the online teleop quality gate."""

    paths: list[Path] = []
    for report_path in teleop_root.glob("teleop_*/**/quality_report.json"):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        reference_path = report_path.with_name("reference.csv")
        if bool(report.get("capture_ready_for_replay", False)) and reference_path.is_file():
            paths.append(reference_path)
    return sorted(paths)


def main() -> None:
    valid_frac = validate_fraction("--valid_frac", float(args_cli.valid_frac))
    validate_nonnegative("--tail_steps", int(args_cli.tail_steps))
    validate_positive("--batch_size", int(args_cli.batch_size))
    validate_positive("--min_success_delivered_mass_kg", float(args_cli.min_success_delivered_mass_kg))
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])

    teleop_root = Path(args_cli.teleop_root)
    if args_cli.include_unaccepted:
        ref_files = sorted(
            p
            for p in teleop_root.glob("teleop_*/**/reference.csv")
            if not any(part.startswith("teleop_mean") for part in p.parts)
        )
    else:
        ref_files = _accepted_reference_paths(teleop_root)
    if not ref_files:
        qualifier = "accepted " if not args_cli.include_unaccepted else ""
        raise FileNotFoundError(f"No {qualifier}teleop references under {teleop_root}")
    refs = [load_reference(p) for p in ref_files]
    layouts = [_recorded_layout(p) for p in ref_files]
    ramp_elevations = [_recorded_ramp_elevation(p) for p in ref_files]
    max_frames = max(ref.num_frames for ref in refs)
    batch_size = min(int(args_cli.batch_size), len(refs))
    print(
        f"[convert] references={len(refs)} max_frames={max_frames} batch_size={batch_size} "
        f"accepted_only={not args_cli.include_unaccepted}",
        flush=True,
    )

    max_duration = max(ref.duration_s + ref.dt for ref in refs)
    episode_length_s = max_duration + int(args_cli.tail_steps) / float(POLICY_HZ) + 2.0
    env = make_replay_env(
        task_cfg,
        task_name,
        batch_size,
        episode_length_s,
        args_cli.seed,
        args_cli.device,
        extra_overrides={"env.action_mode": str(args_cli.action_mode)},
    )
    raw_env = env.unwrapped
    try:
        device = torch.device(raw_env.device)
        decimation = int(raw_env.cfg.decimation)
        physics_dt = float(raw_env.physics_dt)
        for ref in refs:
            if not np.isclose(ref.dt, physics_dt, rtol=0.02, atol=1.0e-5):
                raise ValueError(
                    f"{ref.source}: expected {physics_dt:g}s samples for physics-aligned replay; got dt={ref.dt:g}"
                )
        records: list[tuple[DemoRecord, bool, dict[str, Any]]] = []
        tail = int(args_cli.tail_steps)
        for batch_start in range(0, len(refs), batch_size):
            batch_stop = min(batch_start + batch_size, len(refs))
            active_count = batch_stop - batch_start
            batch_refs = refs[batch_start:batch_stop]
            batch_paths = ref_files[batch_start:batch_stop]
            batch_layouts = layouts[batch_start:batch_stop]
            batch_ramps = ramp_elevations[batch_start:batch_stop]

            # Keep the environment count fixed. The final partial batch repeats
            # its last capture in unused slots and discards those rollouts.
            while len(batch_refs) < batch_size:
                batch_refs.append(batch_refs[-1])
                batch_paths.append(batch_paths[-1])
                batch_layouts.append(batch_layouts[-1])
                batch_ramps.append(batch_ramps[-1])

            batch_max_frames = max(ref.num_frames for ref in batch_refs)
            ctrl_steps = [int(np.ceil(ref.num_frames / decimation)) for ref in batch_refs]
            total_steps = max(ctrl_steps) + tail
            targets = []
            for ref in batch_refs:
                pad = batch_max_frames - ref.num_frames
                array = (
                    np.concatenate([ref.targets, np.repeat(ref.targets[-1:], pad, axis=0)], axis=0)
                    if pad > 0
                    else ref.targets
                )
                targets.append(array[:batch_max_frames])
            targets_t = torch.as_tensor(np.stack(targets, axis=0), device=device, dtype=torch.float32)

            env.reset()
            for env_id, (layout, ramp_elevation_m) in enumerate(zip(batch_layouts, batch_ramps)):
                raw_env.set_ramp_elevation(ramp_elevation_m, env_id)
                raw_env.set_truck_layout(layout, env_id)
            obs_dict, _ = env.reset()
            recorder = RolloutRecorder(obs_dict)
            inverted_actions: list[np.ndarray] = []
            print(
                f"[convert] replay batch {batch_start // batch_size + 1}/"
                f"{int(np.ceil(len(refs) / batch_size))}: captures "
                f"{batch_start + 1}-{batch_stop}",
                flush=True,
            )

            for k in range(total_steps):
                frame = min((k + 1) * decimation - 1, batch_max_frames - 1)
                inverted = solve_action_unclipped(targets_t[:, frame, :], raw_env)
                raw = torch.clamp(inverted, -1.0, 1.0)
                inverted_actions.append(inverted.detach().cpu().numpy().copy())
                obs_dict, rew, _, _, _ = env.step(raw)
                recorder.append(obs_dict, rew, raw, raw_env)

            rollout = recorder.stack()
            inverted_actions_np = np.stack(inverted_actions, axis=0)
            for i in range(active_count):
                ref_path = batch_paths[i]
                k_i = min(ctrl_steps[i] + tail, total_steps)
                loads = rollout.loads[:k_i, i]
                beds = rollout.in_bed[:k_i, i]
                delivered_masses_kg = rollout.delivered_masses_kg[:k_i, i]
                bounds = detect_boundaries(
                    loads,
                    beds,
                    rollout.bucket_positions[:k_i, i, 2],
                    bed_min=1,
                )
                peak_load = int(np.max(loads))
                peak_bed = int(np.max(beds))
                peak_delivered_mass_kg = float(np.max(delivered_masses_kg))
                final_delivered_mass_kg = float(delivered_masses_kg[-1])
                collision_steps = int(rollout.collision_steps[k_i - 1, i])
                success = bool(
                    final_delivered_mass_kg >= float(args_cli.min_success_delivered_mass_kg)
                    and collision_steps == 0
                    and bounds is not None
                )
                episode_actions = rollout.actions[:k_i, i]
                episode_inverted_actions = inverted_actions_np[:k_i, i]
                action_saturation = np.mean(np.abs(episode_inverted_actions) > 1.0, axis=0)
                inverted_action_p95 = np.percentile(np.abs(episode_inverted_actions), 95, axis=0)
                meta: dict[str, Any] = {
                    "source": str(ref_path),
                    "peak_load": peak_load,
                    "peak_bed": peak_bed,
                    "in_bed_final": int(beds[-1]),
                    "peak_delivered_mass_kg": peak_delivered_mass_kg,
                    "final_delivered_mass_kg": final_delivered_mass_kg,
                    "min_success_delivered_mass_kg": float(args_cli.min_success_delivered_mass_kg),
                    "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
                    "success_metric": SUCCESS_METRIC_NAME,
                    "collision_steps": collision_steps,
                    "success": int(success),
                    "observation_schema_version": OBS_SCHEMA_VERSION,
                    "action_schema_version": action_schema_version(str(raw_env.cfg.action_mode)),
                    "action_mode": str(raw_env.cfg.action_mode),
                    "action_saturation_fraction": [float(value) for value in action_saturation],
                    "inverted_action_p95_abs": [float(value) for value in inverted_action_p95],
                    "ramp_elevation_m": float(batch_ramps[i]),
                    **batch_layouts[i].to_dict(),
                }
                if bounds is not None:
                    meta["dig_end"] = int(bounds.dig_end)
                    meta["dump_end"] = int(bounds.dump_end)
                record = DemoRecord(
                    obs=rollout.observations[: k_i + 1, i],
                    actions=episode_actions,
                    joint_target=rollout.joint_targets[:k_i, i],
                    joint_pos=rollout.joint_positions[:k_i, i],
                    bucket_pos=rollout.bucket_positions[:k_i, i],
                    load=loads,
                    in_bed=beds,
                    rewards=rollout.rewards[:k_i, i],
                    bucket_mass_kg=rollout.bucket_masses_kg[:k_i, i],
                    delivered_mass_kg=delivered_masses_kg,
                    bucket_reaction_force_n=rollout.bucket_reaction_forces_n[:k_i, i],
                    pressure_proxy_bar=rollout.pressure_proxies_bar[:k_i, i],
                    imu_lin_acc_b=rollout.imu_lin_acc_b[:k_i, i],
                    imu_ang_vel_b=rollout.imu_ang_vel_b[:k_i, i],
                    joint_effort_nm=rollout.joint_efforts_nm[:k_i, i],
                    meta=meta,
                )
                records.append((record, success, {"ref": ref_path.parent.name, **meta}))
                print(
                    f"[convert] {ref_path.parent.name}: steps={k_i} success={success} "
                    f"delivered={final_delivered_mass_kg:.1f}kg bed_count={int(beds[-1])}",
                    flush=True,
                )

        success_ids = [i for i, (_, ok, _) in enumerate(records) if ok]
        rng = np.random.default_rng(int(args_cli.seed))
        rng.shuffle(success_ids)
        if valid_frac > 0.0 and len(success_ids) > 1:
            n_valid = min(max(1, int(round(len(success_ids) * valid_frac))), len(success_ids) - 1)
        else:
            n_valid = 0
        valid_ids = set(success_ids[:n_valid])

        summary = []
        dataset_contract = {
            "observation_schema_version": OBS_SCHEMA_VERSION,
            "observation_names": list(OBS_NAMES),
            "action_schema_version": action_schema_version(str(raw_env.cfg.action_mode)),
            "action_mode": str(raw_env.cfg.action_mode),
            "max_joint_rate_rad_s": [float(value) for value in raw_env.cfg.max_joint_rate_rad_s],
            "action_filter_alpha": float(raw_env.cfg.action_filter_alpha),
            "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
            "success_metric": SUCCESS_METRIC_NAME,
            "min_success_delivered_mass_kg": float(args_cli.min_success_delivered_mass_kg),
        }
        with DemoWriter(args_cli.output, env_name=task_name, env_kwargs=dataset_contract) as writer:
            for i, (record, success, entry) in enumerate(records):
                filters = []
                if success:
                    filters.extend(["successful", "valid" if i in valid_ids else "train"])
                writer.add_demo(record, filters=filters)
                summary.append(entry)
        out_dir = Path(args_cli.output).parent
        write_json_atomic(out_dir / "convert_summary.json", summary)
        print(f"[convert] successful={len(success_ids)}/{len(records)} -> {args_cli.output}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
