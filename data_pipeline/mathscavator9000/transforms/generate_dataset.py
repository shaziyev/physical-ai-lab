"""MimicGen-style joint-space augmentation for excavator demos."""

from __future__ import annotations

import argparse
import importlib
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
from data_pipeline.mathscavator9000.dataset_paths import WORK_PRIVILEGED_STATE_ROOT  # noqa: E402

DEFAULT_INPUT = WORK_PRIVILEGED_STATE_ROOT / "source_teleop_50d_v4.hdf5"
DEFAULT_OUTPUT = WORK_PRIVILEGED_STATE_ROOT / "generated_50d_v4.hdf5"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate excavator demos with joint-space segment augmentation.")
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--num_trials", type=int, default=500)
    parser.add_argument("--num_envs", type=int, default=20)
    parser.add_argument("--swing_range", type=float, default=0.20)
    parser.add_argument("--dump_jitter", type=float, default=0.03)
    parser.add_argument("--action_noise", type=float, default=0.02)
    parser.add_argument("--reset_joint_noise", type=float, default=0.02)
    parser.add_argument("--tail_steps", type=int, default=20)
    parser.add_argument(
        "--min_success_delivered_mass_kg",
        type=float,
        default=MIN_SUCCESS_DELIVERED_MASS_KG,
        help="Minimum final retained bed mass for an accepted generated trial (default: 500 kg).",
    )
    parser.add_argument("--include_source", action="store_true")
    parser.add_argument("--valid_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=123)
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
from data_pipeline.mathscavator9000.replay.replay_common import (  # noqa: E402
    action_delta_per_control_step,
    make_replay_env,
    solve_action,
)
from data_pipeline.mathscavator9000.transforms.augmentation import build_plan, split_joint_targets  # noqa: E402
from data_pipeline.mathscavator9000.transforms.dataset_io import (  # noqa: E402
    DemoRecord,
    DemoWriter,
    read_demo_arrays,
    read_filter_names,
)
from robots.mathscavator9000.constants import POLICY_HZ  # noqa: E402

MAX_EPISODE_S = 45.0


def main() -> None:
    validate_positive("--num_trials", int(args_cli.num_trials))
    validate_positive("--num_envs", int(args_cli.num_envs))
    validate_nonnegative("--swing_range", float(args_cli.swing_range))
    validate_nonnegative("--dump_jitter", float(args_cli.dump_jitter))
    validate_nonnegative("--action_noise", float(args_cli.action_noise))
    validate_nonnegative("--reset_joint_noise", float(args_cli.reset_joint_noise))
    validate_nonnegative("--tail_steps", int(args_cli.tail_steps))
    validate_positive("--min_success_delivered_mass_kg", float(args_cli.min_success_delivered_mass_kg))
    valid_frac = validate_fraction("--valid_frac", float(args_cli.valid_frac))
    if int(args_cli.tail_steps) >= int(MAX_EPISODE_S * POLICY_HZ) - 5:
        raise ValueError("--tail_steps leaves no room for a generated trajectory")

    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])

    input_path = Path(args_cli.input).resolve()
    output_path = Path(args_cli.output).resolve()
    if input_path == output_path:
        raise ValueError("--input and --output must be different files")

    demos = read_demo_arrays(input_path, keys=["joint_target"])
    legacy_success_labels = [
        demo["name"]
        for demo in demos
        if int(demo.get("success", 0)) == 1
        and int(demo.get("success_metric_schema_version", 0)) < SUCCESS_METRIC_SCHEMA_VERSION
    ]
    if legacy_success_labels:
        raise RuntimeError(
            f"{args_cli.input} contains count-based success labels; rerun "
            "convert_teleop_to_hdf5.py before generating mass-gated episodes"
        )
    sources = [demo for demo in demos if int(demo.get("success", 0)) == 1 and "dig_end" in demo and "dump_end" in demo]
    if not sources:
        raise RuntimeError(f"No successful annotated demos in {args_cli.input}")

    train_names = read_filter_names(input_path, "train")
    valid_names = read_filter_names(input_path, "valid") if valid_frac > 0.0 else set()
    if not train_names and not valid_names:
        raise RuntimeError(f"Input dataset has no train/valid masks: {input_path}")
    if valid_frac == 0.0:
        train_names.update(demo["name"] for demo in sources)

    train_sources = [demo for demo in sources if demo["name"] in train_names]
    valid_sources = [demo for demo in sources if demo["name"] in valid_names]
    if not train_sources:
        raise RuntimeError("No successful annotated source demos belong to the train mask")
    if valid_frac > 0.0 and not valid_sources:
        raise RuntimeError("--valid_frac is non-zero, but no successful annotated demos belong to the valid mask")

    def make_segment_bank(items: list[dict[str, Any]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        bank = []
        for demo in items:
            targets = demo["joint_target"].astype(np.float32)
            bank.append(split_joint_targets(targets, int(demo["dig_end"]), int(demo["dump_end"])))
        return bank

    banks = {"train": make_segment_bank(train_sources), "valid": make_segment_bank(valid_sources)}
    source_groups = {"train": train_sources, "valid": valid_sources}
    print(
        f"[generate] sources={len(sources)} train_sources={len(train_sources)} valid_sources={len(valid_sources)}",
        flush=True,
    )

    env = make_replay_env(
        task_cfg,
        task_name,
        int(args_cli.num_envs),
        MAX_EPISODE_S,
        args_cli.seed,
        args_cli.device,
        extra_overrides={"env.action_mode": str(args_cli.action_mode)},
    )
    raw_env = env.unwrapped
    raw_env.cfg.reset_joint_noise = float(args_cli.reset_joint_noise)
    device = torch.device(raw_env.device)
    max_plan_steps = int(MAX_EPISODE_S * POLICY_HZ) - int(args_cli.tail_steps) - 5
    max_stitch_step = (
        0.5 * action_delta_per_control_step(raw_env).detach().cpu().numpy().astype(np.float32)
    )
    rng = np.random.default_rng(int(args_cli.seed))

    dataset_contract = {
        "action_mode": str(raw_env.cfg.action_mode),
        "max_joint_rate_rad_s": [float(value) for value in raw_env.cfg.max_joint_rate_rad_s],
        "action_filter_alpha": float(raw_env.cfg.action_filter_alpha),
        "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
        "success_metric": SUCCESS_METRIC_NAME,
        "min_success_delivered_mass_kg": float(args_cli.min_success_delivered_mass_kg),
    }
    try:
        with DemoWriter(output_path, env_name=task_name, env_kwargs=dataset_contract) as writer:
            if args_cli.include_source:
                full = read_demo_arrays(
                    input_path,
                    keys=[
                        "obs/flat",
                        "next_obs/flat",
                        "actions",
                        "rewards",
                        "joint_target",
                        "joint_pos",
                        "bucket_pos",
                        "load",
                        "in_bed",
                    ],
                )
                array_keys = {
                    "obs/flat",
                    "next_obs/flat",
                    "actions",
                    "rewards",
                    "joint_target",
                    "joint_pos",
                    "bucket_pos",
                    "load",
                    "in_bed",
                    "name",
                }
                for demo in full:
                    if int(demo.get("success", 0)) != 1:
                        continue
                    observations = np.concatenate([demo["obs/flat"], demo["next_obs/flat"][-1:]], axis=0)
                    metadata = {key: demo[key] for key in demo.keys() if key not in array_keys}
                    metadata["generated"] = 0
                    split = "valid" if valid_frac > 0.0 and demo["name"] in valid_names else "train"
                    writer.add_demo(
                        DemoRecord(
                            obs=observations,
                            actions=demo["actions"],
                            joint_target=demo["joint_target"],
                            joint_pos=demo["joint_pos"],
                            bucket_pos=demo["bucket_pos"],
                            load=demo["load"],
                            in_bed=demo["in_bed"],
                            rewards=demo["rewards"],
                            meta=metadata,
                        ),
                        filters=["successful", "source", split],
                    )

            trials_done = 0
            accepted = 0
            stats: list[dict[str, Any]] = []
            batch_idx = 0
            while trials_done < int(args_cli.num_trials):
                batch = min(int(args_cli.num_envs), int(args_cli.num_trials) - trials_done)
                obs_dict, _ = env.reset()
                start_targets = raw_env._cmd_target.detach().cpu().numpy().copy()
                active_plans: list[np.ndarray] = []
                plan_meta: list[dict[str, Any]] = []
                for i in range(batch):
                    split = "valid" if valid_sources and rng.random() < valid_frac else "train"
                    bank = banks[split]
                    group = source_groups[split]
                    picks = [int(rng.integers(0, len(bank))) for _ in range(3)]
                    dig, carry, return_segment = (bank[pick][segment].copy() for segment, pick in enumerate(picks))
                    dig_offset = float(rng.uniform(-float(args_cli.swing_range), float(args_cli.swing_range)))
                    dig[:, 0] += dig_offset
                    carry[:, 0] += float(rng.uniform(-float(args_cli.dump_jitter), float(args_cli.dump_jitter)))
                    plan = build_plan([dig, carry, return_segment], start_targets[i], max_stitch_step)
                    active_plans.append(plan[:max_plan_steps])
                    plan_meta.append(
                        {
                            "src": [group[pick]["name"] for pick in picks],
                            "dig_dpsi": dig_offset,
                            "split": split,
                        }
                    )

                plan_steps = [plan.shape[0] + int(args_cli.tail_steps) for plan in active_plans]
                total_steps = max(plan_steps)
                plans = list(active_plans)
                for i in range(batch, int(args_cli.num_envs)):
                    plans.append(start_targets[i : i + 1].astype(np.float32))
                padded = np.stack(
                    [
                        np.concatenate([plan, np.repeat(plan[-1:], total_steps - plan.shape[0], axis=0)], axis=0)
                        for plan in plans
                    ],
                    axis=0,
                )
                padded_t = torch.as_tensor(padded, device=device, dtype=torch.float32)

                recorder = RolloutRecorder(obs_dict)
                for k in range(total_steps):
                    raw = solve_action(padded_t[:, k, :], raw_env)
                    if float(args_cli.action_noise) > 0.0:
                        noise = rng.normal(0.0, float(args_cli.action_noise), size=tuple(raw.shape)).astype(np.float32)
                        raw = torch.clamp(raw + torch.as_tensor(noise, device=device), -1.0, 1.0)
                    obs_dict, rew, _, _, _ = env.step(raw)
                    recorder.append(obs_dict, rew, raw, raw_env)

                rollout = recorder.stack()

                for i in range(batch):
                    k_i = min(plan_steps[i], total_steps)
                    loads = rollout.loads[:k_i, i]
                    beds = rollout.in_bed[:k_i, i]
                    peak_load = int(np.max(loads))
                    peak_bed = int(np.max(beds))
                    final_bed = int(beds[-1])
                    delivered_masses_kg = rollout.delivered_masses_kg[:k_i, i]
                    peak_delivered_mass_kg = float(np.max(delivered_masses_kg))
                    final_delivered_mass_kg = float(delivered_masses_kg[-1])
                    collision_steps = int(rollout.collision_steps[k_i - 1, i])
                    ok = bool(
                        final_delivered_mass_kg >= float(args_cli.min_success_delivered_mass_kg)
                        and collision_steps == 0
                    )
                    bounds = detect_boundaries(
                        loads,
                        beds,
                        rollout.bucket_positions[:k_i, i, 2],
                        bed_min=1,
                    )
                    metadata: dict[str, Any] = {
                        "generated": 1,
                        "success": int(ok),
                        "split": plan_meta[i]["split"],
                        "peak_load": peak_load,
                        "peak_bed": peak_bed,
                        "in_bed_final": final_bed,
                        "peak_delivered_mass_kg": peak_delivered_mass_kg,
                        "final_delivered_mass_kg": final_delivered_mass_kg,
                        "min_success_delivered_mass_kg": float(args_cli.min_success_delivered_mass_kg),
                        "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
                        "success_metric": SUCCESS_METRIC_NAME,
                        "collision_steps": collision_steps,
                        "action_mode": str(raw_env.cfg.action_mode),
                        "dig_dpsi": float(plan_meta[i]["dig_dpsi"]),
                        "src_demos": plan_meta[i]["src"],
                    }
                    if bounds is not None:
                        metadata["dig_end"] = int(bounds.dig_end)
                        metadata["dump_end"] = int(bounds.dump_end)
                    stats.append({key: value for key, value in metadata.items() if key != "src_demos"})
                    if ok:
                        writer.add_demo(
                            DemoRecord(
                                obs=rollout.observations[: k_i + 1, i],
                                actions=rollout.actions[:k_i, i],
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
                                meta=metadata,
                            ),
                            filters=["successful", "gen", plan_meta[i]["split"]],
                        )
                        accepted += 1
                trials_done += batch
                batch_idx += 1
                print(f"[generate] batch={batch_idx} trials={trials_done} accepted={accepted}", flush=True)

            if accepted == 0:
                raise RuntimeError("No generated trial met the delivery acceptance criteria")

        out_dir = output_path.parent
        write_json_atomic(out_dir / "generate_summary.json", stats)
        print(f"[generate] accepted={accepted}/{trials_done} -> {output_path}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
