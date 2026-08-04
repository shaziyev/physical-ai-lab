"""Collect RGB-D/LiDAR demonstrations labeled by the privileged teacher."""

from __future__ import annotations

import argparse
import importlib
import random
import sys
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# Import before AppLauncher; this avoids Kit's bundled dependency path from
# shadowing the working h5py installation.
import h5py  # noqa: E402, F401
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
    TARGET_SUCCESS_DELIVERED_MASS_KG,
)
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_TASK_CONFIG,
    DEFAULT_TEACHER_CHECKPOINT,
    LIDAR_AZIMUTH_BINS,
    LIDAR_CHANNELS,
    POLICY_HZ,
    RGB_HEIGHT,
    RGB_WIDTH,
    STUDENT_OBS_SCHEMA_VERSION,
    episode_length_s,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distill the privileged BC-Transformer into synchronized sensor demonstrations."
    )
    parser.add_argument("--task_config", default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", default="")
    parser.add_argument("--teacher_checkpoint", default=str(DEFAULT_TEACHER_CHECKPOINT))
    parser.add_argument("--output", default=str(DEFAULT_DATASET))
    parser.add_argument("--target_demos", type=int, default=10)
    parser.add_argument("--max_attempts", type=int, default=0)
    parser.add_argument("--horizon_s", type=float, default=25.0)
    parser.add_argument("--accept", choices=("cycle", "success", "all"), default="cycle")
    parser.add_argument("--partial_success_mass_kg", type=float, default=MIN_SUCCESS_DELIVERED_MASS_KG)
    parser.add_argument("--success_mass_kg", type=float, default=TARGET_SUCCESS_DELIVERED_MASS_KG)
    parser.add_argument("--valid_fraction", type=float, default=0.1)
    parser.add_argument("--rgb_width", type=int, default=RGB_WIDTH)
    parser.add_argument("--rgb_height", type=int, default=RGB_HEIGHT)
    parser.add_argument("--lidar_channels", type=int, default=LIDAR_CHANNELS)
    parser.add_argument("--lidar_azimuth_bins", type=int, default=LIDAR_AZIMUTH_BINS)
    parser.add_argument(
        "--action_noise_probability",
        type=float,
        default=0.0,
        help="Per-step probability of executing a noisy action while retaining the clean teacher label.",
    )
    parser.add_argument("--action_noise_std", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--env_override", action="append", default=[])
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from robomimic.utils import file_utils as FileUtils  # noqa: E402

from data_pipeline.common.config_utils import load_task_config, parse_overrides  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import build_env_cfg  # noqa: E402
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    sensor_contract,
    sha256_file,
    student_proprio_from_teacher_obs,
)
from models.mathscavator9000.student_bc_transformer.dataset_io import EpisodeBuffer, StudentDatasetWriter  # noqa: E402
from models.mathscavator9000.student_bc_transformer.policy_utils import (  # noqa: E402
    capture_torch_rng_state,
    checkpoint_canonical_side,
    checkpoint_config,
    checkpoint_context,
    restore_torch_rng_state,
)
from models.mathscavator9000.student_bc_transformer.randomization import (  # noqa: E402
    apply_teacher_scene,
    geometry_randomization_contract,
    sample_teacher_scene,
    scene_sample_metadata,
)
from models.mathscavator9000.student_bc_transformer.sensors import (  # noqa: E402
    configure_student_sensors,
    student_sensor_observations,
)
from models.mathscavator9000.teacher_bc_transformer.eval_metrics import episode_summary  # noqa: E402
from robots.mathscavator9000.constants import BED_RIM_Z  # noqa: E402
from robots.mathscavator9000.sensors import load_mount  # noqa: E402
from robots.mathscavator9000.side_canonicalization import (  # noqa: E402
    canonicalization_metadata,
    canonicalize_observations,
    physicalize_actions,
)


def _validate_args(args: argparse.Namespace) -> None:
    if not Path(args.teacher_checkpoint).is_file():
        raise FileNotFoundError(f"teacher checkpoint not found: {args.teacher_checkpoint}")
    if int(args.target_demos) < 2:
        raise ValueError("--target_demos must be at least 2 so train/valid splitting is possible")
    if float(args.horizon_s) <= 0.0:
        raise ValueError("--horizon_s must be positive")
    if not 0.0 <= float(args.valid_fraction) < 1.0:
        raise ValueError("--valid_fraction must be in [0, 1)")
    if not 0.0 <= float(args.action_noise_probability) <= 1.0:
        raise ValueError("--action_noise_probability must be in [0, 1]")
    for key in ("rgb_width", "rgb_height", "lidar_channels", "lidar_azimuth_bins"):
        if int(getattr(args, key)) <= 0:
            raise ValueError(f"--{key} must be positive")


def _obs_np(obs_dict: dict) -> np.ndarray:
    return obs_dict["policy"][0].detach().cpu().numpy().astype(np.float32)


def _sample_metrics(raw_env, physical_action: np.ndarray, previous_load: int) -> tuple[dict[str, float], int]:
    state = raw_env.states[0]
    dump_event = int(int(state.load) < int(previous_load) and bool(state.over_bed))
    sample = {
        "load": float(state.load),
        "in_bed": float(state.in_bed),
        "delivered_mass_kg": float(state.delivered_mass_kg),
        "bucket_mass_kg": float(state.bucket_mass_kg),
        "bucket_z": float(state.bucket_pos[2]),
        "clearance": float(state.bucket_low[2] - BED_RIM_Z),
        "collision_steps": float(state.collision_steps),
        "dump_event": float(dump_event),
        "action_swing": float(physical_action[0]),
        "action_boom": float(physical_action[1]),
        "action_stick": float(physical_action[2]),
        "action_bucket": float(physical_action[3]),
        "joint_vel_boom": float(state.joint_vel[1]),
        "joint_pos_swing": float(state.joint_pos[0]),
        "joint_pos_bucket": float(state.joint_pos[3]),
    }
    return sample, int(state.load)


def _accept(summary: dict[str, Any], mode: str) -> bool:
    if mode == "all":
        return True
    if mode == "success":
        return bool(summary["success"])
    return bool(summary.get("cycle_success", False))


def main() -> None:
    _validate_args(args_cli)
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)

    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    overrides = parse_overrides(args_cli.env_override)
    env_cfg = build_env_cfg(
        task_cfg,
        task_name,
        1,
        episode_length_s(args_cli.horizon_s),
        int(args_cli.seed),
        str(args_cli.device),
        overrides,
    )
    env_cfg.reset_joint_noise = 0.0
    configure_student_sensors(
        env_cfg,
        rgb_width=args_cli.rgb_width,
        rgb_height=args_cli.rgb_height,
        lidar_channels=args_cli.lidar_channels,
        lidar_azimuth_bins=args_cli.lidar_azimuth_bins,
    )
    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    zero_action = torch.zeros((1, 4), device=raw_env.device, dtype=torch.float32)

    # Warm the renderer and ray caster before fixing the teacher's RNG stream.
    # These steps never enter a recorded episode or policy history.
    env.reset()
    with torch.inference_mode():
        env.step(zero_action)
        env.step(zero_action)

    # Match teacher evaluation exactly: Isaac scene construction consumes
    # Torch RNG state, and sensor warmup may do the same. Reseed immediately
    # before loading and sampling the GMM policy.
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.seed)
    scene_rng = np.random.default_rng(args_cli.seed)
    noise_rng = np.random.default_rng(args_cli.seed + 1)

    teacher_path = Path(args_cli.teacher_checkpoint).resolve()
    teacher, checkpoint_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=str(teacher_path),
        device=torch.device(args_cli.device),
        verbose=False,
    )
    is_transformer, context = checkpoint_context(checkpoint_dict)
    if not is_transformer:
        raise ValueError("selected teacher checkpoint is not a transformer")
    canonical_side = checkpoint_canonical_side(checkpoint_dict)
    teacher_rng_state = capture_torch_rng_state()
    teacher_hash = sha256_file(teacher_path)
    checkpoint_cfg = checkpoint_config(checkpoint_dict)
    env_args = {
        "env_name": task_name,
        "type": 1,
        "env_kwargs": {
            "student_observation_schema_version": STUDENT_OBS_SCHEMA_VERSION,
            "student_observation_coordinate_frame": "physical_machine",
            "student_action_coordinate_frame": "physical_machine",
            "sensor_contract": sensor_contract(
                rgb_width=args_cli.rgb_width,
                rgb_height=args_cli.rgb_height,
                lidar_channels=args_cli.lidar_channels,
                lidar_azimuth_bins=args_cli.lidar_azimuth_bins,
            ),
        },
    }
    visual_domain_randomization = {
        "collection": "none_clean_render",
        "front_depth_domain": "teacher_task_scene",
        "lidar_domain": "teacher_task_ground_truck_grains_only",
        "training": "color_crop",
    }
    root_metadata = {
        "env_args": env_args,
        "action_mode": str(raw_env.cfg.action_mode),
        "action_contract": "clean_physical_teacher_command",
        "array_coordinate_frame": "physical_machine",
        "student_observation_coordinate_frame": "physical_machine",
        "student_action_coordinate_frame": "physical_machine",
        "teacher_obs_coordinate_frame": "canonical_left",
        "teacher_side_canonicalization": canonicalization_metadata(canonical_side),
        "teacher_checkpoint": str(teacher_path),
        "teacher_checkpoint_sha256": teacher_hash,
        "teacher_context_length": int(context),
        "teacher_training_dataset": str(checkpoint_cfg.get("train", {}).get("data", "")),
        "sensor_contract": sensor_contract(
            rgb_width=args_cli.rgb_width,
            rgb_height=args_cli.rgb_height,
            lidar_channels=args_cli.lidar_channels,
            lidar_azimuth_bins=args_cli.lidar_azimuth_bins,
        ),
        "side_camera_mounts": load_mount()["side_cameras"],
        "geometry_randomization": geometry_randomization_contract(),
        "visual_domain_randomization": visual_domain_randomization,
        "action_noise_probability": float(args_cli.action_noise_probability),
        "action_noise_std": float(args_cli.action_noise_std),
        "sensor_warmup_steps_before_collection": 2,
    }
    max_attempts = int(args_cli.max_attempts) or max(10, 3 * int(args_cli.target_demos))
    horizon_steps = max(1, int(round(float(args_cli.horizon_s) * POLICY_HZ)))
    accepted = 0
    accepted_by_side = {"left": 0, "right": 0}
    side_quota = {
        "left": (int(args_cli.target_demos) + 1) // 2,
        "right": int(args_cli.target_demos) // 2,
    }
    attempts = 0

    print(
        f"[student-collect] teacher={teacher_path} sha256={teacher_hash[:12]} "
        f"context={context} target={args_cli.target_demos} accept={args_cli.accept}",
        flush=True,
    )
    print(
        "[student-collect] geometry=teacher exact: alternating sides, truck pose defaults, "
        "ramp +/-0.25 m; bed/pile randomization disabled",
        flush=True,
    )

    try:
        with StudentDatasetWriter(
            args_cli.output,
            root_metadata=root_metadata,
            valid_fraction=args_cli.valid_fraction,
        ) as writer, torch.inference_mode():
            while accepted < int(args_cli.target_demos) and attempts < max_attempts:
                # Mirror teacher evaluation: reset the current scene, apply the
                # sampled layout, then reset robot/material state again.
                env.reset()
                scene = sample_teacher_scene(scene_rng, attempts)
                apply_teacher_scene(raw_env, scene)
                obs_dict, _ = env.reset()
                physical_side = str(raw_env.truck_layout(0).side)
                if physical_side != scene.truck_side:
                    raise RuntimeError(
                        f"scene side mismatch: requested={scene.truck_side}, actual={physical_side}"
                    )
                restore_torch_rng_state(teacher_rng_state)
                teacher.start_episode()
                physical_obs = _obs_np(obs_dict)
                teacher_obs = canonicalize_observations(
                    physical_obs,
                    physical_side,
                    canonical_side,
                )
                history = deque(
                    (teacher_obs.copy() for _ in range(context)),
                    maxlen=context,
                )
                buffer = EpisodeBuffer()
                metric_samples: list[dict[str, float]] = []
                previous_load = int(raw_env.states[0].load)
                for _step in range(horizon_steps):
                    clean_canonical_action = np.asarray(
                        teacher({"flat": np.stack(history, axis=0).astype(np.float32)}),
                        dtype=np.float32,
                    ).reshape(-1)
                    teacher_rng_state = capture_torch_rng_state()
                    if clean_canonical_action.shape != (4,):
                        raise ValueError(
                            f"teacher action shape must be (4,), got {clean_canonical_action.shape}"
                        )
                    clean_canonical_action = np.clip(clean_canonical_action, -1.0, 1.0)
                    clean_action = physicalize_actions(
                        clean_canonical_action[None],
                        physical_side,
                        canonical_side,
                    )[0]
                    executed_action = clean_action.copy()
                    if noise_rng.random() < float(args_cli.action_noise_probability):
                        executed_action += noise_rng.normal(
                            0.0,
                            float(args_cli.action_noise_std),
                            size=4,
                        ).astype(np.float32)
                    executed_action = np.clip(executed_action, -1.0, 1.0)

                    # Capture all modalities from the same pre-action state,
                    # after advancing and snapshotting the teacher's stochastic
                    # GMM stream. Renderer work therefore cannot perturb the
                    # current or next teacher action.
                    sensors = student_sensor_observations(raw_env)
                    rgb = sensors["rgb"][0].detach().cpu().numpy()
                    rgb_left = sensors["rgb_left"][0].detach().cpu().numpy()
                    rgb_right = sensors["rgb_right"][0].detach().cpu().numpy()
                    state = raw_env.states[0]
                    buffer.append(
                        proprio=student_proprio_from_teacher_obs(physical_obs),
                        rgb=rgb,
                        rgb_left=rgb_left,
                        rgb_right=rgb_right,
                        depth=sensors["depth"][0].detach().cpu().numpy(),
                        scan=sensors["scan"][0].detach().cpu().numpy(),
                        teacher_obs=teacher_obs,
                        action=clean_action,
                        action_executed=executed_action,
                        delivered_mass_kg=float(state.delivered_mass_kg),
                        bucket_mass_kg=float(state.bucket_mass_kg),
                        collision_steps=int(state.collision_steps),
                    )
                    action_tensor = torch.as_tensor(
                        executed_action[None],
                        device=raw_env.device,
                        dtype=torch.float32,
                    )
                    obs_dict, _, terminated, truncated, _ = env.step(action_tensor)
                    restore_torch_rng_state(teacher_rng_state)
                    sample, previous_load = _sample_metrics(
                        raw_env,
                        executed_action,
                        previous_load,
                    )
                    metric_samples.append(sample)
                    physical_obs = _obs_np(obs_dict)
                    teacher_obs = canonicalize_observations(
                        physical_obs,
                        physical_side,
                        canonical_side,
                    )
                    history.append(teacher_obs.copy())
                    if bool(terminated[0]) or bool(truncated[0]):
                        break

                summary = episode_summary(
                    metric_samples,
                    partial_success_mass_kg=args_cli.partial_success_mass_kg,
                    success_mass_kg=args_cli.success_mass_kg,
                )
                scene_metadata = scene_sample_metadata(scene)
                meets_quality = _accept(summary, args_cli.accept)
                has_side_quota = accepted_by_side[physical_side] < side_quota[physical_side]
                keep = meets_quality and has_side_quota
                print(
                    f"[student-collect] attempt={attempts:04d} side={physical_side} "
                    f"keep={int(keep)} quality={int(meets_quality)} quota={int(has_side_quota)} "
                    f"success={int(summary['success'])} "
                    f"cycle={int(summary.get('cycle_success', False))} "
                    f"mass={summary['final_delivered_mass_kg']:.1f}kg steps={len(buffer)}",
                    flush=True,
                )
                if keep:
                    writer.add_episode(
                        buffer,
                        episode_metadata={
                            "attempt_index": int(attempts),
                            **scene_metadata,
                            "metrics": summary,
                        },
                    )
                    accepted += 1
                    accepted_by_side[physical_side] += 1
                attempts += 1

            if accepted < int(args_cli.target_demos):
                raise RuntimeError(
                    f"collected {accepted}/{args_cli.target_demos} accepted demos "
                    f"after {attempts} attempts; increase --max_attempts"
                )
    finally:
        env.close()

    print(
        f"[student-collect] published {accepted} demos {accepted_by_side} "
        f"to {Path(args_cli.output).resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
