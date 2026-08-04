"""Rollout evaluation for perception-student checkpoints."""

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

import h5py  # noqa: E402, F401
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
    TARGET_SUCCESS_DELIVERED_MASS_KG,
)
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    DEFAULT_TASK_CONFIG,
    POLICY_HZ,
    episode_length_s,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate perception-student checkpoints.")
    parser.add_argument("--task_config", default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", default="")
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--horizon_s", type=float, default=25.0)
    parser.add_argument("--partial_success_mass_kg", type=float, default=MIN_SUCCESS_DELIVERED_MASS_KG)
    parser.add_argument("--success_mass_kg", type=float, default=TARGET_SUCCESS_DELIVERED_MASS_KG)
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument(
        "--output",
        default=str(
            ROOT
            / "models"
            / "mathscavator9000"
            / "student_bc_transformer"
            / "eval"
            / "results.json"
        ),
    )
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
from robomimic.utils import obs_utils as ObsUtils  # noqa: E402

from data_pipeline.common.config_utils import (  # noqa: E402
    load_task_config,
    parse_overrides,
    write_json_atomic,
)
from data_pipeline.mathscavator9000.replay.replay_common import build_env_cfg  # noqa: E402
from models.mathscavator9000.student_bc_transformer import robomimic_extensions as _extensions  # noqa: E402, F401
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    student_proprio_from_teacher_obs,
)
from models.mathscavator9000.student_bc_transformer.policy_utils import checkpoint_config  # noqa: E402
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
from models.mathscavator9000.teacher_bc_transformer.eval_metrics import aggregate, episode_summary  # noqa: E402
from robots.mathscavator9000.constants import BED_RIM_Z  # noqa: E402


def _obs_np(obs_dict: dict) -> np.ndarray:
    return obs_dict["policy"][0].detach().cpu().numpy().astype(np.float32)


def _checkpoint_spec(checkpoint_dict: dict[str, Any]) -> dict[str, Any]:
    config = checkpoint_config(checkpoint_dict)
    transformer = config.get("algo", {}).get("transformer", {})
    if not bool(transformer.get("enabled", False)):
        raise ValueError("student checkpoint must use BC-Transformer")
    context = max(1, int(transformer.get("context_length", 1)))
    modality_groups = config.get("observation", {}).get("modalities", {}).get("obs", {})
    keys = [
        key
        for group in ("low_dim", "rgb", "depth", "scan")
        for key in modality_groups.get(group, [])
    ]
    if not keys:
        raise ValueError("student checkpoint has no observation keys")
    dataset = Path(str(config.get("train", {}).get("data", "")))
    if not dataset.is_file():
        raise FileNotFoundError(
            f"checkpoint training dataset is required to recover sensor shapes: {dataset}"
        )
    with h5py.File(dataset, "r") as source:
        data = source["data"]
        demo_name = sorted(name for name in data if name.startswith("demo_"))[0]
        obs = data[demo_name]["obs"]
        rgb_shape = tuple(obs["rgb"].shape[1:])
        scan_shape = tuple(obs["scan"].shape[1:])
        metadata = {str(key): data.attrs[key] for key in data.attrs}
    if len(rgb_shape) != 3 or rgb_shape[-1] != 3:
        raise ValueError(f"dataset RGB shape is invalid: {rgb_shape}")
    if len(scan_shape) != 3 or scan_shape[0] != 2:
        raise ValueError(f"dataset LiDAR shape is invalid: {scan_shape}")
    return {
        "context": context,
        "keys": keys,
        "dataset": str(dataset.resolve()),
        "rgb_height": int(rgb_shape[0]),
        "rgb_width": int(rgb_shape[1]),
        "lidar_channels": int(scan_shape[1]),
        "lidar_azimuth_bins": int(scan_shape[2]),
        "teacher_checkpoint": str(metadata.get("teacher_checkpoint", "")),
        "teacher_checkpoint_sha256": str(metadata.get("teacher_checkpoint_sha256", "")),
    }


def _student_obs(raw_env, obs_dict: dict, keys: list[str]) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    if "proprio" in keys:
        values["proprio"] = student_proprio_from_teacher_obs(_obs_np(obs_dict))
    if any(key in keys for key in ("rgb", "depth", "scan")):
        sensors = student_sensor_observations(raw_env, include_side_cameras=False)
        for key in ("rgb", "depth", "scan"):
            if key in keys:
                values[key] = sensors[key][0].detach().cpu().numpy()
    return values


def _metric_sample(raw_env, action: np.ndarray, previous_load: int) -> tuple[dict[str, float], int]:
    state = raw_env.states[0]
    dump_event = int(int(state.load) < int(previous_load) and bool(state.over_bed))
    return (
        {
            "load": float(state.load),
            "in_bed": float(state.in_bed),
            "delivered_mass_kg": float(state.delivered_mass_kg),
            "bucket_mass_kg": float(state.bucket_mass_kg),
            "bucket_z": float(state.bucket_pos[2]),
            "clearance": float(state.bucket_low[2] - BED_RIM_Z),
            "collision_steps": float(state.collision_steps),
            "dump_event": float(dump_event),
            "action_swing": float(action[0]),
            "action_boom": float(action[1]),
            "action_stick": float(action[2]),
            "action_bucket": float(action[3]),
            "joint_vel_boom": float(state.joint_vel[1]),
            "joint_pos_swing": float(state.joint_pos[0]),
            "joint_pos_bucket": float(state.joint_pos[3]),
        },
        int(state.load),
    )


def _evaluate_checkpoint(env, checkpoint: str, device: torch.device) -> dict[str, Any]:
    raw_env = env.unwrapped
    # Reset stochastic GMM sampling after renderer warm-up and before every
    # checkpoint so sweep results do not depend on checkpoint order.
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.seed)
    policy, checkpoint_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=checkpoint,
        device=device,
        verbose=False,
    )
    spec = _checkpoint_spec(checkpoint_dict)
    actual_sensor_spec = {
        "rgb_height": int(raw_env.cfg.cab_cam.height),
        "rgb_width": int(raw_env.cfg.cab_cam.width),
        "lidar_channels": int(raw_env.cfg.cab_lidar.pattern_cfg.channels),
        "lidar_azimuth_bins": int(
            round(360.0 / float(raw_env.cfg.cab_lidar.pattern_cfg.horizontal_res))
        ),
    }
    requested_sensor_spec = {
        key: int(spec[key])
        for key in actual_sensor_spec
    }
    if requested_sensor_spec != actual_sensor_spec:
        raise ValueError(
            "all checkpoints in one evaluation must share sensor shapes: "
            f"checkpoint={requested_sensor_spec}, env={actual_sensor_spec}"
        )
    context = int(spec["context"])
    keys = list(spec["keys"])
    scene_rng = np.random.default_rng(int(args_cli.seed))
    episodes: list[dict[str, Any]] = []
    horizon_steps = max(1, int(round(float(args_cli.horizon_s) * POLICY_HZ)))
    print(
        f"[student-eval] checkpoint={checkpoint} context={context} keys={keys}",
        flush=True,
    )

    with torch.inference_mode():
        for episode_index in range(int(args_cli.num_episodes)):
            scene = sample_teacher_scene(scene_rng, episode_index)
            apply_teacher_scene(raw_env, scene)
            obs_dict, _ = env.reset()
            if str(raw_env.truck_layout(0).side) != scene.truck_side:
                raise RuntimeError("applied truck side does not match sampled scene")
            policy.start_episode()
            current = _student_obs(raw_env, obs_dict, keys)
            histories = {
                key: deque(
                    (current[key].copy() for _ in range(context)),
                    maxlen=context,
                )
                for key in keys
            }
            samples: list[dict[str, float]] = []
            previous_load = int(raw_env.states[0].load)

            for _step in range(horizon_steps):
                policy_obs = {
                    key: np.stack(list(history), axis=0)
                    for key, history in histories.items()
                }
                processed = ObsUtils.process_obs_dict(policy_obs)
                action = np.asarray(policy(ob=processed), dtype=np.float32).reshape(-1)
                if action.shape != (4,):
                    raise ValueError(f"student action shape must be (4,), got {action.shape}")
                action = np.clip(action, -1.0, 1.0)
                obs_dict, _, terminated, truncated, _ = env.step(
                    torch.as_tensor(action[None], device=raw_env.device, dtype=torch.float32)
                )
                sample, previous_load = _metric_sample(raw_env, action, previous_load)
                samples.append(sample)
                current = _student_obs(raw_env, obs_dict, keys)
                for key in keys:
                    histories[key].append(current[key].copy())
                if bool(terminated[0]) or bool(truncated[0]):
                    break

            summary = episode_summary(
                samples,
                partial_success_mass_kg=args_cli.partial_success_mass_kg,
                success_mass_kg=args_cli.success_mass_kg,
            )
            summary.update(scene_sample_metadata(scene))
            episodes.append(summary)
            print(
                f"[student-eval] ep={episode_index:03d} side={scene.truck_side} "
                f"success={int(summary['success'])} "
                f"return={int(summary.get('return_completed', False))} "
                f"cycle={int(summary.get('cycle_success', False))} "
                f"mass={summary['final_delivered_mass_kg']:.1f}kg "
                f"collision_steps={summary['collision_steps']}",
                flush=True,
            )

    result = aggregate(
        checkpoint=str(Path(checkpoint).resolve()),
        transformer=True,
        context=context,
        episodes=episodes,
    )
    result.update(
        {
            "student_observation_keys": keys,
            "student_training_dataset": spec["dataset"],
            "teacher_checkpoint": spec["teacher_checkpoint"],
            "teacher_checkpoint_sha256": spec["teacher_checkpoint_sha256"],
            "geometry_randomization": geometry_randomization_contract(),
        }
    )
    return result


def main() -> None:
    if int(args_cli.num_episodes) <= 0:
        raise ValueError("--num_episodes must be positive")
    if float(args_cli.horizon_s) <= 0.0:
        raise ValueError("--horizon_s must be positive")
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)

    # All checkpoints in a single invocation must share sensor dimensions.
    first_path = str(Path(args_cli.checkpoint[0]).resolve())
    first_dict = torch.load(
        first_path,
        map_location="cpu",
        weights_only=False,
    )
    first_spec = _checkpoint_spec(first_dict)
    del first_dict

    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    env_cfg = build_env_cfg(
        task_cfg,
        task_name,
        1,
        episode_length_s(args_cli.horizon_s),
        int(args_cli.seed),
        str(args_cli.device),
        parse_overrides(args_cli.env_override),
    )
    env_cfg.reset_joint_noise = 0.0
    configure_student_sensors(
        env_cfg,
        rgb_width=first_spec["rgb_width"],
        rgb_height=first_spec["rgb_height"],
        lidar_channels=first_spec["lidar_channels"],
        lidar_azimuth_bins=first_spec["lidar_azimuth_bins"],
        enable_side_cameras=False,
    )
    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    zero_action = torch.zeros((1, 4), device=raw_env.device, dtype=torch.float32)
    results: list[dict[str, Any]] = []
    try:
        # One unrecorded renderer/ray-caster warm-up, then all evaluation
        # episodes begin from a clean reset and retain the teacher's horizon.
        env.reset()
        with torch.inference_mode():
            env.step(zero_action)
            env.step(zero_action)
        for checkpoint in args_cli.checkpoint:
            path = str(Path(checkpoint).resolve())
            result = _evaluate_checkpoint(env, path, torch.device(args_cli.device))
            results.append(result)
            print(
                f"[student-eval] summary success={result['success_rate']:.3f} "
                f"return={result['return_completion_rate']:.3f} "
                f"cycle={result['cycle_success_rate']:.3f} "
                f"mass={result['mean_final_delivered_mass_kg']:.1f}kg",
                flush=True,
            )
    finally:
        env.close()

    write_json_atomic(
        args_cli.output,
        {
            "results": results,
            "evaluation_seed": int(args_cli.seed),
            "num_episodes": int(args_cli.num_episodes),
            "geometry_randomization": geometry_randomization_contract(),
        },
    )
    print(f"[student-eval] wrote {Path(args_cli.output).resolve()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
