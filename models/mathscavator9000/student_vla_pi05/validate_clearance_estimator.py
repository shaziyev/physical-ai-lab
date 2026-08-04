"""Validate deployable LiDAR/FK clearance against privileged simulator truth."""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402, F401
from isaaclab.app import AppLauncher  # noqa: E402

from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    DEFAULT_TASK_CONFIG,
    DEFAULT_TEACHER_CHECKPOINT,
    LIDAR_AZIMUTH_BINS,
    LIDAR_CHANNELS,
    POLICY_HZ,
    RGB_HEIGHT,
    RGB_WIDTH,
    episode_length_s,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_config", default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", default="")
    parser.add_argument(
        "--teacher_checkpoint",
        default=str(DEFAULT_TEACHER_CHECKPOINT),
    )
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--horizon_s", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=1901)
    parser.add_argument("--output", required=True)
    parser.add_argument("--env_override", action="append", default=[])
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from robomimic.utils import file_utils as FileUtils  # noqa: E402

from data_pipeline.common.config_utils import load_task_config, parse_overrides  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import build_env_cfg  # noqa: E402
from models.mathscavator9000.student_bc_transformer.policy_utils import (  # noqa: E402
    capture_torch_rng_state,
    checkpoint_canonical_side,
    checkpoint_context,
    restore_torch_rng_state,
)
from models.mathscavator9000.student_bc_transformer.randomization import (  # noqa: E402
    apply_teacher_scene,
    sample_teacher_scene,
)
from models.mathscavator9000.student_bc_transformer.sensors import configure_student_sensors  # noqa: E402
from models.mathscavator9000.student_vla_pi05.clearance_estimator import estimate_clearance  # noqa: E402
from robots.mathscavator9000.constants import BED_RIM_Z  # noqa: E402
from robots.mathscavator9000.side_canonicalization import (  # noqa: E402
    canonicalize_observations,
    physicalize_actions,
)


def _obs_np(obs_dict: dict) -> np.ndarray:
    return obs_dict["policy"][0].detach().cpu().numpy().astype(np.float32)


def _stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


def main() -> None:
    if args_cli.episodes < 2:
        raise ValueError("--episodes must be at least 2")
    output = Path(args_cli.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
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
        rgb_width=RGB_WIDTH,
        rgb_height=RGB_HEIGHT,
        lidar_channels=LIDAR_CHANNELS,
        lidar_azimuth_bins=LIDAR_AZIMUTH_BINS,
    )
    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    zero_action = torch.zeros((1, 4), device=raw_env.device)
    env.reset()
    with torch.inference_mode():
        env.step(zero_action)
        env.step(zero_action)

    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.seed)
    scene_rng = np.random.default_rng(args_cli.seed)
    teacher, checkpoint = FileUtils.policy_from_checkpoint(
        ckpt_path=str(Path(args_cli.teacher_checkpoint).resolve()),
        device=torch.device(args_cli.device),
        verbose=False,
    )
    is_transformer, context = checkpoint_context(checkpoint)
    if not is_transformer:
        raise ValueError("teacher checkpoint is not a transformer")
    canonical_side = checkpoint_canonical_side(checkpoint)
    teacher_rng = capture_torch_rng_state()

    errors: list[float] = []
    ground_errors: list[float] = []
    bucket_errors: list[float] = []
    confidences: list[float] = []
    episodes: list[dict[str, object]] = []
    horizon_steps = int(round(float(args_cli.horizon_s) * POLICY_HZ))

    try:
        with torch.inference_mode():
            for episode in range(args_cli.episodes):
                env.reset()
                scene = sample_teacher_scene(scene_rng, episode)
                apply_teacher_scene(raw_env, scene)
                obs_dict, _ = env.reset()
                side = str(raw_env.truck_layout(0).side)
                restore_torch_rng_state(teacher_rng)
                teacher.start_episode()
                physical_obs = _obs_np(obs_dict)
                canonical_obs = canonicalize_observations(
                    physical_obs,
                    side,
                    canonical_side,
                )
                history = deque(
                    (canonical_obs.copy() for _ in range(context)),
                    maxlen=context,
                )
                episode_errors: list[float] = []
                for _step in range(horizon_steps):
                    estimate = estimate_clearance(raw_env)
                    truth_bucket_low = float(raw_env.states[0].bucket_low[2])
                    truth_clearance = truth_bucket_low - float(BED_RIM_Z)
                    estimated_clearance = float(estimate.clearance_m[0])
                    error = estimated_clearance - truth_clearance
                    errors.append(error)
                    episode_errors.append(error)
                    env_origin_z = float(
                        raw_env.scene.env_origins[0, 2].detach().cpu().item()
                    )
                    ground_errors.append(
                        float(estimate.ground_z_w_m[0]) - env_origin_z
                    )
                    bucket_errors.append(
                        float(estimate.bucket_low_z_w_m[0])
                        - (truth_bucket_low + env_origin_z)
                    )
                    confidences.append(float(estimate.ground_confidence[0]))

                    canonical_action = np.asarray(
                        teacher(
                            {
                                "flat": np.stack(
                                    history,
                                    axis=0,
                                ).astype(np.float32)
                            }
                        ),
                        dtype=np.float32,
                    ).reshape(-1)
                    teacher_rng = capture_torch_rng_state()
                    action = physicalize_actions(
                        np.clip(canonical_action, -1.0, 1.0)[None],
                        side,
                        canonical_side,
                    )[0]
                    obs_dict, _, terminated, truncated, _ = env.step(
                        torch.as_tensor(
                            action[None],
                            device=raw_env.device,
                            dtype=torch.float32,
                        )
                    )
                    restore_torch_rng_state(teacher_rng)
                    physical_obs = _obs_np(obs_dict)
                    canonical_obs = canonicalize_observations(
                        physical_obs,
                        side,
                        canonical_side,
                    )
                    history.append(canonical_obs.copy())
                    if bool(terminated[0]) or bool(truncated[0]):
                        break
                episodes.append(
                    {
                        "episode": episode,
                        "truck_side": side,
                        "ramp_elevation_m": float(scene.ramp_elevation_m),
                        "samples": len(episode_errors),
                        "clearance_mae_m": float(
                            np.mean(np.abs(episode_errors))
                        ),
                    }
                )
                print(
                    f"[clearance-test] episode={episode:02d} side={side} "
                    f"ramp={scene.ramp_elevation_m:.3f} "
                    f"mae={episodes[-1]['clearance_mae_m']:.4f}m",
                    flush=True,
                )
    finally:
        env.close()

    error_values = np.asarray(errors, dtype=np.float64)
    abs_errors = np.abs(error_values)
    confidence_values = np.asarray(confidences, dtype=np.float64)
    report = {
        "estimator_contract": (
            "bucket-low articulation FK plus dominant cab-LiDAR ground plane "
            "plus calibrated truck-rim height"
        ),
        "privileged_inputs_used_by_estimator": False,
        "episodes": episodes,
        "num_samples": int(error_values.size),
        "clearance_error_m": {
            "bias": float(np.mean(error_values)),
            "absolute": _stats(abs_errors),
        },
        "ground_error_m": _stats(
            np.abs(np.asarray(ground_errors, dtype=np.float64))
        ),
        "bucket_fk_error_m": _stats(
            np.abs(np.asarray(bucket_errors, dtype=np.float64))
        ),
        "ground_confidence": _stats(confidence_values),
        "acceptance_thresholds": {
            "clearance_p95_abs_error_m_max": 0.05,
            "clearance_max_abs_error_m_max": 0.10,
            "finite_fraction_min": 0.99,
        },
    }
    finite_fraction = float(np.mean(np.isfinite(error_values)))
    report["finite_fraction"] = finite_fraction
    report["passed"] = bool(
        finite_fraction >= 0.99
        and report["clearance_error_m"]["absolute"]["p95"] <= 0.05
        and report["clearance_error_m"]["absolute"]["max"] <= 0.10
    )
    temporary = output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(report, indent=2), flush=True)
    if not report["passed"]:
        raise RuntimeError("clearance estimator failed its accuracy gate")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
