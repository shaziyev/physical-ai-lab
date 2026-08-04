"""Rollout evaluator for robomimic excavator BC checkpoints."""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
DEFAULT_OUTPUT = (
    ROOT
    / "models"
    / "mathscavator9000"
    / "teacher_bc_transformer"
    / "eval"
    / "eval_results.json"
)
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402, F401
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
    SUCCESS_METRIC_NAME,
    SUCCESS_METRIC_SCHEMA_VERSION,
    TARGET_SUCCESS_DELIVERED_MASS_KG,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate robomimic checkpoints in the excavator env.")
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--horizon_s", type=float, default=25.0)
    parser.add_argument("--reset_joint_noise", type=float, default=0.0)
    parser.add_argument(
        "--legacy_v3_contract",
        action="store_true",
        help=(
            "Evaluate a v3 checkpoint with raw rate actions, EMA alpha 0.58, "
            "and its original 45-second episode-progress denominator."
        ),
    )
    parser.add_argument(
        "--smooth_boom",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Apply additional causal policy-side boom smoothing (disabled by default). "
            "V4 checkpoints already imitate EMA-filtered executed actions, so enabling "
            "this filter can suppress task motion."
        ),
    )
    parser.add_argument("--boom_smoothing_alpha", type=float, default=0.75)
    parser.add_argument("--boom_slew_per_step", type=float, default=0.08)
    parser.add_argument("--boom_deadband", type=float, default=0.02)
    parser.add_argument(
        "--side_canonicalization",
        choices=("auto", "none", "left"),
        default="auto",
        help=(
            "Canonical policy frame. 'auto' reads the versioned contract from "
            "the checkpoint dataset metadata (default)."
        ),
    )
    parser.add_argument(
        "--randomize_scene",
        action="store_true",
        help=(
            "Evaluate balanced left/right truck layouts with the same truck-pose "
            "and ramp-elevation randomization used for Mimic production."
        ),
    )
    parser.add_argument(
        "--ramp_elevation_range_m",
        type=float,
        default=0.25,
        help="Symmetric ramp elevation range used with --randomize_scene (default: +/-0.25 m).",
    )
    parser.add_argument(
        "--partial_success_mass_kg",
        type=float,
        default=MIN_SUCCESS_DELIVERED_MASS_KG,
        help="Final retained bed mass for partial success (default: 500 kg).",
    )
    parser.add_argument(
        "--success_mass_kg",
        type=float,
        default=TARGET_SUCCESS_DELIVERED_MASS_KG,
        help="Final retained bed mass for target success (default: 1000 kg).",
    )
    parser.add_argument(
        "--max_spillage_ratio",
        type=float,
        default=None,
        help=(
            "Optional strict upper bound on the retained-load spillage "
            "proxy; e.g. 0.2 requires spillage <20%%."
        ),
    )
    parser.add_argument("--env_override", action="append", default=[])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--video_dir",
        type=str,
        default="",
        help="Optional directory for one 960x540 cab-view MP4 per rollout episode.",
    )
    parser.add_argument(
        "--video_episode",
        action="append",
        type=int,
        default=[],
        help=(
            "Optional zero-based episode index to record; repeat for multiple "
            "indices. All episodes still run sequentially so simulator reset "
            "history and outcomes remain reproducible."
        ),
    )
    parser.add_argument(
        "--video_fps",
        type=float,
        default=10.0,
        help="Recorded MP4 frame rate; one frame is captured per 10 Hz policy step.",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
if args_cli.video_dir:
    args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from robomimic.utils import file_utils as FileUtils  # noqa: E402

from data_pipeline.common.config_utils import (  # noqa: E402
    load_task_config,
    parse_overrides,
    validate_fraction,
    validate_nonnegative,
    validate_positive,
    write_json_atomic,
)
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env  # noqa: E402
from data_pipeline.mathscavator9000.transforms.dataset_io import OBS_KEY  # noqa: E402
from models.mathscavator9000.teacher_bc_transformer.eval_metrics import aggregate, episode_summary  # noqa: E402
from robots.komatsu_hd785.truck_layout import sample_truck_layout  # noqa: E402
from robots.mathscavator9000.constants import BED_RIM_Z, POLICY_HZ  # noqa: E402
from robots.mathscavator9000.ramp_layout import (  # noqa: E402
    sample_ramp_elevation,
    validate_ramp_elevation_range,
)
from robots.mathscavator9000.sensors import browser_rgb  # noqa: E402
from robots.mathscavator9000.side_canonicalization import (  # noqa: E402
    canonicalize_observations,
    physicalize_actions,
    validate_canonicalization_metadata,
)


def _checkpoint_config(ckpt_dict: dict[str, Any]) -> dict[str, Any]:
    raw_cfg = ckpt_dict.get("config", {})
    if isinstance(raw_cfg, str):
        return json.loads(raw_cfg)
    elif hasattr(raw_cfg, "to_dict"):
        return raw_cfg.to_dict()
    else:
        return dict(raw_cfg)


def _checkpoint_context(ckpt_dict: dict[str, Any]) -> tuple[bool, int]:
    cfg = _checkpoint_config(ckpt_dict)
    transformer = cfg.get("algo", {}).get("transformer", {})
    enabled = bool(transformer.get("enabled", False))
    context = int(transformer.get("context_length", 1)) if enabled else 1
    return enabled, max(context, 1)


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        parsed = json.loads(value)
        return dict(parsed) if isinstance(parsed, dict) else {}
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    return dict(value) if isinstance(value, dict) else {}


def _checkpoint_canonical_side(ckpt_dict: dict[str, Any], requested: str) -> str | None:
    """Resolve canonical-side inference from CLI or checkpoint provenance."""

    requested = str(requested).strip().lower()
    if requested == "none":
        return None
    if requested == "left":
        return "left"
    if requested != "auto":
        raise ValueError(f"unsupported side canonicalization request: {requested!r}")

    env_metadata = _mapping(ckpt_dict.get("env_metadata", {}))
    env_kwargs = _mapping(env_metadata.get("env_kwargs", {}))
    if int(env_kwargs.get("side_canonicalization_version", 0)) > 0:
        return validate_canonicalization_metadata(env_kwargs)

    # Older robomimic builds do not always preserve custom env_kwargs in the
    # checkpoint. Fall back to the configured training dataset when available.
    cfg = _checkpoint_config(ckpt_dict)
    dataset_path = Path(str(cfg.get("train", {}).get("data", "")))
    if dataset_path.is_file():
        with h5py.File(dataset_path, "r") as hdf5_file:
            data = hdf5_file.get("data")
            if data is not None and int(data.attrs.get("side_canonicalization_version", 0)) > 0:
                metadata = {str(key): data.attrs[key] for key in data.attrs}
                return validate_canonicalization_metadata(metadata)
    return None


def _obs_np(obs_dict: dict) -> np.ndarray:
    return obs_dict["policy"][0].detach().cpu().numpy().astype(np.float32)


def _video_frame(
    raw_env,
    *,
    episode: int,
    side: str,
    step: int,
    delivered_mass_kg: float,
    collision_steps: int,
) -> np.ndarray:
    """Capture and annotate the cab camera without retaining frames in memory."""

    rgb = browser_rgb(raw_env)[0].detach().cpu().numpy()
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), (10, 16, 22), -1)
    label = (
        f"EP {episode + 1:02d}  {side.upper()}  "
        f"t={step / float(POLICY_HZ):04.1f}s  "
        f"bed={delivered_mass_kg:6.0f}kg  contact={collision_steps}"
    )
    cv2.putText(
        frame,
        label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 241, 247),
        2,
        cv2.LINE_AA,
    )
    return np.ascontiguousarray(frame)


def _run_checkpoint(
    env,
    checkpoint: str,
    device: torch.device,
    num_episodes: int,
    horizon_steps: int,
    seed: int,
    partial_success_mass_kg: float,
    success_mass_kg: float,
    max_spillage_ratio: float | None,
    randomize_scene: bool,
    ramp_elevation_range_m: float,
    video_dir: Path | None,
    video_episode_indices: set[int] | None,
    video_fps: float,
    smooth_boom: bool,
    boom_smoothing_alpha: float,
    boom_slew_per_step: float,
    boom_deadband: float,
    side_canonicalization: str,
) -> dict[str, Any]:
    raw_env = env.unwrapped
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    scene_rng = np.random.default_rng(seed)
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=checkpoint, device=device, verbose=False)
    is_transformer, context = _checkpoint_context(ckpt_dict)
    canonical_side = _checkpoint_canonical_side(ckpt_dict, side_canonicalization)
    print(
        f"[eval] checkpoint={checkpoint} transformer={is_transformer} "
        f"context_length={context} canonical_side={canonical_side or 'none'}",
        flush=True,
    )
    episodes: list[dict[str, Any]] = []

    with torch.inference_mode():
        for ep in range(int(num_episodes)):
            obs_dict, _ = env.reset()
            scene: dict[str, Any] = {"scene_randomized": False}
            if randomize_scene:
                # Exact alternation avoids the categorical side bias that can
                # arise when invalid layouts are re-sampled.
                side = "left" if ep % 2 == 0 else "right"
                layout = sample_truck_layout(scene_rng, sides=(side,))
                ramp_elevation_m = sample_ramp_elevation(
                    scene_rng,
                    range_m=ramp_elevation_range_m,
                )
                raw_env.set_ramp_elevation(ramp_elevation_m)
                raw_env.set_truck_layout(layout)
                # Reset robot/material state after moving the static scene.
                obs_dict, _ = env.reset()
                scene = {
                    "scene_randomized": True,
                    **layout.to_dict(),
                    "ramp_elevation_m": float(ramp_elevation_m),
                }
            physical_side = str(raw_env.truck_layout(0).side)
            policy.start_episode()
            obs = _obs_np(obs_dict)
            if canonical_side is not None:
                obs = canonicalize_observations(obs, physical_side, canonical_side)
            history = deque([obs.copy() for _ in range(context)], maxlen=context)
            boom_low_pass = 0.0
            boom_command = 0.0
            prev_load = int(raw_env.states[0].load)
            samples: list[dict[str, float]] = []
            writer = None
            video_path = None
            temp_video_path = None
            if video_dir is not None and (
                video_episode_indices is None or ep in video_episode_indices
            ):
                checkpoint_video_dir = video_dir / Path(checkpoint).stem
                checkpoint_video_dir.mkdir(parents=True, exist_ok=True)
                side_slug = str(scene.get("truck_side", "nominal"))
                video_path = checkpoint_video_dir / f"episode_{ep:03d}_{side_slug}.mp4"
                temp_video_path = checkpoint_video_dir / f".episode_{ep:03d}_{side_slug}.tmp.mp4"

            for step in range(int(horizon_steps)):
                if is_transformer:
                    policy_obs = {OBS_KEY: np.stack(history, axis=0).astype(np.float32)}
                else:
                    policy_obs = {OBS_KEY: obs.astype(np.float32)}
                action_np = np.asarray(policy(policy_obs), dtype=np.float32).reshape(1, -1).copy()
                raw_action_np = action_np.copy()
                if smooth_boom:
                    boom_raw = float(action_np[0, 1])
                    boom_low_pass = (
                        float(boom_smoothing_alpha) * boom_low_pass
                        + (1.0 - float(boom_smoothing_alpha)) * boom_raw
                    )
                    desired_boom = 0.0 if abs(boom_low_pass) < float(boom_deadband) else boom_low_pass
                    boom_command += float(
                        np.clip(
                            desired_boom - boom_command,
                            -float(boom_slew_per_step),
                            float(boom_slew_per_step),
                        )
                    )
                    action_np[0, 1] = np.float32(np.clip(boom_command, -1.0, 1.0))
                physical_action_np = (
                    physicalize_actions(action_np, physical_side, canonical_side)
                    if canonical_side is not None
                    else action_np
                )
                physical_action_np = np.clip(physical_action_np, -1.0, 1.0)
                action = torch.as_tensor(physical_action_np, device=raw_env.device, dtype=torch.float32)
                obs_dict, _, terminated, truncated, _ = env.step(action)
                obs = _obs_np(obs_dict)
                if canonical_side is not None:
                    obs = canonicalize_observations(obs, physical_side, canonical_side)
                if is_transformer:
                    history.append(obs.copy())

                s = raw_env.states[0]
                dump_event = int(int(s.load) < prev_load and bool(s.over_bed))
                prev_load = int(s.load)
                samples.append(
                    {
                        "load": float(s.load),
                        "in_bed": float(s.in_bed),
                        "delivered_mass_kg": float(s.delivered_mass_kg),
                        "bucket_mass_kg": float(s.bucket_mass_kg),
                        "bucket_z": float(s.bucket_pos[2]),
                        "clearance": float(s.bucket_low[2] - BED_RIM_Z),
                        "collision_steps": float(s.collision_steps),
                        "dump_event": float(dump_event),
                        "raw_action_boom": float(raw_action_np[0, 1]),
                        "action_swing": float(physical_action_np[0, 0]),
                        "action_boom": float(physical_action_np[0, 1]),
                        "action_stick": float(physical_action_np[0, 2]),
                        "action_bucket": float(physical_action_np[0, 3]),
                        "joint_vel_boom": float(s.joint_vel[1]),
                        "joint_pos_swing": float(s.joint_pos[0]),
                        "joint_pos_bucket": float(s.joint_pos[3]),
                    }
                )
                if video_path is not None and temp_video_path is not None:
                    frame = _video_frame(
                        raw_env,
                        episode=ep,
                        side=str(scene.get("truck_side", "nominal")),
                        step=step + 1,
                        delivered_mass_kg=float(s.delivered_mass_kg),
                        collision_steps=int(s.collision_steps),
                    )
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(temp_video_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            float(video_fps),
                            (int(width), int(height)),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"Unable to open video writer: {temp_video_path}")
                    writer.write(frame)
                if bool(terminated[0]) or bool(truncated[0]):
                    break

            if writer is not None:
                writer.release()
                writer = None
            if video_path is not None and temp_video_path is not None:
                temp_video_path.replace(video_path)

            ep_summary = episode_summary(
                samples,
                partial_success_mass_kg=partial_success_mass_kg,
                success_mass_kg=success_mass_kg,
                max_spillage_ratio=max_spillage_ratio,
            )
            ep_summary["episode_index"] = int(ep)
            ep_summary.update(scene)
            if video_path is not None:
                ep_summary["video_path"] = str(video_path)
            episodes.append(ep_summary)
            print(
                "[eval] ep={:03d} side={} partial={} success={} return={} cycle={} delivered={:.1f}kg "
                "spill={} bed_count={} collisions={} dump_events={}".format(
                    ep,
                    scene.get("truck_side", "nominal"),
                    int(ep_summary["partial_success"]),
                    int(ep_summary["success"]),
                    int(ep_summary.get("return_completed", False)),
                    int(ep_summary.get("cycle_success", False)),
                    ep_summary["final_delivered_mass_kg"],
                    (
                        "n/a"
                        if ep_summary["spillage_ratio"] is None
                        else f"{100.0 * ep_summary['spillage_ratio']:.1f}%"
                    ),
                    ep_summary["final_bed_count"],
                    ep_summary["collision_steps"],
                    ep_summary["dump_events"],
                ),
                flush=True,
            )
    result = aggregate(checkpoint, is_transformer, context, episodes)
    result["canonical_truck_side"] = canonical_side
    result["side_canonicalization_request"] = str(side_canonicalization)
    return result


def main() -> None:
    validate_positive("--num_episodes", int(args_cli.num_episodes))
    validate_positive("--horizon_s", float(args_cli.horizon_s))
    validate_nonnegative("--reset_joint_noise", float(args_cli.reset_joint_noise))
    validate_positive("--partial_success_mass_kg", float(args_cli.partial_success_mass_kg))
    validate_positive("--success_mass_kg", float(args_cli.success_mass_kg))
    if args_cli.max_spillage_ratio is not None and not (
        0.0 <= float(args_cli.max_spillage_ratio) <= 1.0
    ):
        raise ValueError("--max_spillage_ratio must lie in [0, 1]")
    validate_ramp_elevation_range(float(args_cli.ramp_elevation_range_m))
    validate_fraction(
        "--boom_smoothing_alpha",
        float(args_cli.boom_smoothing_alpha),
        allow_one=False,
    )
    validate_positive("--boom_slew_per_step", float(args_cli.boom_slew_per_step))
    validate_nonnegative("--boom_deadband", float(args_cli.boom_deadband))
    if args_cli.video_dir:
        validate_positive("--video_fps", float(args_cli.video_fps))
    if float(args_cli.partial_success_mass_kg) > float(args_cli.success_mass_kg):
        raise ValueError("--partial_success_mass_kg cannot exceed --success_mass_kg")
    video_episode_indices = (
        set(int(index) for index in args_cli.video_episode)
        if args_cli.video_episode
        else None
    )
    invalid_video_episode_indices = [
        index
        for index in sorted(video_episode_indices or ())
        if index < 0 or index >= int(args_cli.num_episodes)
    ]
    if invalid_video_episode_indices:
        raise ValueError(
            "--video_episode values must lie in "
            f"[0, {int(args_cli.num_episodes) - 1}]; "
            f"got {invalid_video_episode_indices}"
        )
    if video_episode_indices is not None and not args_cli.video_dir:
        raise ValueError("--video_episode requires --video_dir")
    for checkpoint in args_cli.checkpoint:
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    overrides = parse_overrides(args_cli.env_override)
    if bool(args_cli.legacy_v3_contract):
        overrides.update(
            {
                "env.action_mode": "rate",
                "env.action_filter_alpha": 0.58,
                "env.episode_progress_horizon_s": 45.0,
            }
        )
    if args_cli.video_dir:
        overrides["enable_browser_camera"] = True

    env = make_replay_env(
        task_cfg,
        task_name,
        num_envs=1,
        episode_length_s=float(args_cli.horizon_s) + 2.0,
        seed=int(args_cli.seed),
        device=str(args_cli.device),
        extra_overrides=overrides,
    )
    raw_env = env.unwrapped
    raw_env.cfg.reset_joint_noise = float(args_cli.reset_joint_noise)
    device = torch.device(str(args_cli.device))
    horizon_steps = int(round(float(args_cli.horizon_s) * float(POLICY_HZ)))

    results = []
    try:
        for ckpt in args_cli.checkpoint:
            results.append(
                _run_checkpoint(
                    env,
                    ckpt,
                    device,
                    int(args_cli.num_episodes),
                    horizon_steps,
                    int(args_cli.seed),
                    float(args_cli.partial_success_mass_kg),
                    float(args_cli.success_mass_kg),
                    (
                        None
                        if args_cli.max_spillage_ratio is None
                        else float(args_cli.max_spillage_ratio)
                    ),
                    bool(args_cli.randomize_scene),
                    float(args_cli.ramp_elevation_range_m),
                    Path(args_cli.video_dir) if args_cli.video_dir else None,
                    video_episode_indices,
                    float(args_cli.video_fps),
                    bool(args_cli.smooth_boom),
                    float(args_cli.boom_smoothing_alpha),
                    float(args_cli.boom_slew_per_step),
                    float(args_cli.boom_deadband),
                    str(args_cli.side_canonicalization),
                )
            )
    finally:
        env.close()

    out_path = Path(args_cli.output)
    payload = {
        "task": task_name,
        "seed": int(args_cli.seed),
        "num_episodes_requested": int(args_cli.num_episodes),
        "horizon_s": float(args_cli.horizon_s),
        "reset_joint_noise": float(args_cli.reset_joint_noise),
        "action_contract": "v3_raw_rate_ema" if args_cli.legacy_v3_contract else "v4_direct_rate",
        "episode_progress_horizon_s": float(raw_env.cfg.episode_progress_horizon_s),
        "boom_smoothing": {
            "enabled": bool(args_cli.smooth_boom),
            "alpha": float(args_cli.boom_smoothing_alpha),
            "slew_per_step": float(args_cli.boom_slew_per_step),
            "deadband": float(args_cli.boom_deadband),
        },
        "side_canonicalization_request": str(args_cli.side_canonicalization),
        "scene_randomized": bool(args_cli.randomize_scene),
        "scene_side_schedule": "alternating_left_right" if args_cli.randomize_scene else "nominal",
        "ramp_elevation_range_m": (
            float(args_cli.ramp_elevation_range_m) if args_cli.randomize_scene else 0.0
        ),
        "video_dir": str(Path(args_cli.video_dir)) if args_cli.video_dir else None,
        "video_episode_indices": (
            sorted(video_episode_indices)
            if video_episode_indices is not None
            else None
        ),
        "video_fps": float(args_cli.video_fps) if args_cli.video_dir else None,
        "evaluation_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
        "success_metric": SUCCESS_METRIC_NAME,
        "partial_success_mass_kg": float(args_cli.partial_success_mass_kg),
        "success_mass_kg": float(args_cli.success_mass_kg),
        "max_spillage_ratio": (
            None
            if args_cli.max_spillage_ratio is None
            else float(args_cli.max_spillage_ratio)
        ),
        "success_contract": {
            "delivered_mass_kg_min": float(args_cli.success_mass_kg),
            "spillage_ratio_strict_max": (
                None
                if args_cli.max_spillage_ratio is None
                else float(args_cli.max_spillage_ratio)
            ),
            "spillage_definition": (
                "(bucket load at inferred DIG-to-CARRY transition - "
                "bed mass delivered after that transition) / carry load"
            ),
            "return_required": True,
            "collision_steps_max": 0,
        },
        "results": results,
    }
    write_json_atomic(out_path, payload)
    for res in results:
        print(
            "[eval] summary {}: partial={:.3f} success={:.3f} return={:.3f} "
            "cycle={:.3f} delivered={:.1f}kg spill={} clearance={}".format(
                Path(res["checkpoint"]).name,
                res["partial_success_rate"],
                res["success_rate"],
                res["return_completion_rate"],
                res["cycle_success_rate"],
                res["mean_final_delivered_mass_kg"],
                (
                    "n/a"
                    if res["mean_spillage_ratio"] is None
                    else f"{100.0 * res['mean_spillage_ratio']:.1f}%"
                ),
                "n/a" if res["mean_clearance"] is None else f"{res['mean_clearance']:.3f}",
            ),
            flush=True,
        )
    print(f"[eval] wrote {out_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
