"""Record successful teacher excavation cycles through Omni Replicator.

The sample uses the task's approved assets and changes appearance only. It
records Replicator-compatible RGB through Isaac Lab's supported camera bridge;
no external construction-site asset is composed into the stage.

Run from the repository root through Isaac Lab::

    isaaclab.bat -p tools/simulation/record/mathscavator9000/replicator_excavation.py \
        --accept cycle --device cuda:0 --headless
"""

from __future__ import annotations

import argparse
import importlib
import os
import random
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "replicator" / "mathscavator9000"
PUBLISH_OUTPUT = ROOT / "media" / "replicator"
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402, F401
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
)
from data_pipeline.mathscavator9000.replicator.appearance import (  # noqa: E402
    appearance_preset_names,
)
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    DEFAULT_TASK_CONFIG,
    DEFAULT_TEACHER_CHECKPOINT,
    POLICY_HZ,
    episode_length_s,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-config", "--task_config", dest="task_config", default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", default="")
    parser.add_argument(
        "--teacher-checkpoint",
        "--teacher_checkpoint",
        dest="teacher_checkpoint",
        default=str(DEFAULT_TEACHER_CHECKPOINT),
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        default=str(DEFAULT_OUTPUT),
        help="Draft output directory; defaults to ignored artifacts/.",
    )
    parser.add_argument(
        "--publish-media",
        dest="publish_media",
        action="store_true",
        help="Write curated H.264 videos to media/replicator/; reports remain under artifacts/.",
    )
    parser.add_argument(
        "--preset",
        action="append",
        choices=appearance_preset_names(),
        help="Appearance preset to record; repeat as needed. The default records all presets.",
    )
    parser.add_argument("--visual-seed", "--visual_seed", dest="visual_seed", type=int, default=701)
    parser.add_argument("--max-attempts", "--max_attempts", dest="max_attempts", type=int, default=10)
    parser.add_argument("--horizon-s", "--horizon_s", dest="horizon_s", type=float, default=25.0)
    parser.add_argument("--accept", choices=("cycle", "success", "all"), default="cycle")
    parser.add_argument(
        "--partial-success-mass-kg",
        "--partial_success_mass_kg",
        dest="partial_success_mass_kg",
        type=float,
        default=MIN_SUCCESS_DELIVERED_MASS_KG,
    )
    parser.add_argument(
        "--success-mass-kg",
        "--success_mass_kg",
        dest="success_mass_kg",
        type=float,
        default=700.0,
    )
    parser.add_argument(
        "--max-spillage-ratio",
        "--max_spillage_ratio",
        dest="max_spillage_ratio",
        type=float,
        default=0.2,
    )
    parser.add_argument("--video-width", "--video_width", dest="video_width", type=int, default=1920)
    parser.add_argument("--video-height", "--video_height", dest="video_height", type=int, default=1080)
    parser.add_argument("--rt-subframes", "--rt_subframes", dest="rt_subframes", type=int, default=2)
    parser.add_argument(
        "--seed",
        type=int,
        default=211,
        help="Validated teacher-evaluation seed; held fixed across appearance presets.",
    )
    parser.add_argument("--env-override", "--env_override", dest="env_override", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb.settings  # noqa: E402
import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.sensors.camera import CameraCfg  # noqa: E402
from robomimic.utils import file_utils as FileUtils  # noqa: E402

from data_pipeline.common.config_utils import (  # noqa: E402
    load_task_config,
    parse_overrides,
    write_json_atomic,
)
from data_pipeline.mathscavator9000.replay.replay_common import build_env_cfg  # noqa: E402
from data_pipeline.mathscavator9000.replicator.appearance import (  # noqa: E402
    apply_appearance_preset,
    apply_camera_response,
    camera_response_lut,
    load_appearance_presets,
)
from models.mathscavator9000.student_bc_transformer.contracts import sha256_file  # noqa: E402
from models.mathscavator9000.student_bc_transformer.policy_utils import (  # noqa: E402
    capture_torch_rng_state,
    checkpoint_canonical_side,
    checkpoint_context,
    restore_torch_rng_state,
)
from models.mathscavator9000.student_bc_transformer.randomization import (  # noqa: E402
    apply_teacher_scene,
    geometry_randomization_contract,
    sample_teacher_scene,
    scene_sample_metadata,
)
from models.mathscavator9000.teacher_bc_transformer.eval_metrics import episode_summary  # noqa: E402
from robots.mathscavator9000.constants import BED_RIM_Z  # noqa: E402
from robots.mathscavator9000.side_canonicalization import (  # noqa: E402
    canonicalize_observations,
    physicalize_actions,
)


def _repo_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _obs_np(obs_dict: dict) -> np.ndarray:
    return obs_dict["policy"][0].detach().cpu().numpy().astype(np.float32)


def _sample_metrics(raw_env, physical_action: np.ndarray, previous_load: int) -> tuple[dict[str, float], int]:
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
            "action_swing": float(physical_action[0]),
            "action_boom": float(physical_action[1]),
            "action_stick": float(physical_action[2]),
            "action_bucket": float(physical_action[3]),
            "joint_vel_boom": float(state.joint_vel[1]),
            "joint_pos_swing": float(state.joint_pos[0]),
            "joint_pos_bucket": float(state.joint_pos[3]),
        },
        int(state.load),
    )


def _accepted(summary: dict[str, Any], mode: str) -> bool:
    if mode == "all":
        return True
    if mode == "success":
        return bool(summary["success"])
    return bool(summary.get("cycle_success", False))


def _transcode_h264(path: Path) -> None:
    """Replace one publication video with browser-friendly H.264."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("--publish-media requires ffmpeg on PATH for H.264 encoding")
    encoded = path.with_name(f".{path.stem}.h264.partial.mp4")
    encoded.unlink(missing_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(encoded),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not encoded.is_file() or encoded.stat().st_size == 0:
        encoded.unlink(missing_ok=True)
        detail = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "unknown ffmpeg error"
        raise RuntimeError(f"H.264 encoding failed for {path}: {detail}")
    os.replace(encoded, path)


def _title_frame(rgb: np.ndarray, preset_title: str) -> np.ndarray:
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    width = min(frame.shape[1] - 24, 1160)
    top = frame.shape[0] - 124
    cv2.rectangle(overlay, (24, top), (width, frame.shape[0] - 24), (10, 14, 18), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(
        frame,
        f"REPLICATOR - {preset_title}",
        (50, top + 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (0, 215, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "TEACHER BC TRANSFORMER - FULL EXCAVATION CYCLE",
        (50, top + 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (242, 242, 242),
        2,
        cv2.LINE_AA,
    )
    return frame


class ReplicatorRgbCapture:
    """Read the task camera through Isaac Lab's Replicator-compatible RGB API."""

    def __init__(self, camera, raw_env, camera_config: dict[str, Any]) -> None:
        self.camera = camera
        self.raw_env = raw_env
        self.camera_config = camera_config
        self.set_pose()

    def set_pose(self) -> None:
        self.camera.set_world_poses_from_view(
            torch.tensor(
                [self.camera_config["position_m"]],
                device=self.raw_env.device,
                dtype=torch.float32,
            ),
            torch.tensor(
                [self.camera_config["target_m"]],
                device=self.raw_env.device,
                dtype=torch.float32,
            ),
        )

    def capture(self, *, rt_subframes: int) -> np.ndarray:
        for _ in range(int(rt_subframes)):
            self.raw_env.sim.render()
            self.camera.update(float(self.raw_env.cfg.sim.dt), force_recompute=True)
        value = self.camera.data.output["rgb"]
        if hasattr(value, "torch"):
            tensor = value.torch
            value = tensor() if callable(tensor) else tensor
        if isinstance(value, torch.Tensor):
            value = value[0].detach().cpu().numpy()
        image = np.asarray(value)
        if image.ndim != 3 or image.shape[-1] < 3:
            raise RuntimeError(f"Replicator returned no RGB frame: shape={image.shape}")
        rgb = np.ascontiguousarray(image[..., :3])
        if rgb.dtype != np.uint8:
            scale = 255.0 if float(np.nanmax(rgb)) <= 1.0 else 1.0
            rgb = np.nan_to_num(rgb * scale).clip(0, 255).astype(np.uint8)
        if float(np.std(rgb)) < 1.0:
            raise RuntimeError("Replicator returned a near-uniform RGB frame")
        return rgb

    def close(self) -> None:
        return None


def _camera_cfg(camera_config: dict[str, Any]) -> CameraCfg:
    return CameraCfg(
        prim_path="/World/envs/env_.*/ReplicatorExcavationCamera",
        update_period=0.0,
        width=int(args_cli.video_width),
        height=int(args_cli.video_height),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=float(camera_config["focal_length_mm"]),
            focus_distance=30.0,
            horizontal_aperture=24.0,
            clipping_range=tuple(map(float, camera_config["clipping_range_m"])),
        ),
    )


def _validate_args() -> tuple[Path, Path, tuple[str, ...]]:
    checkpoint = Path(args_cli.teacher_checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"teacher checkpoint not found: {checkpoint}")
    output_dir = PUBLISH_OUTPUT if bool(args_cli.publish_media) else Path(args_cli.output_dir).resolve()
    selected = tuple(args_cli.preset or appearance_preset_names())
    if len(set(selected)) != len(selected):
        raise ValueError("--preset values must be unique")
    if int(args_cli.max_attempts) <= 0:
        raise ValueError("--max-attempts must be positive")
    if float(args_cli.horizon_s) <= 0.0:
        raise ValueError("--horizon-s must be positive")
    if not 0.0 <= float(args_cli.max_spillage_ratio) <= 1.0:
        raise ValueError("--max-spillage-ratio must lie in [0, 1]")
    for name in ("video_width", "video_height", "rt_subframes"):
        if int(getattr(args_cli, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if int(args_cli.video_width) < 640 or int(args_cli.video_height) < 360:
        raise ValueError("publication composition requires at least 640x360 video")
    if bool(args_cli.publish_media) and shutil.which("ffmpeg") is None:
        raise RuntimeError("--publish-media requires ffmpeg on PATH for H.264 encoding")
    output_dir.mkdir(parents=True, exist_ok=True)
    for preset in selected:
        output = output_dir / f"teacher_excavation_{preset}.mp4"
        if output.exists() and not bool(args_cli.overwrite):
            raise FileExistsError(f"video already exists: {output}; pass --overwrite to replace it")
    return checkpoint, output_dir, selected


def _record_preset(
    *,
    env,
    raw_env,
    capture: ReplicatorRgbCapture,
    teacher,
    checkpoint: Path,
    checkpoint_hash: str,
    context: int,
    canonical_side: str | None,
    initial_teacher_rng_state,
    preset: str,
    output_dir: Path,
    report_dir: Path,
) -> dict[str, Any]:
    appearance = apply_appearance_preset(preset, seed=int(args_cli.visual_seed))
    lookup = camera_response_lut(appearance["camera_response"])
    scene_rng = np.random.default_rng(int(args_cli.seed))
    horizon_steps = max(1, int(round(float(args_cli.horizon_s) * POLICY_HZ)))
    output = output_dir / f"teacher_excavation_{preset}.mp4"
    partial = output.with_name(f".{output.stem}.partial.mp4")
    partial.unlink(missing_ok=True)

    # Let RTX converge after changing the light rig, then restore the teacher's
    # independent sampling stream before inference begins.
    capture.capture(rt_subframes=max(4, int(args_cli.rt_subframes)))
    teacher_rng_state = initial_teacher_rng_state
    for attempt in range(int(args_cli.max_attempts)):
        env.reset()
        scene = sample_teacher_scene(scene_rng, attempt)
        apply_teacher_scene(raw_env, scene)
        obs_dict, _ = env.reset()
        capture.set_pose()
        physical_side = str(raw_env.truck_layout(0).side)
        if physical_side != scene.truck_side:
            raise RuntimeError(f"scene side mismatch: requested={scene.truck_side}, actual={physical_side}")
        restore_torch_rng_state(teacher_rng_state)
        teacher.start_episode()
        physical_obs = _obs_np(obs_dict)
        teacher_obs = canonicalize_observations(physical_obs, physical_side, canonical_side)
        history = deque((teacher_obs.copy() for _ in range(context)), maxlen=context)
        metric_samples: list[dict[str, float]] = []
        previous_load = int(raw_env.states[0].load)
        writer = cv2.VideoWriter(
            str(partial),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(POLICY_HZ),
            (int(args_cli.video_width), int(args_cli.video_height)),
        )
        if not writer.isOpened():
            raise RuntimeError(f"unable to open video writer: {partial}")
        try:
            for _step in range(horizon_steps):
                canonical_action = np.asarray(
                    teacher({"flat": np.stack(history, axis=0).astype(np.float32)}),
                    dtype=np.float32,
                ).reshape(-1)
                teacher_rng_state = capture_torch_rng_state()
                if canonical_action.shape != (4,):
                    raise ValueError(f"teacher action shape must be (4,), got {canonical_action.shape}")
                physical_action = physicalize_actions(
                    np.clip(canonical_action, -1.0, 1.0)[None],
                    physical_side,
                    canonical_side,
                )[0]
                rgb = capture.capture(rt_subframes=int(args_cli.rt_subframes))
                rgb = apply_camera_response(rgb, lookup)
                writer.write(_title_frame(rgb, str(appearance["title"])))
                obs_dict, _, terminated, truncated, _ = env.step(
                    torch.as_tensor(physical_action[None], device=raw_env.device, dtype=torch.float32)
                )
                restore_torch_rng_state(teacher_rng_state)
                sample, previous_load = _sample_metrics(raw_env, physical_action, previous_load)
                metric_samples.append(sample)
                physical_obs = _obs_np(obs_dict)
                teacher_obs = canonicalize_observations(physical_obs, physical_side, canonical_side)
                history.append(teacher_obs.copy())
                if bool(terminated[0]) or bool(truncated[0]):
                    break
        finally:
            writer.release()

        summary = episode_summary(
            metric_samples,
            partial_success_mass_kg=args_cli.partial_success_mass_kg,
            success_mass_kg=args_cli.success_mass_kg,
            max_spillage_ratio=args_cli.max_spillage_ratio,
        )
        keep = _accepted(summary, args_cli.accept)
        print(
            f"[replicator-excavation] preset={preset} attempt={attempt:02d} side={physical_side} "
            f"keep={int(keep)} success={int(summary['success'])} "
            f"cycle={int(summary.get('cycle_success', False))} "
            f"mass={summary['final_delivered_mass_kg']:.1f}kg frames={len(metric_samples)}",
            flush=True,
        )
        if keep:
            os.replace(partial, output)
            if bool(args_cli.publish_media):
                _transcode_h264(output)
            report = {
                "video": _repo_path(output),
                "capture_backend": "isaaclab.Camera/RTX",
                "replicator_components": ["episode_appearance_preset", "rgb_camera_response"],
                "renderer": "Isaac Sim RTX RaytracedLighting",
                "video_codec": "h264" if bool(args_cli.publish_media) else "mpeg4",
                "frames": len(metric_samples),
                "fps": POLICY_HZ,
                "video_size": [int(args_cli.video_width), int(args_cli.video_height)],
                "rt_subframes": int(args_cli.rt_subframes),
                "teacher_checkpoint": _repo_path(checkpoint),
                "teacher_checkpoint_sha256": checkpoint_hash,
                "teacher_context_length": int(context),
                "seed": int(args_cli.seed),
                "attempt": int(attempt),
                "truck_side": physical_side,
                "scene": scene_sample_metadata(scene),
                "geometry_randomization": geometry_randomization_contract(),
                "appearance_randomization": appearance,
                "asset_contract": {
                    "mathscavator9000": "assets/mathscavator9000/mathscavator9000_runtime.usd",
                    "komatsu_hd785": "assets/komatsu_hd785/haul_truck_kinematic.usd",
                    "external_construction_site": False,
                    "cat_or_r920_assets": False,
                },
                "metrics": summary,
            }
            report_path = report_dir / f"teacher_excavation_{preset}.json"
            write_json_atomic(report_path, report)
            return report
        partial.unlink(missing_ok=True)

    raise RuntimeError(f"no {args_cli.accept!r} rollout accepted for {preset!r} after {args_cli.max_attempts} attempts")


def main() -> int:
    checkpoint, output_dir, selected = _validate_args()
    report_dir = DEFAULT_OUTPUT if bool(args_cli.publish_media) else output_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.seed)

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
    camera_config = load_appearance_presets()["camera"]
    env_cfg.enable_browser_camera = True
    env_cfg.browser_cam = _camera_cfg(camera_config)
    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    zero_action = torch.zeros((1, 4), device=raw_env.device, dtype=torch.float32)

    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)
    capture = ReplicatorRgbCapture(
        raw_env.scene.sensors["browser_cam"],
        raw_env,
        camera_config,
    )
    try:
        env.reset()
        with torch.inference_mode():
            env.step(zero_action)
            env.step(zero_action)
        capture.capture(rt_subframes=max(4, int(args_cli.rt_subframes)))

        # Match the validated teacher-evaluation RNG order after all RTX setup.
        random.seed(args_cli.seed)
        np.random.seed(args_cli.seed)
        torch.manual_seed(args_cli.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args_cli.seed)
        teacher, checkpoint_dict = FileUtils.policy_from_checkpoint(
            ckpt_path=str(checkpoint),
            device=torch.device(args_cli.device),
            verbose=False,
        )
        is_transformer, context = checkpoint_context(checkpoint_dict)
        if not is_transformer:
            raise ValueError("selected teacher checkpoint is not a transformer")
        canonical_side = checkpoint_canonical_side(checkpoint_dict)
        initial_teacher_rng_state = capture_torch_rng_state()
        checkpoint_hash = sha256_file(checkpoint)
        print(
            f"[replicator-excavation] checkpoint={_repo_path(checkpoint)} sha256={checkpoint_hash[:12]} "
            f"context={context} presets={selected} output={_repo_path(output_dir)}",
            flush=True,
        )
        with torch.inference_mode():
            for preset in selected:
                restore_torch_rng_state(initial_teacher_rng_state)
                report = _record_preset(
                    env=env,
                    raw_env=raw_env,
                    capture=capture,
                    teacher=teacher,
                    checkpoint=checkpoint,
                    checkpoint_hash=checkpoint_hash,
                    context=context,
                    canonical_side=canonical_side,
                    initial_teacher_rng_state=initial_teacher_rng_state,
                    preset=preset,
                    output_dir=output_dir,
                    report_dir=report_dir,
                )
                print(f"[replicator-excavation] wrote {report['video']}", flush=True)
    finally:
        capture.close()
        env.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
