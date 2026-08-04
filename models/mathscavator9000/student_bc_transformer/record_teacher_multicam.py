"""Record an accepted teacher rollout with front RGB and left/right PiPs."""

from __future__ import annotations

import argparse
import importlib
import os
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
    DEFAULT_TEACHER_CHECKPOINT,
    LIDAR_AZIMUTH_BINS,
    LIDAR_CHANNELS,
    POLICY_HZ,
    RGB_HEIGHT,
    RGB_WIDTH,
    episode_length_s,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record the privileged teacher from the three student RGB cameras."
    )
    parser.add_argument("--task_config", default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", default="")
    parser.add_argument("--teacher_checkpoint", default=str(DEFAULT_TEACHER_CHECKPOINT))
    parser.add_argument(
        "--output",
        default=str(
            ROOT
            / "models"
            / "mathscavator9000"
            / "student_bc_transformer"
            / "videos"
            / "teacher1600_front_left_right_pip.mp4"
        ),
    )
    parser.add_argument("--max_attempts", type=int, default=10)
    parser.add_argument("--horizon_s", type=float, default=25.0)
    parser.add_argument("--accept", choices=("cycle", "success", "all"), default="cycle")
    parser.add_argument("--partial_success_mass_kg", type=float, default=MIN_SUCCESS_DELIVERED_MASS_KG)
    parser.add_argument("--success_mass_kg", type=float, default=TARGET_SUCCESS_DELIVERED_MASS_KG)
    parser.add_argument("--rgb_width", type=int, default=RGB_WIDTH)
    parser.add_argument("--rgb_height", type=int, default=RGB_HEIGHT)
    parser.add_argument("--video_width", type=int, default=1280)
    parser.add_argument("--video_height", type=int, default=720)
    parser.add_argument(
        "--seed",
        type=int,
        default=211,
        help="Validated teacher evaluation seed; change only for an explicit sampling ablation.",
    )
    parser.add_argument("--env_override", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from robomimic.utils import file_utils as FileUtils  # noqa: E402

from data_pipeline.common.config_utils import (  # noqa: E402
    load_task_config,
    parse_overrides,
    write_json_atomic,
)
from data_pipeline.mathscavator9000.replay.replay_common import build_env_cfg  # noqa: E402
from models.mathscavator9000.student_bc_transformer.contracts import sha256_file  # noqa: E402
from models.mathscavator9000.student_bc_transformer.multicam_video import compose_multicam_frame  # noqa: E402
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
from models.mathscavator9000.student_bc_transformer.sensors import (  # noqa: E402
    configure_student_sensors,
    student_rgb_observations,
)
from models.mathscavator9000.teacher_bc_transformer.eval_metrics import episode_summary  # noqa: E402
from robots.mathscavator9000.constants import BED_RIM_Z  # noqa: E402
from robots.mathscavator9000.sensors import load_mount  # noqa: E402
from robots.mathscavator9000.side_canonicalization import (  # noqa: E402
    canonicalize_observations,
    physicalize_actions,
)


def _obs_np(obs_dict: dict) -> np.ndarray:
    return obs_dict["policy"][0].detach().cpu().numpy().astype(np.float32)


def _sample_metrics(
    raw_env,
    physical_action: np.ndarray,
    previous_load: int,
) -> tuple[dict[str, float], int]:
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


def _validate_args() -> tuple[Path, Path, Path]:
    checkpoint = Path(args_cli.teacher_checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"teacher checkpoint not found: {checkpoint}")
    output = Path(args_cli.output).resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError(f"--output must end in .mp4: {output}")
    if output.exists() and not bool(args_cli.overwrite):
        raise FileExistsError(f"video already exists: {output}; pass --overwrite to replace it")
    if int(args_cli.max_attempts) <= 0:
        raise ValueError("--max_attempts must be positive")
    if float(args_cli.horizon_s) <= 0.0:
        raise ValueError("--horizon_s must be positive")
    for name in ("rgb_width", "rgb_height", "video_width", "video_height"):
        if int(getattr(args_cli, name)) <= 0:
            raise ValueError(f"--{name} must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f".{output.stem}.partial.mp4")
    if partial.exists():
        partial.unlink()
    return checkpoint, output, partial


def main() -> None:
    checkpoint, output, partial = _validate_args()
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
    configure_student_sensors(
        env_cfg,
        rgb_width=args_cli.rgb_width,
        rgb_height=args_cli.rgb_height,
        lidar_channels=LIDAR_CHANNELS,
        lidar_azimuth_bins=LIDAR_AZIMUTH_BINS,
    )
    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    zero_action = torch.zeros((1, 4), device=raw_env.device, dtype=torch.float32)

    # Warm all RTX cameras before fixing the GMM sampling stream.
    env.reset()
    with torch.inference_mode():
        env.step(zero_action)
        env.step(zero_action)

    # Isaac scene construction and sensor warmup consume Torch RNG state. The
    # selected teacher was evaluated by reseeding immediately before checkpoint
    # loading, so preserve that ordering for the GMM component stream.
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.seed)
    scene_rng = np.random.default_rng(args_cli.seed)

    teacher, checkpoint_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=str(checkpoint),
        device=torch.device(args_cli.device),
        verbose=False,
    )
    is_transformer, context = checkpoint_context(checkpoint_dict)
    if not is_transformer:
        raise ValueError("selected teacher checkpoint is not a transformer")
    canonical_side = checkpoint_canonical_side(checkpoint_dict)
    teacher_rng_state = capture_torch_rng_state()
    teacher_hash = sha256_file(checkpoint)
    horizon_steps = max(1, int(round(float(args_cli.horizon_s) * POLICY_HZ)))

    print(
        f"[teacher-multicam] checkpoint={checkpoint} sha256={teacher_hash[:12]} "
        f"context={context} output={output}",
        flush=True,
    )

    accepted_report: dict[str, Any] | None = None
    try:
        with torch.inference_mode():
            for attempt in range(int(args_cli.max_attempts)):
                env.reset()
                scene = sample_teacher_scene(scene_rng, attempt)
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
                    for step in range(horizon_steps):
                        canonical_action = np.asarray(
                            teacher(
                                {
                                    "flat": np.stack(history, axis=0).astype(
                                        np.float32
                                    )
                                }
                            ),
                            dtype=np.float32,
                        ).reshape(-1)
                        teacher_rng_state = capture_torch_rng_state()
                        if canonical_action.shape != (4,):
                            raise ValueError(
                                f"teacher action shape must be (4,), got "
                                f"{canonical_action.shape}"
                            )
                        physical_action = physicalize_actions(
                            np.clip(canonical_action, -1.0, 1.0)[None],
                            physical_side,
                            canonical_side,
                        )[0]
                        sensors = student_rgb_observations(raw_env)
                        state = raw_env.states[0]
                        frame = compose_multicam_frame(
                            sensors["rgb"][0].detach().cpu().numpy(),
                            sensors["rgb_left"][0].detach().cpu().numpy(),
                            sensors["rgb_right"][0].detach().cpu().numpy(),
                            title=(
                                f"BC-Transformer teacher epoch 1600 | "
                                f"front + side RGB | truck {physical_side}"
                            ),
                            status=(
                                f"t={step / POLICY_HZ:05.1f}s  "
                                f"bucket={state.bucket_mass_kg:7.1f} kg  "
                                f"delivered={state.delivered_mass_kg:7.1f} kg  "
                                f"collisions={state.collision_steps}"
                            ),
                            output_size=(
                                int(args_cli.video_width),
                                int(args_cli.video_height),
                            ),
                        )
                        writer.write(frame)
                        obs_dict, _, terminated, truncated, _ = env.step(
                            torch.as_tensor(
                                physical_action[None],
                                device=raw_env.device,
                                dtype=torch.float32,
                            )
                        )
                        restore_torch_rng_state(teacher_rng_state)
                        sample, previous_load = _sample_metrics(
                            raw_env,
                            physical_action,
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
                finally:
                    writer.release()

                summary = episode_summary(
                    metric_samples,
                    partial_success_mass_kg=args_cli.partial_success_mass_kg,
                    success_mass_kg=args_cli.success_mass_kg,
                )
                keep = _accepted(summary, args_cli.accept)
                print(
                    f"[teacher-multicam] attempt={attempt:02d} side={physical_side} "
                    f"keep={int(keep)} success={int(summary['success'])} "
                    f"cycle={int(summary.get('cycle_success', False))} "
                    f"mass={summary['final_delivered_mass_kg']:.1f}kg "
                    f"frames={len(metric_samples)}",
                    flush=True,
                )
                if keep:
                    os.replace(partial, output)
                    accepted_report = {
                        "video": str(output),
                        "frames": len(metric_samples),
                        "fps": POLICY_HZ,
                        "video_size": [
                            int(args_cli.video_width),
                            int(args_cli.video_height),
                        ],
                        "rgb_source_size": [
                            int(args_cli.rgb_width),
                            int(args_cli.rgb_height),
                        ],
                        "teacher_checkpoint": str(checkpoint),
                        "teacher_checkpoint_sha256": teacher_hash,
                        "teacher_context_length": int(context),
                        "attempt": int(attempt),
                        "truck_side": physical_side,
                        "scene": scene_sample_metadata(scene),
                        "geometry_randomization": geometry_randomization_contract(),
                        "side_camera_mounts": load_mount()["side_cameras"],
                        "metrics": summary,
                    }
                    break
                partial.unlink(missing_ok=True)
    finally:
        env.close()
        partial.unlink(missing_ok=True)

    if accepted_report is None:
        raise RuntimeError(
            f"no {args_cli.accept!r} rollout accepted after "
            f"{args_cli.max_attempts} attempts"
        )
    report_path = output.with_suffix(".json")
    write_json_atomic(report_path, accepted_report)
    print(f"[teacher-multicam] wrote {output}", flush=True)
    print(f"[teacher-multicam] wrote {report_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
