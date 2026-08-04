"""Capture one reference replay as a 50D v3 training episode with HUD video."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
    SUCCESS_METRIC_NAME,
    SUCCESS_METRIC_SCHEMA_VERSION,
)
from data_pipeline.mathscavator9000.dataset_paths import (  # noqa: E402
    CANONICAL_LOADING_REFERENCE,
    WORK_PRIVILEGED_STATE_ROOT,
)

DEFAULT_REFERENCE = CANONICAL_LOADING_REFERENCE
DEFAULT_OUTPUT_DIR = WORK_PRIVILEGED_STATE_ROOT / "canonical_loading_cycle_capture"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture synchronized 50D v3 HDF5, telemetry, and HUD video.")
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--reference", type=str, default=str(DEFAULT_REFERENCE))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--robot_usd", type=str, default="", help="Alternative excavator USD; empty = stock asset.")
    parser.add_argument(
        "--bucket_width_scale",
        type=float,
        default=1.0,
        help="Scale the runtime bucket load volume and collision corners to match an alternative bucket USD.",
    )
    parser.add_argument("--tail_steps", type=int, default=15)
    parser.add_argument(
        "--min_success_delivered_mass_kg",
        type=float,
        default=MIN_SUCCESS_DELIVERED_MASS_KG,
        help="Minimum final retained bed mass for a successful replay (default: 500 kg).",
    )
    parser.add_argument("--physics_hz", type=int, choices=(10, 60), default=60)
    parser.add_argument("--benchmark_markers", action="store_true", help="Print machine-readable timing markers.")
    parser.add_argument(
        "--max_physics_frames",
        type=int,
        default=0,
        help="Debug-only early stop, rounded up to the 10 Hz control boundary; 0 captures the full episode.",
    )
    parser.add_argument(
        "--enforce_hydraulic_limits",
        action="store_true",
        help="Enable the experimental MathWorks linkage pressure/flow envelope.",
    )
    parser.add_argument(
        "--video_capture_hz",
        "--capture_hz",
        dest="video_capture_hz",
        type=int,
        choices=(10, 60),
        default=10,
        help="Camera sampling rate. Control and policy observations remain at 10 Hz in both modes.",
    )
    parser.add_argument(
        "--video_fps",
        type=float,
        default=0.0,
        help="Output frame rate; 0 matches --video_capture_hz. A different value is rejected to preserve duration.",
    )
    parser.add_argument(
        "--full_hd",
        action="store_true",
        help="Render the primary camera at 1440x810 and compose a 1920x1080 HUD video.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--source_type",
        choices=("auto", "teleop", "policy"),
        default="auto",
        help="HUD title source; auto identifies paths containing 'teleop' as teleoperation.",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_pipeline.common.config_utils import (  # noqa: E402
    load_task_config,
    validate_nonnegative,
    validate_positive,
    write_json_atomic,
)
from data_pipeline.common.rollout_log import RolloutRecorder  # noqa: E402
from data_pipeline.mathscavator9000.contracts.reaction_signal import (  # noqa: E402
    REACTION_SIGNAL_DESCRIPTION,
    REACTION_WINDOW_SAMPLES,
)
from data_pipeline.mathscavator9000.contracts.subtasks import (  # noqa: E402
    carry_commit_index,
    infer_cycle_phases,
)
from data_pipeline.mathscavator9000.replay.reference import load_reference  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import build_env_cfg, solve_action  # noqa: E402
from data_pipeline.mathscavator9000.transforms.dataset_io import DemoRecord, DemoWriter  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    OBS_DIM,
    OBS_NAMES,
    OBS_SCHEMA_VERSION,
    POLICY_HZ,
    action_schema_version,
)
from robots.mathscavator9000.hydraulics import (  # noqa: E402
    BUCKET_NOMINAL_PAYLOAD_KG,
    BUCKET_RATED_VOLUME_M3,
    CYLINDER_PRESSURE_LIMIT_BAR,
    EMPTY_BUCKET_MASS_KG,
)
from robots.mathscavator9000.sensors import browser_rgb, twin_rgb  # noqa: E402

JOINT_SHORT = ("swing", "boom", "stick", "bucket")
BUCKET_LOAD_GAUGE_MAX_KG = 5_000.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor(value):
    return value.torch if hasattr(value, "torch") else value


def _encode_camera_bundle(
    raw_env,
    encoded_frames: list[bytes],
    encoded_twin_side_frames: list[bytes],
    encoded_twin_top_frames: list[bytes],
) -> None:
    """Capture the primary and twin cameras at the current physics state."""

    frame = browser_rgb(raw_env)[0].detach().cpu().numpy()
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    if not ok:
        raise RuntimeError(f"Unable to encode browser frame {len(encoded_frames)}")
    encoded_frames.append(jpeg.tobytes())

    twin_side, twin_top = twin_rgb(raw_env)
    for name, image, destination in (
        ("side", twin_side[0], encoded_twin_side_frames),
        ("top", twin_top[0], encoded_twin_top_frames),
    ):
        image_np = image.detach().cpu().numpy()
        twin_ok, twin_jpeg = cv2.imencode(
            ".jpg", cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 94]
        )
        if not twin_ok:
            raise RuntimeError(f"Unable to encode {name} twin frame {len(destination)}")
        destination.append(twin_jpeg.tobytes())


def _joint_video_sample(raw_env) -> dict[str, float]:
    """Read continuously evolving joint signals without refreshing 10 Hz task state."""

    actual = _tensor(raw_env._robot.data.joint_pos)[0, raw_env._joint_idx].detach().cpu().numpy()
    target = raw_env._cmd_target[0].detach().cpu().numpy()
    effort = _tensor(raw_env._robot.data.applied_torque)[0, raw_env._joint_idx].detach().cpu().numpy()
    sample: dict[str, float] = {}
    for index, joint in enumerate(JOINT_SHORT):
        sample[f"actual_{joint}"] = float(actual[index])
        sample[f"target_{joint}"] = float(target[index])
        sample[f"error_{joint}"] = float(target[index] - actual[index])
        sample[f"effort_{joint}_nm"] = float(effort[index])
    return sample


_VIDEO_CONTINUOUS_FIELDS = (
    "bucket_mass_kg",
    "delivered_mass_kg",
    "bucket_reaction_force_n",
    "bucket_x",
    "bucket_y",
    "bucket_z",
    "bucket_low_z",
    "pressure_boom_bar",
    "pressure_stick_bar",
    "pressure_bucket_bar",
)


def _append_video_rows(
    destination: list[dict[str, object]],
    previous: dict[str, object] | None,
    current: dict[str, object],
    joint_samples: list[dict[str, float]],
    video_capture_hz: float,
) -> None:
    """Pair physics-rate images with HUD rows while keeping task metrics at 10 Hz."""

    count = len(joint_samples)
    for local_index, sample in enumerate(joint_samples):
        fraction = float(local_index + 1) / float(count)
        # Discrete task state changes on the last subframe. Continuous HUD
        # signals interpolate between authoritative 10 Hz state samples.
        row = dict(previous if previous is not None and local_index + 1 < count else current)
        if previous is not None:
            for field in _VIDEO_CONTINUOUS_FIELDS:
                row[field] = (1.0 - fraction) * float(previous[field]) + fraction * float(current[field])
        row.update(sample)
        row["time_s"] = float(len(destination) + 1) / float(video_capture_hz)
        row["video_frame"] = len(destination)
        destination.append(row)


def _observation_stats(observations: np.ndarray) -> dict[str, object]:
    return {
        "shape": list(observations.shape),
        "finite": bool(np.all(np.isfinite(observations))),
        "features": [
            {
                "index": index,
                "name": name,
                "min": float(np.min(observations[:, index])),
                "max": float(np.max(observations[:, index])),
                "mean": float(np.mean(observations[:, index])),
                "std": float(np.std(observations[:, index])),
            }
            for index, name in enumerate(OBS_NAMES)
        ],
    }


def _text(frame, text: str, xy: tuple[int, int], scale: float = 0.48, color=(225, 235, 241), thick=1):
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _gauge(frame, x: int, y: int, width: int, label: str, value: float, maximum: float, display: str, color):
    _text(frame, label, (x, y), 0.42, (180, 196, 207))
    _text(frame, display, (x + width - 94, y), 0.42, (242, 246, 248))
    top = y + 8
    cv2.rectangle(frame, (x, top), (x + width, top + 12), (39, 53, 63), 1)
    fraction = min(max(float(value) / max(float(maximum), 1.0e-6), 0.0), 1.0)
    cv2.rectangle(frame, (x + 1, top + 1), (x + 1 + int((width - 2) * fraction), top + 11), color, -1)


def _draw_digital_twin(
    frame: np.ndarray,
    row: dict[str, object],
    side_rgb: np.ndarray,
    top_rgb: np.ndarray,
) -> None:
    """Composite exact live-model Isaac renders and measured joint values."""

    actual = np.asarray([float(row[f"actual_{joint}"]) for joint in JOINT_SHORT], dtype=np.float32)
    target = np.asarray([float(row[f"target_{joint}"]) for joint in JOINT_SHORT], dtype=np.float32)
    for x, image in ((5, side_rgb), (310, top_rgb)):
        rendered = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), (300, 169), interpolation=cv2.INTER_AREA)
        frame[546:715, x : x + 300] = rendered
        cv2.rectangle(frame, (x, 546), (x + 299, 714), (70, 86, 98), 1)

    _text(frame, "LIVE TWIN  /  ACTUAL JOINTS", (620, 566), 0.43, (175, 195, 208))
    _text(frame, "JOINT", (620, 594), 0.35, (140, 160, 173))
    _text(frame, "ACTUAL", (732, 594), 0.35, (140, 160, 173))
    _text(frame, "TARGET", (846, 594), 0.35, (140, 160, 173))
    for index, joint in enumerate(JOINT_SHORT):
        y = 620 + index * 25
        actual_deg = float(np.degrees(actual[index]))
        target_deg = float(np.degrees(target[index]))
        _text(frame, joint.capitalize(), (620, y), 0.40)
        _text(frame, f"{actual_deg:+6.1f} deg", (718, y), 0.38, (242, 246, 248))
        _text(frame, f"{target_deg:+6.1f} deg", (834, y), 0.38, (150, 171, 184))


def _hud_frame(
    rgb: np.ndarray,
    twin_side_rgb: np.ndarray,
    twin_top_rgb: np.ndarray,
    row: dict[str, object],
    phase: str,
    spill_ratio: float,
    replay_title: str,
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), (14, 10, 7), dtype=np.uint8)
    camera = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (960, 540), interpolation=cv2.INTER_AREA)
    canvas[:540, :960] = camera
    cv2.rectangle(canvas, (960, 0), (1279, 719), (22, 16, 11), -1)
    cv2.rectangle(canvas, (0, 540), (959, 719), (27, 20, 14), -1)
    colors = {"DIG": (35, 145, 255), "CARRY": (255, 205, 60), "DUMP": (90, 220, 130), "RETURN": (190, 150, 255)}
    cv2.rectangle(canvas, (16, 16), (355, 52), (13, 18, 23), -1)
    _text(canvas, f"{replay_title}  |  {phase}", (28, 41), 0.57, colors[phase], 2)
    _text(canvas, f"t={float(row['time_s']):05.1f}s  step={int(row['step']):03d}", (978, 35), 0.52, thick=2)
    _text(canvas, "ESTIMATED HYDRAULIC LOAD", (978, 70), 0.47, (170, 190, 205))
    pressure = [float(row[f"pressure_{joint}_bar"]) for joint in ("boom", "stick", "bucket")]
    for offset, (name, value, pressure_max) in enumerate(
        zip(("Boom", "Stick", "Bucket"), pressure, CYLINDER_PRESSURE_LIMIT_BAR)
    ):
        _gauge(
            canvas,
            978,
            100 + 55 * offset,
            280,
            name,
            value,
            pressure_max,
            f"{value:6.1f} bar",
            (35, 170, 245),
        )
    mass = float(row["bucket_mass_kg"])
    delivered = float(row["delivered_mass_kg"])
    reaction_kn = float(row["bucket_reaction_force_n"]) / 1000.0
    _text(canvas, "MATERIAL / CYCLE", (978, 280), 0.47, (170, 190, 205))
    _gauge(
        canvas,
        978,
        310,
        280,
        "Bucket load",
        mass,
        BUCKET_LOAD_GAUGE_MAX_KG,
        f"{mass:7.0f} kg",
        (65, 215, 255),
    )
    _gauge(
        canvas,
        978,
        365,
        280,
        "Delivered",
        delivered,
        BUCKET_LOAD_GAUGE_MAX_KG,
        f"{delivered:7.0f} kg",
        (100, 210, 105),
    )
    _gauge(canvas, 978, 420, 280, "Reaction", reaction_kn, 1000.0, f"{reaction_kn:7.1f} kN", (45, 130, 245))
    _gauge(canvas, 978, 475, 280, "Spillage ratio", spill_ratio, 1.0, f"{100 * spill_ratio:6.1f} %", (45, 90, 230))
    _draw_digital_twin(canvas, row, twin_side_rgb, twin_top_rgb)
    _text(canvas, f"STONES  bucket={int(row['load_count'])}  truck={int(row['bed_count'])}", (978, 565), 0.50)
    status = None
    if bool(row["truck_collision"]):
        status = ("TRUCK COLLISION", (35, 35, 198))
    elif bool(row["in_material"]) or float(row["bucket_low_z"]) <= 0.02:
        status = ("GROUND / SOIL CONTACT", (43, 90, 139))
    elif any(value >= 0.99 * limit for value, limit in zip(pressure, CYLINDER_PRESSURE_LIMIT_BAR)):
        status = (
            ("ACTUATOR SATURATED" if bool(row.get("hydraulic_limits_enforced", False)) else "PRESSURE PROXY AT LIMIT"),
            (20, 115, 215),
        )
    if status is not None:
        label, color = status
        cv2.rectangle(canvas, (970, 632), (1270, 704), color, -1)
        _text(canvas, label, (980, 674), 0.43, (255, 255, 255))
    if not bool(args_cli.full_hd):
        return canvas

    # Scale the vector HUD once, then restore camera regions from their native
    # high-resolution renders so Full HD does not mean upscaled 720p imagery.
    fhd = cv2.resize(canvas, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    native_camera = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (1440, 810), interpolation=cv2.INTER_AREA)
    fhd[:810, :1440] = native_camera
    cv2.rectangle(fhd, (24, 24), (532, 78), (13, 18, 23), -1)
    _text(fhd, f"{replay_title}  |  {phase}", (42, 62), 0.86, colors[phase], 3)
    for x, image in ((8, twin_side_rgb), (465, twin_top_rgb)):
        rendered = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), (450, 254), interpolation=cv2.INTER_AREA)
        fhd[819:1073, x : x + 450] = rendered
        cv2.rectangle(fhd, (x, 819), (x + 449, 1072), (70, 86, 98), 2)
    return fhd


def _write_video(
    path: Path,
    encoded_frames: list[bytes],
    encoded_twin_side_frames: list[bytes],
    encoded_twin_top_frames: list[bytes],
    rows: list[dict],
    phases: list[str],
    spill: np.ndarray,
    replay_title: str,
) -> dict:
    temp_path = path.with_name(f".{path.stem}.tmp{path.suffix}")
    output_size = (1920, 1080) if bool(args_cli.full_hd) else (1280, 720)
    writer = None
    frame_dir = path.with_name(f".{path.stem}_frames") if bool(args_cli.full_hd) else None
    if frame_dir is None:
        writer = cv2.VideoWriter(
            str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), float(args_cli.video_fps), output_size
        )
        if not writer.isOpened():
            raise RuntimeError(f"Unable to open video writer: {temp_path}")
    else:
        if frame_dir.exists():
            shutil.rmtree(frame_dir)
        frame_dir.mkdir(parents=True)
    first_delivery = next((index for index, row in enumerate(rows) if int(row["bed_count"]) > 0), len(rows) // 2)
    phase_starts = [0] + [index for index in range(1, len(phases)) if phases[index] != phases[index - 1]]
    contact_indices = set((phase_starts + [len(phases) - 1])[:6])
    contact_frames = []
    preview = None
    try:
        for index, (jpeg, side_jpeg, top_jpeg, row, phase) in enumerate(
            zip(encoded_frames, encoded_twin_side_frames, encoded_twin_top_frames, rows, phases)
        ):
            bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            side_bgr = cv2.imdecode(np.frombuffer(side_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            top_bgr = cv2.imdecode(np.frombuffer(top_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or side_bgr is None or top_bgr is None:
                raise RuntimeError(f"Unable to decode captured frame {index}")
            frame = _hud_frame(
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(side_bgr, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(top_bgr, cv2.COLOR_BGR2RGB),
                row,
                phase,
                float(spill[index]),
                replay_title,
            )
            if writer is not None:
                writer.write(frame)
            else:
                frame_path = frame_dir / f"frame_{index:06d}.jpg"
                if not cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 96]):
                    raise RuntimeError(f"Unable to write Full HD frame {frame_path}")
            if index in contact_indices:
                contact_frames.append(cv2.resize(frame, (426, 240), interpolation=cv2.INTER_AREA))
            if index == first_delivery:
                preview = frame.copy()
    finally:
        if writer is not None:
            writer.release()
    if frame_dir is not None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Full HD encoding requires ffmpeg on PATH")
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                f"{float(args_cli.video_fps):g}",
                "-i",
                str(frame_dir / "frame_%06d.jpg"),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temp_path),
            ],
            check=True,
        )
        shutil.rmtree(frame_dir)
    os.replace(temp_path, path)
    if preview is not None:
        cv2.imwrite(str(path.with_name("episode_hud_preview.jpg")), preview, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    contact_path = path.with_name("episode_hud_contact_sheet.jpg")
    if contact_frames:
        sheet = np.zeros((488, 1290, 3), dtype=np.uint8)
        for index, frame in enumerate(contact_frames):
            row, column = divmod(index, 3)
            y, x = 4 + row * 244, 4 + column * 430
            sheet[y : y + 240, x : x + 426] = frame
        cv2.imwrite(str(contact_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    capture = cv2.VideoCapture(str(path))
    try:
        return {
            "path": str(path),
            "bytes": int(path.stat().st_size),
            "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "contact_sheet": str(contact_path),
        }
    finally:
        capture.release()


def main() -> None:
    validate_nonnegative("--tail_steps", int(args_cli.tail_steps))
    validate_positive("--video_capture_hz", float(args_cli.video_capture_hz))
    validate_nonnegative("--video_fps", float(args_cli.video_fps))
    validate_positive("--bucket_width_scale", float(args_cli.bucket_width_scale))
    validate_positive("--min_success_delivered_mass_kg", float(args_cli.min_success_delivered_mass_kg))
    if len(OBS_NAMES) != OBS_DIM:
        raise RuntimeError(f"Observation name count {len(OBS_NAMES)} does not match OBS_DIM={OBS_DIM}")
    output_dir = Path(args_cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = Path(args_cli.reference)
    source_type = str(args_cli.source_type)
    if source_type == "auto":
        source_type = "teleop" if "teleop" in {part.lower() for part in reference_path.parts} else "policy"
    replay_title = "ISAACSIM/PHYSX REPLAY"
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    reference = load_reference(reference_path)
    video_capture_hz = float(args_cli.video_capture_hz)
    if float(args_cli.video_fps) == 0.0:
        args_cli.video_fps = video_capture_hz
    if not np.isclose(float(args_cli.video_fps), video_capture_hz, rtol=0.0, atol=1.0e-6):
        raise ValueError(
            f"--video_fps={float(args_cli.video_fps):g} must match "
            f"--video_capture_hz={video_capture_hz:g} to preserve real-time duration"
        )
    duration = reference.duration_s + reference.dt + int(args_cli.tail_steps) / float(POLICY_HZ) + 2.0
    robot_usd = ""
    overrides: dict[str, object] = {}
    if str(args_cli.robot_usd).strip():
        robot_usd = str(Path(args_cli.robot_usd).resolve())
        if not Path(robot_usd).is_file():
            raise FileNotFoundError(f"--robot_usd not found: {robot_usd}")
        overrides["robot_cfg.spawn.usd_path"] = robot_usd
    env_cfg = build_env_cfg(task_cfg, task_name, 1, duration, args_cli.seed, args_cli.device, overrides)
    env_cfg.sim.dt = 1.0 / float(args_cli.physics_hz)
    env_cfg.decimation = int(round(float(args_cli.physics_hz) / float(POLICY_HZ)))
    env_cfg.enforce_hydraulic_limits = bool(args_cli.enforce_hydraulic_limits)
    physics_hz = 1.0 / float(env_cfg.sim.dt)
    control_hz = physics_hz / float(env_cfg.decimation)
    if not np.isclose(control_hz, float(POLICY_HZ), rtol=0.0, atol=1.0e-6):
        raise ValueError(f"Replay expects {POLICY_HZ} Hz control, got {control_hz:g} Hz")
    capture_stride_float = physics_hz / video_capture_hz
    capture_stride = int(round(capture_stride_float))
    if capture_stride < 1 or not np.isclose(capture_stride_float, capture_stride, rtol=0.0, atol=1.0e-6):
        raise ValueError(f"--video_capture_hz={video_capture_hz:g} must divide the {physics_hz:g} Hz physics rate")
    if int(env_cfg.decimation) % capture_stride != 0:
        raise ValueError(f"Camera stride {capture_stride} must divide control decimation {int(env_cfg.decimation)}")
    samples_per_control = int(env_cfg.decimation) // capture_stride
    # Render at the selected camera rate while keeping control decimation at 6.
    env_cfg.sim.render_interval = capture_stride
    env_cfg.enable_browser_camera = True
    env_cfg.enable_twin_cameras = True
    env_cfg.enable_cab_sensors = False
    if bool(args_cli.full_hd):
        env_cfg.browser_cam.width = 1440
        env_cfg.browser_cam.height = 810
        env_cfg.twin_side_cam.width = 960
        env_cfg.twin_side_cam.height = 540
        env_cfg.twin_top_cam.width = 960
        env_cfg.twin_top_cam.height = 540
    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    bucket_width_scale = float(args_cli.bucket_width_scale)
    if bucket_width_scale != 1.0:
        # The wide USD scales the shared render/collision bucket mesh. Keep
        # load counting, bucket-low, and collision checks aligned with it.
        raw_env._bbox_min[0] *= bucket_width_scale
        raw_env._bbox_max[0] *= bucket_width_scale
        raw_env._bucket_corners[:, 0] *= bucket_width_scale
    rows: list[dict[str, object]] = []
    video_rows: list[dict[str, object]] = []
    encoded_frames: list[bytes] = []
    encoded_twin_side_frames: list[bytes] = []
    encoded_twin_top_frames: list[bytes] = []
    video_joint_samples: list[dict[str, float]] = []
    original_scene_update = None
    try:
        reference_hz = 1.0 / float(reference.dt)
        source_stride = int(round(reference_hz / control_hz))
        if source_stride < 1 or not np.isclose(reference_hz / control_hz, source_stride, atol=1.0e-6):
            raise ValueError(f"Reference rate {reference_hz:g} Hz cannot be sampled at {control_hz:g} Hz")
        decimation = int(raw_env.cfg.decimation)
        control_steps = int(np.ceil(reference.num_frames / source_stride))
        if int(args_cli.max_physics_frames) > 0:
            control_steps = min(
                control_steps,
                int(np.ceil(int(args_cli.max_physics_frames) / decimation)),
            )
        total_steps = control_steps + int(args_cli.tail_steps)
        targets = torch.as_tensor(reference.targets, device=raw_env.device, dtype=torch.float32)
        obs_dict, _ = env.reset()
        recorder = RolloutRecorder(obs_dict)
        original_scene_update = raw_env.scene.update
        physics_updates = 0

        def _update_scene_and_capture(dt: float) -> None:
            nonlocal physics_updates
            original_scene_update(dt)
            physics_updates += 1
            if physics_updates % capture_stride != 0:
                return
            _encode_camera_bundle(
                raw_env,
                encoded_frames,
                encoded_twin_side_frames,
                encoded_twin_top_frames,
            )
            video_joint_samples.append(_joint_video_sample(raw_env))

        # DirectRLEnv calls scene.update() after every PhysX substep. Wrapping
        # this one method exposes camera frames without replacing env.step().
        raw_env.scene.update = _update_scene_and_capture
        print(
            f"[capture] reference={reference_path} frames={reference.num_frames} steps={total_steps} obs={OBS_DIM}D "
            f"control={control_hz:g}Hz video={video_capture_hz:g}Hz",
            flush=True,
        )
        if bool(args_cli.benchmark_markers):
            print(
                "BENCHMARK_READY "
                + json.dumps(
                    {
                        "engine": "PhysX",
                        "physics_frames": total_steps * decimation,
                        "control_steps": total_steps,
                        "grains": int(raw_env.particles_per_env),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        with torch.inference_mode():
            for step in range(total_steps):
                video_sample_start = len(video_joint_samples)
                source_frame = min((step + 1) * source_stride - 1, reference.num_frames - 1)
                action = solve_action(targets[source_frame : source_frame + 1], raw_env)
                obs_dict, reward, _, _, _ = env.step(action)
                recorder.append(obs_dict, reward, action, raw_env)
                state = raw_env.states[0]
                actual = _tensor(raw_env._robot.data.joint_pos)[0, raw_env._joint_idx].detach().cpu().numpy()
                target = raw_env._cmd_target[0].detach().cpu().numpy()
                effort = _tensor(raw_env._robot.data.applied_torque)[0, raw_env._joint_idx].detach().cpu().numpy()
                action_np = action[0].detach().cpu().numpy()
                row: dict[str, object] = {
                    "step": step,
                    "time_s": (step + 1) * float(raw_env.step_dt),
                    "source_frame": source_frame,
                    "reward": float(reward[0].detach().cpu().item()),
                    "load_count": int(state.load),
                    "bed_count": int(state.in_bed),
                    "bucket_mass_kg": float(state.bucket_mass_kg),
                    "delivered_mass_kg": float(state.delivered_mass_kg),
                    "bucket_reaction_force_n": float(state.bucket_reaction_force_n),
                    "bucket_x": float(state.bucket_pos[0]),
                    "bucket_y": float(state.bucket_pos[1]),
                    "bucket_z": float(state.bucket_pos[2]),
                    "bucket_low_z": float(state.bucket_low[2]),
                    "collision_steps": int(state.collision_steps),
                    "truck_collision": int(state.truck_collision),
                    "in_material": int(state.in_material),
                    "hydraulic_limits_enforced": int(bool(raw_env.cfg.enforce_hydraulic_limits)),
                }
                for index, joint in enumerate(JOINT_SHORT):
                    row[f"target_{joint}"] = float(target[index])
                    row[f"actual_{joint}"] = float(actual[index])
                    row[f"error_{joint}"] = float(target[index] - actual[index])
                    row[f"action_{joint}"] = float(action_np[index])
                    row[f"effort_{joint}_nm"] = float(effort[index])
                for index, joint in enumerate(("boom", "stick", "bucket")):
                    row[f"pressure_{joint}_bar"] = float(state.pressure_proxy_bar[index])
                for index, axis in enumerate("xyz"):
                    row[f"imu_accel_{axis}"] = float(state.imu_lin_acc_b[index])
                    row[f"imu_gyro_{axis}"] = float(state.imu_ang_vel_b[index])
                previous_row = rows[-1] if rows else None
                rows.append(row)
                step_joint_samples = video_joint_samples[video_sample_start:]
                if len(step_joint_samples) != samples_per_control:
                    raise RuntimeError(
                        f"Expected {samples_per_control} camera samples at control step {step}, "
                        f"captured {len(step_joint_samples)}"
                    )
                _append_video_rows(
                    video_rows,
                    previous_row,
                    row,
                    step_joint_samples,
                    video_capture_hz,
                )
                if step % 25 == 0 or step == total_steps - 1:
                    print(
                        f"[capture] step={step:03d}/{total_steps - 1:03d} load={state.load} bed={state.in_bed} "
                        f"mass={state.bucket_mass_kg:.0f}kg delivered={state.delivered_mass_kg:.0f}kg "
                        f"video_frames={len(encoded_frames)}",
                        flush=True,
                    )
        rollout = recorder.stack()
        runtime = {
            "step_dt": float(raw_env.step_dt),
            "physics_dt": float(raw_env.physics_dt),
            "particles": int(raw_env.particles_per_env),
            "bucket_mass_ref_kg": float(raw_env.bucket_mass_ref_kg),
            "bucket_force_ref_n": float(raw_env.bucket_force_ref_n),
            "pressure_proxy_max_bar": [float(value) for value in raw_env.cfg.pressure_proxy_max_bar],
            "material_density_kg_m3": float(raw_env.cfg.grain_density),
            "bucket_rated_volume_m3": BUCKET_RATED_VOLUME_M3,
            "bucket_nominal_payload_kg": BUCKET_NOMINAL_PAYLOAD_KG,
            "empty_bucket_mass_kg": EMPTY_BUCKET_MASS_KG,
            "hydraulic_limits_enforced": bool(raw_env.cfg.enforce_hydraulic_limits),
            "action_mode": str(raw_env.cfg.action_mode),
            "max_joint_rate_rad_s": [float(value) for value in raw_env.cfg.max_joint_rate_rad_s],
            "action_filter_alpha": float(raw_env.cfg.action_filter_alpha),
            "robot_usd": robot_usd or str(raw_env.cfg.robot_cfg.spawn.usd_path),
            "bucket_width_scale": bucket_width_scale,
            "video_capture_hz": video_capture_hz,
            "video_samples_per_control": samples_per_control,
        }
    finally:
        if original_scene_update is not None:
            raw_env.scene.update = original_scene_update
        env.close()

    observations = rollout.observations[:, 0]
    actions = rollout.actions[:, 0]
    loads = rollout.loads[:, 0]
    beds = rollout.in_bed[:, 0]
    bucket_mass = rollout.bucket_masses_kg[:, 0]
    delivered_mass = rollout.delivered_masses_kg[:, 0]
    swing_angle = rollout.joint_positions[:, 0, 0]
    bucket_angle = rollout.joint_positions[:, 0, 3]
    phases, boundaries = infer_cycle_phases(loads, beds, bucket_mass, swing_angle, bucket_angle)
    carry_start = boundaries["carry_start"]
    # Same denominator as retention_metrics: the load at the committed carry
    # step, resolved by the shared detector rather than a local median window.
    carry_start = carry_commit_index(
        bucket_mass,
        boundaries["first_delivery"],
        earliest=carry_start,
    )
    bucket_load_reference = float(bucket_mass[carry_start])
    delivered_start = float(delivered_mass[carry_start])
    newly_delivered = np.maximum(delivered_mass - delivered_start, 0.0)
    raw_spill = np.maximum(bucket_load_reference - bucket_mass - newly_delivered, 0.0) / max(
        bucket_load_reference, 1.0e-6
    )
    spill = raw_spill.copy()
    spill[:carry_start] = 0.0
    dump_start = boundaries["dump_start"]
    spill[dump_start:] = spill[max(dump_start - 1, carry_start)]
    settle_start = len(spill) - 1
    empty_threshold = max(0.01 * bucket_load_reference, 10.0)
    stable_tolerance = max(0.002 * bucket_load_reference, 2.0)
    for end in range(dump_start + 4, len(spill)):
        window = slice(end - 4, end + 1)
        if np.all(bucket_mass[window] <= empty_threshold) and np.ptp(delivered_mass[window]) <= stable_tolerance:
            settle_start = end
            break
    spill[settle_start:] = raw_spill[settle_start:]
    boundaries["delivery_settled"] = settle_start
    for index, row in enumerate(rows):
        row["phase"] = phases[index]
        row["spillage_ratio"] = float(np.clip(spill[index], 0.0, 1.0))
        row["spillage_mass_kg"] = float(np.clip(spill[index], 0.0, 1.0) * bucket_load_reference)

    pressure = rollout.pressure_proxies_bar[:, 0]
    target_error = rollout.joint_targets[:, 0] - rollout.joint_positions[:, 0]
    observation_stats = _observation_stats(observations)
    action_saturation = np.mean(np.abs(actions) >= 0.999, axis=0)
    warnings: list[str] = []
    if not observation_stats["finite"]:
        warnings.append("observations contain NaN or infinity")
    final_delivered_mass_kg = float(delivered_mass[-1])
    if final_delivered_mass_kg < float(args_cli.min_success_delivered_mass_kg):
        warnings.append(
            f"retained bed mass {final_delivered_mass_kg:.1f} kg "
            f"< {float(args_cli.min_success_delivered_mass_kg):.1f} kg"
        )
    if int(rollout.collision_steps[-1, 0]) > 0:
        warnings.append("truck collision occurred")
    if float(np.max(action_saturation)) > 0.50:
        warnings.append("more than half of one action channel is saturated")
    bucket_mass_index = OBS_NAMES.index("bucket_mass")
    reaction_force_index = OBS_NAMES.index("bucket_reaction_force")
    if float(np.max(observations[:, bucket_mass_index])) < 0.05 and float(np.max(bucket_mass)) > 0.0:
        warnings.append("bucket-mass normalization uses less than 5% of its nominal range")
    force_clip_fraction = float(np.mean(observations[:, reaction_force_index] >= 4.999))
    if force_clip_fraction > 0.0:
        warnings.append("bucket-reaction observation reached its 5x safety clip")
    success = (
        final_delivered_mass_kg >= float(args_cli.min_success_delivered_mass_kg)
        and int(rollout.collision_steps[-1, 0]) == 0
    )
    normalization = {
        "bucket_mass_ref_kg": runtime["bucket_mass_ref_kg"],
        "bucket_force_ref_n": runtime["bucket_force_ref_n"],
        "pressure_proxy_max_bar": runtime["pressure_proxy_max_bar"],
        "action_mode": runtime["action_mode"],
        "max_joint_rate_rad_s": runtime["max_joint_rate_rad_s"],
        "action_filter_alpha": runtime["action_filter_alpha"],
        "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
        "success_metric": SUCCESS_METRIC_NAME,
        "min_success_delivered_mass_kg": float(args_cli.min_success_delivered_mass_kg),
    }
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_reference": str(reference_path),
        "source_type": source_type,
        "task": task_name,
        "observation_schema_version": OBS_SCHEMA_VERSION,
        "observation_dim": OBS_DIM,
        "observation_names": list(OBS_NAMES),
        "action_schema_version": action_schema_version(str(runtime["action_mode"])),
        "samples": int(actions.shape[0]),
        "reaction_signal": REACTION_SIGNAL_DESCRIPTION,
        "reaction_window_samples": REACTION_WINDOW_SAMPLES,
        "control_hz": float(1.0 / runtime["step_dt"]),
        "physics_hz": float(1.0 / runtime["physics_dt"]),
        "video_capture_hz": runtime["video_capture_hz"],
        "video_samples_per_control": runtime["video_samples_per_control"],
        "particles": runtime["particles"],
        "seed": int(args_cli.seed),
        "robot_usd": runtime["robot_usd"],
        "bucket_width_scale": runtime["bucket_width_scale"],
        "success": bool(success),
        "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
        "success_metric": SUCCESS_METRIC_NAME,
        "min_success_delivered_mass_kg": float(args_cli.min_success_delivered_mass_kg),
        "boundaries": boundaries,
        "normalization": normalization,
        "physical_calibration": {
            "source": "MathWorks Excavator-Simscape@1471ff7fc2d6636033c9a419b783294dc8d96c13",
            "stock_bucket": True,
            "bucket_rated_volume_m3": runtime["bucket_rated_volume_m3"],
            "bucket_nominal_payload_kg": runtime["bucket_nominal_payload_kg"],
            "empty_bucket_mass_kg": runtime["empty_bucket_mass_kg"],
            "material_density_kg_m3": runtime["material_density_kg_m3"],
            "pressure_limit_bar": runtime["pressure_proxy_max_bar"],
            "hydraulic_limits_enforced": runtime["hydraulic_limits_enforced"],
        },
    }
    quality = {
        **metadata,
        "peak_load_count": int(np.max(loads)),
        "final_bed_count": int(beds[-1]),
        "peak_bed_count": int(np.max(beds)),
        "peak_bucket_mass_kg": float(np.max(bucket_mass)),
        "final_delivered_mass_kg": final_delivered_mass_kg,
        "peak_delivered_mass_kg": float(np.max(delivered_mass)),
        "bucket_load_reference_kg": bucket_load_reference,
        "final_spillage_mass_kg": float(np.clip(raw_spill[-1], 0.0, 1.0) * bucket_load_reference),
        "final_spillage_ratio": float(np.clip(raw_spill[-1], 0.0, 1.0)),
        "peak_bucket_reaction_force_n": float(np.max(rollout.bucket_reaction_forces_n[:, 0])),
        "pressure_saturation_fraction": {
            name: float(np.mean(pressure[:, index] >= 0.99 * runtime["pressure_proxy_max_bar"][index]))
            for index, name in enumerate(("boom", "stick", "bucket"))
        },
        "action_saturation_fraction": {name: float(action_saturation[i]) for i, name in enumerate(JOINT_SHORT)},
        "target_tracking_error_rad": {
            name: {
                "median": float(np.median(np.abs(target_error[:, index]))),
                "p95": float(np.percentile(np.abs(target_error[:, index]), 95)),
                "max": float(np.max(np.abs(target_error[:, index]))),
            }
            for index, name in enumerate(JOINT_SHORT)
        },
        "force_clip_fraction": force_clip_fraction,
        "quality_warnings": warnings,
        "training_ready": bool(success and not warnings),
    }

    record = DemoRecord(
        obs=observations,
        actions=actions,
        joint_target=rollout.joint_targets[:, 0],
        joint_pos=rollout.joint_positions[:, 0],
        bucket_pos=rollout.bucket_positions[:, 0],
        load=loads,
        in_bed=beds,
        rewards=rollout.rewards[:, 0],
        bucket_mass_kg=bucket_mass,
        delivered_mass_kg=delivered_mass,
        bucket_reaction_force_n=rollout.bucket_reaction_forces_n[:, 0],
        pressure_proxy_bar=pressure,
        imu_lin_acc_b=rollout.imu_lin_acc_b[:, 0],
        imu_ang_vel_b=rollout.imu_ang_vel_b[:, 0],
        joint_effort_nm=rollout.joint_efforts_nm[:, 0],
        meta=metadata,
    )
    hdf5_path = output_dir / "episode_50d_v3.hdf5"
    with DemoWriter(hdf5_path, env_name=task_name, env_kwargs=normalization) as writer:
        writer.add_demo(record, filters=["train", "successful"] if success else [])
    with (output_dir / "telemetry.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json_atomic(output_dir / "observation_stats.json", observation_stats)
    write_json_atomic(output_dir / "metadata.json", metadata)
    video_phases = [phase for phase in phases for _ in range(int(runtime["video_samples_per_control"]))]
    video_spill = np.repeat(spill, int(runtime["video_samples_per_control"]))
    expected_video_frames = len(rows) * int(runtime["video_samples_per_control"])
    if not (
        len(video_rows)
        == len(encoded_frames)
        == len(encoded_twin_side_frames)
        == len(encoded_twin_top_frames)
        == len(video_phases)
        == len(video_spill)
        == expected_video_frames
    ):
        raise RuntimeError(
            "Video capture arrays are not synchronized: "
            f"rows={len(video_rows)} rgb={len(encoded_frames)} side={len(encoded_twin_side_frames)} "
            f"top={len(encoded_twin_top_frames)} phases={len(video_phases)} spill={len(video_spill)} "
            f"expected={expected_video_frames}"
        )
    quality["video"] = _write_video(
        output_dir / "episode_hud.mp4",
        encoded_frames,
        encoded_twin_side_frames,
        encoded_twin_top_frames,
        video_rows,
        video_phases,
        video_spill,
        replay_title,
    )
    quality["video"]["capture_hz"] = runtime["video_capture_hz"]
    quality["video"]["samples_per_control"] = runtime["video_samples_per_control"]
    with h5py.File(hdf5_path, "r") as hdf5_file:
        quality["hdf5"] = {
            "path": str(hdf5_path),
            "bytes": int(hdf5_path.stat().st_size),
            "obs_shape": list(hdf5_file["data/demo_0/obs/flat"].shape),
            "next_obs_shape": list(hdf5_file["data/demo_0/next_obs/flat"].shape),
            "actions_shape": list(hdf5_file["data/demo_0/actions"].shape),
        }
    quality["sha256"] = {
        "hdf5": _sha256(hdf5_path),
        "video": _sha256(output_dir / "episode_hud.mp4"),
    }
    write_json_atomic(output_dir / "quality_report.json", quality)
    shutil.copy2(reference_path, output_dir / "source_reference.csv")
    source_metadata = reference_path.with_name("metadata.json")
    if source_metadata.is_file():
        shutil.copy2(source_metadata, output_dir / "source_metadata.json")
    print(
        f"[capture] complete training_ready={quality['training_ready']} warnings={len(warnings)} -> {output_dir}",
        flush=True,
    )
    if bool(args_cli.benchmark_markers):
        print(
            "BENCHMARK_DONE "
            + json.dumps(
                {
                    "engine": "PhysX",
                    "physics_frames": len(rows) * int(round(float(runtime["step_dt"]) / float(runtime["physics_dt"]))),
                    "control_steps": len(rows),
                    "grains": int(runtime["particles"]),
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
