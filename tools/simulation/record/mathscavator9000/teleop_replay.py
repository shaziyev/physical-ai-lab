"""Replay a recorded human teleoperation trajectory on the excavator rig.

The source CSV is produced by ``data_pipeline/mathscavator9000/teleop/teleop_collect.py`` at 60 Hz.
This tool linearly samples its recorded joint targets at the native 120 Hz
physics rate, records the measured articulation state, and writes high-quality
RTX video evidence.  It never invents motion keyframes.

Run through Isaac Lab's launcher::

    isaaclab.bat -p tools/simulation/record/mathscavator9000/teleop_replay.py --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "asset_media" / "isaac" / "dynamics" / "excavator"
DEFAULT_REFERENCE = (
    ROOT / "datasets" / "mathscavator9000" / "raw" / "teleop" / "2026-07-25_15-13-42" / "episode_0040" / "reference.csv"
)
EXCAVATOR_USD = ROOT / "assets" / "mathscavator9000" / "mathscavator9000_runtime.usd"
TITLE_COLOR_BGR = (0, 215, 255)
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=str, default=str(DEFAULT_REFERENCE))
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--warmup-s", "--warmup_s", dest="warmup_s", type=float, default=2.5)
    parser.add_argument("--tail-s", "--tail_s", dest="tail_s", type=float, default=0.8)
    parser.add_argument(
        "--p95-tracking-tolerance-deg",
        "--p95_tracking_tolerance_deg",
        dest="p95_tracking_tolerance_deg",
        type=float,
        default=12.0,
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=810)
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane  # noqa: E402

from robots.mathscavator9000.constants import JOINT_LOWER, JOINT_NAMES, JOINT_UPPER  # noqa: E402
from tools.common.recording import tensor_value as _tensor  # noqa: E402

JOINT_SHORT = ("swing", "boom", "stick", "bucket")
SPAWN_Z_M = 3.42


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_reference(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    required = ["time_s", "phase", *[f"target_{name}" for name in JOINT_SHORT]]
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = [name for name in required if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError(f"{path} must contain at least two trajectory rows")
    times = np.asarray([float(row["time_s"]) for row in rows], dtype=np.float64)
    targets = np.asarray(
        [[float(row[f"target_{name}"]) for name in JOINT_SHORT] for row in rows],
        dtype=np.float32,
    )
    phases = [str(row["phase"]).strip() or "teleop" for row in rows]
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(targets)):
        raise ValueError(f"{path} contains non-finite trajectory values")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError(f"{path} time_s must be strictly increasing")
    if np.any(targets < JOINT_LOWER[None, :]) or np.any(targets > JOINT_UPPER[None, :]):
        raise ValueError(f"{path} contains targets outside authored joint limits")
    return times, targets, phases


def _camera(width: int, height: int) -> Camera:
    return Camera(
        CameraCfg(
            prim_path="/World/ExcavatorTeleopCamera",
            update_period=0.0,
            height=int(height),
            width=int(width),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=34.0,
                focus_distance=30.0,
                horizontal_aperture=24.0,
                clipping_range=(0.1, 200.0),
            ),
        )
    )


def _rgb(camera: Camera) -> np.ndarray:
    image = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
    if image.dtype != np.uint8:
        image = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(image[..., :3])


def _phase_at(times: np.ndarray, phases: list[str], elapsed_s: float) -> str:
    index = min(max(int(np.searchsorted(times, elapsed_s, side="right") - 1), 0), len(phases) - 1)
    return phases[index]


def _target_at(times: np.ndarray, targets: np.ndarray, elapsed_s: float) -> np.ndarray:
    query = min(max(float(elapsed_s), float(times[0])), float(times[-1]))
    return np.asarray(
        [np.interp(query, times, targets[:, axis]) for axis in range(targets.shape[1])],
        dtype=np.float32,
    )


def _set_follow_camera(camera: Camera, device: str, swing_rad: float) -> None:
    cosine, sine = math.cos(float(swing_rad)), math.sin(float(swing_rad))
    rotation = np.asarray(((cosine, -sine), (sine, cosine)), dtype=np.float32)
    eye_xy = rotation @ np.asarray((20.0, -22.0), dtype=np.float32)
    target_xy = rotation @ np.asarray((0.0, 2.2), dtype=np.float32)
    camera.set_world_poses_from_view(
        torch.tensor(
            [[float(eye_xy[0]), float(eye_xy[1]), 13.0]],
            device=device,
            dtype=torch.float32,
        ),
        torch.tensor(
            [[float(target_xy[0]), float(target_xy[1]), 4.4]],
            device=device,
            dtype=torch.float32,
        ),
    )


def _label(
    rgb: np.ndarray,
    phase: str,
) -> np.ndarray:
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    cv2.rectangle(overlay, (22, 22), (850, 88), (10, 14, 18), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(
        frame,
        f"HUMAN TELEOP REPLAY - {phase.upper()}",
        (46, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.02,
        TITLE_COLOR_BGR,
        2,
        cv2.LINE_AA,
    )
    return frame


def main() -> int:
    reference_path = Path(args_cli.reference).resolve()
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)
    if not EXCAVATOR_USD.is_file():
        raise FileNotFoundError(EXCAVATOR_USD)
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    times, targets, phases = _load_reference(reference_path)
    source_metadata = _load_json(reference_path.with_name("metadata.json"))
    source_quality = _load_json(reference_path.with_name("quality_report.json"))
    print(
        f"[teleop-replay] source={reference_path} rows={len(times)} duration={times[-1]:.3f}s "
        f"phases={list(dict.fromkeys(phases))}",
        flush=True,
    )

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, render_interval=1, device=str(args_cli.device)))
    spawn_ground_plane(prim_path="/World/Ground", cfg=GroundPlaneCfg(size=(70.0, 70.0)))
    light = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.94, 0.95, 1.0))
    light.func("/World/DomeLight", light)
    excavator = Articulation(
        ArticulationCfg(
            prim_path="/World/Excavator",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(EXCAVATOR_USD),
                activate_contact_sensors=False,
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, SPAWN_Z_M),
                joint_pos={name: float(value) for name, value in zip(JOINT_NAMES, targets[0])},
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=list(JOINT_NAMES),
                    stiffness=5.0e7,
                    damping=5.0e6,
                    effort_limit_sim=5.0e6,
                )
            },
        )
    )
    camera = _camera(args_cli.width, args_cli.height)
    sim.reset()
    excavator.reset()
    camera.reset()
    names = list(excavator.joint_names)
    joint_ids = [names.index(name) for name in JOINT_NAMES]

    dt = float(sim.get_physics_dt())
    # The referenced articulation's fixed-root startup initially exposes its
    # authored zero pose before Isaac Lab's configured state reaches PhysX.
    # Settle at the first recorded operator target before t=0 so startup is not
    # misreported as teleoperation tracking error or included in the GIF.
    warmup_steps = int(round(max(float(args_cli.warmup_s), 0.0) / dt))
    first_target = torch.as_tensor(targets[0:1], device=excavator.device, dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(warmup_steps):
            excavator.set_joint_position_target(first_target, joint_ids=joint_ids)
            excavator.write_data_to_sim()
            sim.step(render=False)
            excavator.update(dt)
    initial_error = float(
        np.max(np.abs(_tensor(excavator.data.joint_pos)[0, joint_ids].detach().cpu().numpy() - targets[0]))
    )
    print(
        f"[teleop-replay] warmup={warmup_steps} steps initial_error={math.degrees(initial_error):.3f}deg",
        flush=True,
    )
    capture_stride = max(int(round((1.0 / float(args_cli.fps)) / dt)), 1)
    total_duration = float(times[-1]) + max(float(args_cli.tail_s), 0.0)
    total_steps = int(math.ceil(total_duration / dt))
    video_path = output_dir / "excavator_teleop_replay.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args_cli.fps),
        (int(args_cli.width), int(args_cli.height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {video_path}")

    measured: list[np.ndarray] = []
    commanded: list[np.ndarray] = []
    captured_phases: set[str] = set()
    try:
        with torch.inference_mode():
            for step in range(total_steps + 1):
                elapsed = step * dt
                target = _target_at(times, targets, elapsed)
                target_tensor = torch.as_tensor(target[None, :], device=excavator.device, dtype=torch.float32)
                excavator.set_joint_position_target(target_tensor, joint_ids=joint_ids)
                excavator.write_data_to_sim()
                sim.step(render=False)
                excavator.update(dt)
                actual = _tensor(excavator.data.joint_pos)[0, joint_ids].detach().cpu().numpy().copy()
                measured.append(actual)
                commanded.append(target.copy())
                if step % capture_stride:
                    continue
                phase = _phase_at(times, phases, elapsed)
                _set_follow_camera(camera, excavator.device, float(actual[0]))
                sim.render()
                camera.update(dt, force_recompute=True)
                frame = _label(_rgb(camera), phase)
                writer.write(frame)
                if phase not in captured_phases:
                    safe_phase = re.sub(r"[^a-z0-9]+", "_", phase.lower()).strip("_") or "teleop"
                    cv2.imwrite(
                        str(output_dir / f"phase_{len(captured_phases):02d}_{safe_phase}.png"),
                        frame,
                    )
                    captured_phases.add(phase)
    finally:
        writer.release()

    measured_array = np.stack(measured)
    commanded_array = np.stack(commanded)
    absolute_error = np.abs(commanded_array - measured_array)
    ranges = measured_array.max(axis=0) - measured_array.min(axis=0)
    p95_error = np.percentile(absolute_error, 95, axis=0)
    tracking_tolerance_rad = math.radians(float(args_cli.p95_tracking_tolerance_deg))
    report = {
        "source": EXCAVATOR_USD.resolve().relative_to(ROOT).as_posix(),
        "trajectory_type": "recorded_human_teleoperation_joint_targets",
        "source_reference": reference_path.relative_to(ROOT).as_posix(),
        "source_reference_sha256": _sha256(reference_path),
        "source_script": source_metadata.get("script"),
        "source_attempt_index": source_metadata.get("attempt_index"),
        "source_capture_ready_for_replay": source_quality.get("capture_ready_for_replay"),
        "source_retained_bed_mass_kg": source_quality.get("retained_bed_mass_kg"),
        "source_collision_steps": source_quality.get("collision_steps"),
        "reference_rows": len(times),
        "reference_duration_s": float(times[-1]),
        "replay_phases": list(dict.fromkeys(phases)),
        "physics_hz": float(1.0 / dt),
        "warmup_s": float(args_cli.warmup_s),
        "post_warmup_initial_error_deg": float(math.degrees(initial_error)),
        "joint_names": list(JOINT_NAMES),
        "joint_motion_range_deg": {name: float(math.degrees(ranges[index])) for index, name in enumerate(JOINT_NAMES)},
        "tracking_error_deg": {
            name: {
                "rms": float(math.degrees(np.sqrt(np.mean(absolute_error[:, index] ** 2)))),
                "p95": float(math.degrees(p95_error[index])),
                "max": float(math.degrees(np.max(absolute_error[:, index]))),
            }
            for index, name in enumerate(JOINT_NAMES)
        },
        "all_joints_moved": bool(np.all(ranges > 0.10)),
        "p95_tracking_tolerance_deg": float(args_cli.p95_tracking_tolerance_deg),
        "p95_tracking_within_tolerance": bool(np.all(p95_error < tracking_tolerance_rad)),
        "artifacts": {"video": video_path.name},
    }
    (output_dir / "validation_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not report["all_joints_moved"] or not report["p95_tracking_within_tolerance"]:
        print("[teleop-replay] FAIL: recorded trajectory was not tracked faithfully", flush=True)
        return 1
    print(f"[teleop-replay] PASS: evidence written to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        error_dir = Path(args_cli.output_dir).resolve()
        error_dir.mkdir(parents=True, exist_ok=True)
        (error_dir / "record_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close()
    sys.exit(code)
