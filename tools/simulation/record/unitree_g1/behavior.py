"""Record a closed-loop SONIC/WBC start, walk, run, and stop sequence.

The G1 is simulated under gravity and ground contact in PhysX. The balance and
locomotion policies run on the measured articulation state every 60 Hz physics
step; no joint trajectory or root motion is replayed.

Run through Isaac Lab's launcher::

    isaaclab.bat -p tools/simulation/record/unitree_g1/behavior.py --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "asset_media" / "isaac" / "dynamics" / "unitree_g1"
G1_USD = ROOT / "assets" / "unitree_g1" / "g1_gear_wbc.usda"
TITLE_COLOR_BGR = (0, 215, 255)
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--walk-speed", "--walk_speed", dest="walk_speed", type=float, default=0.45)
    parser.add_argument("--run-speed", "--run_speed", dest="run_speed", type=float, default=1.60)
    parser.add_argument("--start-s", "--start_s", dest="start_s", type=float, default=1.5)
    parser.add_argument("--walk-s", "--walk_s", dest="walk_s", type=float, default=3.2)
    parser.add_argument("--run-s", "--run_s", dest="run_s", type=float, default=3.2)
    parser.add_argument("--stop-s", "--stop_s", dest="stop_s", type=float, default=2.8)
    parser.add_argument("--ramp-s", "--ramp_s", dest="ramp_s", type=float, default=0.75)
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
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane  # noqa: E402

from robots.unitree_g1.isaaclab_controller import (  # noqa: E402
    SonicWbcWalker,
    make_g1_articulation_cfg,
)
from tools.common.recording import tensor_value as _tensor  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _camera(width: int, height: int) -> Camera:
    return Camera(
        CameraCfg(
            prim_path="/World/UnitreeG1Camera",
            update_period=0.0,
            height=int(height),
            width=int(width),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=36.0,
                focus_distance=7.0,
                horizontal_aperture=24.0,
                clipping_range=(0.02, 100.0),
            ),
        )
    )


def _rgb(camera: Camera) -> np.ndarray:
    image = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
    if image.dtype != np.uint8:
        image = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(image[..., :3])


def _label(rgb: np.ndarray, phase: str) -> np.ndarray:
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    cv2.rectangle(overlay, (22, 22), (680, 88), (10, 14, 18), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(
        frame,
        f"UNITREE G1 - {phase}",
        (46, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.02,
        TITLE_COLOR_BGR,
        2,
        cv2.LINE_AA,
    )
    return frame


def _set_follow_camera(camera: Camera, device: str, root_position: np.ndarray) -> None:
    x, y = float(root_position[0]), float(root_position[1])
    camera.set_world_poses_from_view(
        torch.tensor([[x + 4.4, y - 5.2, 2.45]], device=device, dtype=torch.float32),
        torch.tensor([[x + 0.1, y, 0.82]], device=device, dtype=torch.float32),
    )


def _deactivate_embedded_floor() -> None:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    floor = stage.GetPrimAtPath("/World/UnitreeG1/Geometry/floor")
    if floor and floor.IsValid():
        floor.SetActive(False)


def _lerp(start: float, end: float, alpha: float) -> float:
    return start + (end - start) * float(np.clip(alpha, 0.0, 1.0))


def _command_at(elapsed_s: float) -> tuple[str, float]:
    start_end = float(args_cli.start_s)
    walk_end = start_end + float(args_cli.walk_s)
    run_end = walk_end + float(args_cli.run_s)
    ramp = max(float(args_cli.ramp_s), 1.0e-6)
    if elapsed_s < start_end:
        return "START", 0.0
    if elapsed_s < walk_end:
        return "WALKING", _lerp(0.0, float(args_cli.walk_speed), (elapsed_s - start_end) / ramp)
    if elapsed_s < run_end:
        return "RUNNING", _lerp(
            float(args_cli.walk_speed),
            float(args_cli.run_speed),
            (elapsed_s - walk_end) / ramp,
        )
    stop_elapsed = elapsed_s - run_end
    if stop_elapsed < ramp:
        return "STOPPING", _lerp(float(args_cli.run_speed), 0.0, stop_elapsed / ramp)
    return "STOPPED", 0.0


def _phase_metrics(samples: list[dict[str, object]], phase: str) -> dict[str, float]:
    selected = [sample for sample in samples if sample["phase"] == phase]
    speeds = np.asarray([sample["speed_mps"] for sample in selected], dtype=np.float64)
    if not len(speeds):
        return {"mean_speed_mps": 0.0, "peak_speed_mps": 0.0}
    return {
        "mean_speed_mps": float(np.mean(speeds)),
        "peak_speed_mps": float(np.max(speeds)),
    }


def main() -> int:
    if not G1_USD.is_file():
        raise FileNotFoundError(G1_USD)
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    physics_hz = 60.0
    sim = SimulationContext(SimulationCfg(dt=1.0 / physics_hz, render_interval=1, device=str(args_cli.device)))
    spawn_ground_plane(
        prim_path="/World/Ground",
        cfg=GroundPlaneCfg(size=(40.0, 20.0), color=(0.18, 0.20, 0.23)),
    )
    dome = sim_utils.DomeLightCfg(intensity=1050.0, color=(0.88, 0.92, 1.0))
    dome.func("/World/DomeLight", dome)
    key = sim_utils.DistantLightCfg(intensity=650.0, color=(1.0, 0.90, 0.72), angle=1.2)
    key.func("/World/KeyLight", key, translation=(4.0, -3.0, 8.0))

    robot = Articulation(make_g1_articulation_cfg())
    camera = _camera(args_cli.width, args_cli.height)
    _deactivate_embedded_floor()
    sim.reset()
    robot.reset()
    camera.reset()
    walker = SonicWbcWalker(robot, device=str(robot.device))
    walker.reset()

    total_duration_s = float(args_cli.start_s) + float(args_cli.walk_s) + float(args_cli.run_s) + float(args_cli.stop_s)
    total_steps = int(math.ceil(total_duration_s * physics_hz))
    capture_stride = max(int(round(physics_hz / float(args_cli.fps))), 1)
    video_path = output_dir / "unitree_g1_wbc_walk.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args_cli.fps),
        (int(args_cli.width), int(args_cli.height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {video_path}")

    samples: list[dict[str, object]] = []
    previous_xy = walker.root_position[:2].copy()
    capture_count = 0
    try:
        with torch.inference_mode():
            for step in range(total_steps + 1):
                elapsed_s = step / physics_hz
                phase, vx = _command_at(elapsed_s)
                walker.set_command(vx=vx)
                walker.on_physics_step()
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(1.0 / physics_hz)

                position = walker.root_position
                speed_mps = float(np.linalg.norm(position[:2] - previous_xy) * physics_hz)
                previous_xy = position[:2].copy()
                samples.append(
                    {
                        "time_s": elapsed_s,
                        "phase": phase,
                        "command_vx_mps": vx,
                        "position_m": position.tolist(),
                        "speed_mps": speed_mps,
                    }
                )
                if walker.fallen:
                    raise RuntimeError(f"G1 fell at t={elapsed_s:.2f}s, pelvis_z={position[2]:.3f}m")
                if step % capture_stride:
                    continue
                _set_follow_camera(camera, str(robot.device), position)
                sim.render()
                camera.update(1.0 / physics_hz, force_recompute=True)
                frame = _label(_rgb(camera), phase)
                writer.write(frame)
                if capture_count in {0, 75, 150, 240, int(total_duration_s * args_cli.fps)}:
                    cv2.imwrite(str(output_dir / f"frame_{capture_count:03d}.png"), frame)
                capture_count += 1
    finally:
        writer.release()

    start_position = np.asarray(samples[0]["position_m"], dtype=np.float64)
    final_position = np.asarray(samples[-1]["position_m"], dtype=np.float64)
    walk_metrics = _phase_metrics(samples, "WALKING")
    run_metrics = _phase_metrics(samples, "RUNNING")
    stopped_metrics = _phase_metrics(samples[-int(0.75 * physics_hz) :], "STOPPED")
    final_speed = float(np.mean([sample["speed_mps"] for sample in samples[-30:]]))
    report = {
        "recording_type": "closed-loop SONIC/WBC under Isaac Sim PhysX",
        "asset": G1_USD.relative_to(ROOT).as_posix(),
        "asset_sha256": _sha256(G1_USD),
        "policies": {
            "balance": "models/unitree_g1/sonic_wbc/balance.npz",
            "locomotion": "models/unitree_g1/sonic_wbc/walk.npz",
        },
        "physics_hz": physics_hz,
        "recorded_frames": capture_count,
        "recorded_fps": int(args_cli.fps),
        "duration_s": total_duration_s,
        "commands_mps": {
            "walk": float(args_cli.walk_speed),
            "run": float(args_cli.run_speed),
            "stop": 0.0,
        },
        "phase_metrics": {
            "walking": walk_metrics,
            "running": run_metrics,
            "stopped": stopped_metrics,
        },
        "travel_distance_m": float(np.linalg.norm(final_position[:2] - start_position[:2])),
        "minimum_pelvis_z_m": float(min(sample["position_m"][2] for sample in samples)),
        "final_speed_mps": final_speed,
        "fell": walker.fallen,
        "artifacts": {"video": video_path.name},
    }
    report["checks"] = {
        "running_faster_than_walking": bool(run_metrics["mean_speed_mps"] > 1.20 * walk_metrics["mean_speed_mps"]),
        "stopped_at_end": bool(final_speed < 0.15),
        "remained_upright": bool(not walker.fallen and report["minimum_pelvis_z_m"] > 0.45),
    }
    (output_dir / "recording_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not all(report["checks"].values()):
        raise RuntimeError(f"G1 behavior checks failed: {report['checks']}")
    print(f"[g1-recording] PASS: closed-loop behavior written to {output_dir}", flush=True)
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
