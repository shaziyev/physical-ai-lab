"""Record a real PhysX drop/impact/settle test for the public stone asset.

Run through Isaac Lab's launcher::

    isaaclab.bat -p tools/simulation/record/props/stone_drop.py --device cuda:0

The source USD supplies the rigid body, convex-hull collider, density, friction,
and restitution.  The script only creates a ground plane, camera, and initial
drop pose.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "asset_media" / "isaac" / "dynamics" / "stone"
STONE_USD = ROOT / "assets" / "props" / "stone_unit.usda"
TITLE_COLOR_BGR = (0, 215, 255)
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--drop-height-m", "--drop_height_m", dest="drop_height_m", type=float, default=3.0)
    parser.add_argument("--duration-s", "--duration_s", dest="duration_s", type=float, default=4.5)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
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
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane  # noqa: E402

from tools.common.recording import tensor_value as _tensor  # noqa: E402


def _camera(width: int, height: int) -> Camera:
    return Camera(
        CameraCfg(
            prim_path="/World/StoneDropCamera",
            update_period=0.0,
            height=int(height),
            width=int(width),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=22.5,
                focus_distance=5.0,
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


def _label(rgb: np.ndarray) -> np.ndarray:
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    cv2.rectangle(overlay, (18, 18), (600, 78), (10, 14, 18), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(
        frame,
        "STONE DROP - REAL PHYSX",
        (38, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        TITLE_COLOR_BGR,
        2,
        cv2.LINE_AA,
    )
    return frame


def main() -> int:
    if not STONE_USD.is_file():
        raise FileNotFoundError(STONE_USD)
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, render_interval=1, device=str(args_cli.device)))
    spawn_ground_plane(
        prim_path="/World/Ground",
        cfg=GroundPlaneCfg(
            size=(20.0, 20.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.82,
                dynamic_friction=0.74,
                restitution=0.0,
            ),
        ),
    )
    light = sim_utils.DomeLightCfg(intensity=2300.0, color=(0.94, 0.95, 1.0))
    light.func("/World/DomeLight", light)

    stone = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Stone",
            spawn=sim_utils.UsdFileCfg(usd_path=str(STONE_USD)),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(0.0, 0.0, float(args_cli.drop_height_m)),
                # Isaac Lab 3 beta uses XYZW quaternions for asset poses.
                rot=(0.110, -0.165, 0.110, 0.973),
            ),
        )
    )
    camera = _camera(args_cli.width, args_cli.height)
    sim.reset()
    stone.reset()
    camera.reset()
    camera.set_world_poses_from_view(
        torch.tensor([[6.4, -7.6, 4.2]], device=stone.device, dtype=torch.float32),
        torch.tensor([[0.0, 0.0, 1.45]], device=stone.device, dtype=torch.float32),
    )

    dt = float(sim.get_physics_dt())
    capture_stride = max(int(round((1.0 / float(args_cli.fps)) / dt)), 1)
    steps = int(round(float(args_cli.duration_s) / dt))
    video_path = output_dir / "stone_drop_and_settle.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args_cli.fps),
        (int(args_cli.width), int(args_cli.height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {video_path}")

    positions: list[list[float]] = []
    speeds: list[float] = []
    capture_count = 0
    try:
        with torch.inference_mode():
            for step in range(steps + 1):
                if step:
                    sim.step(render=False)
                    stone.update(dt)
                position = _tensor(stone.data.root_pos_w)[0].detach().cpu().numpy().copy()
                velocity = _tensor(stone.data.root_lin_vel_w)[0].detach().cpu().numpy().copy()
                speed = float(np.linalg.norm(velocity))
                positions.append([float(value) for value in position])
                speeds.append(speed)
                if step % capture_stride:
                    continue
                sim.render()
                camera.update(dt, force_recompute=True)
                frame = _label(_rgb(camera))
                writer.write(frame)
                if capture_count in {0, 18, 40, 72}:
                    cv2.imwrite(str(output_dir / f"frame_{capture_count:03d}.png"), frame)
                capture_count += 1
    finally:
        writer.release()

    start_z = float(positions[0][2])
    minimum_z = min(float(position[2]) for position in positions)
    final_speed = float(speeds[-1])
    report = {
        "source": STONE_USD.resolve().relative_to(ROOT).as_posix(),
        "drop_height_m": float(args_cli.drop_height_m),
        "duration_s": float(args_cli.duration_s),
        "start_root_z_m": start_z,
        "minimum_root_z_m": minimum_z,
        "peak_speed_mps": max(speeds),
        "final_speed_mps": final_speed,
        "settled": bool(final_speed < 0.08),
        "authored_evidence": {
            "collider": "convexHull",
            "density_kg_per_m3": 2500.0,
            "static_friction": 0.90,
            "dynamic_friction": 0.82,
            "restitution": 0.0,
        },
        "artifacts": {"video": video_path.name},
    }
    (output_dir / "validation_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not report["settled"]:
        print("[stone-drop] FAIL: stone did not settle by the end of the capture", flush=True)
        return 1
    print(f"[stone-drop] PASS: evidence written to {output_dir}", flush=True)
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
