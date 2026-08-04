"""Render and physically validate the haul-truck collision model.

The run produces:

* normal and PhysX-collider views of the parked truck;
* a frame while material is falling and a frame after it settles;
* retention metrics after an additional stationary hold;
* a video of the loaded truck leaving the loading zone with rolling wheels.

Run through Isaac Lab's Python. Cameras are enabled automatically::

    isaaclab.bat -p tools/simulation/validate/loading_mission/truck_loading.py --headless
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
DEFAULT_OUTPUT = ROOT / "artifacts" / "truck_validation"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-config", "--task_config", dest="task_config", type=str, default=str(DEFAULT_TASK_CONFIG)
    )
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--grain-diameter", "--grain_diameter", dest="grain_diameter", type=float, default=0.28)
    parser.add_argument("--grid-nx", "--grid_nx", dest="grid_nx", type=int, default=12)
    parser.add_argument("--grid-ny", "--grid_ny", dest="grid_ny", type=int, default=14)
    parser.add_argument("--grid-layers", "--grid_layers", dest="grid_layers", type=int, default=5)
    parser.add_argument("--settle-s", "--settle_s", dest="settle_s", type=float, default=8.0)
    parser.add_argument("--hold-s", "--hold_s", dest="hold_s", type=float, default=3.0)
    parser.add_argument("--departure-s", "--departure_s", dest="departure_s", type=float, default=7.0)
    parser.add_argument(
        "--departure-distance", "--departure_distance", dest="departure_distance", type=float, default=24.0
    )
    parser.add_argument("--fps", type=int, default=20)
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
import omni.usd  # noqa: E402
import torch  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from data_pipeline.common.config_utils import load_task_config, write_json_atomic  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env  # noqa: E402
from robots.komatsu_hd785.truck_motion import TruckDepartureController, wheel_angle_degrees  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    TRUCK_LADLE_BED_HI,
    TRUCK_LADLE_BED_LO,
    TRUCK_SCENE_OFFSET_XY,
    TRUCK_TRANSLATION,
)
from tools.common.recording import tensor_value as _tensor  # noqa: E402


def _camera(width: int, height: int) -> Camera:
    cfg = CameraCfg(
        prim_path="/World/TruckValidationCamera",
        update_period=0.0,
        height=int(height),
        width=int(width),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=30.0,
            horizontal_aperture=24.0,
            clipping_range=(0.1, 1000.0),
        ),
    )
    return Camera(cfg=cfg)


def _set_camera(camera: Camera, raw_env, eye, target) -> None:
    eye_tensor = torch.tensor([eye], device=raw_env.device, dtype=torch.float32)
    target_tensor = torch.tensor([target], device=raw_env.device, dtype=torch.float32)
    camera.set_world_poses_from_view(eye_tensor, target_tensor)


def _render_camera(camera: Camera, raw_env, warmup: int = 2) -> np.ndarray:
    for _ in range(max(int(warmup), 1)):
        raw_env.sim.render()
        camera.update(float(raw_env.cfg.sim.dt), force_recompute=True)
    rgb = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb[..., :3])


def _label_frame(rgb: np.ndarray, title: str, lines: list[str]) -> np.ndarray:
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    box_height = 68 + 30 * len(lines)
    cv2.rectangle(overlay, (18, 18), (min(frame.shape[1] - 18, 820), box_height), (10, 14, 18), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(frame, title, (38, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 220, 255), 2, cv2.LINE_AA)
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (38, 94 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
    return frame


def _save_camera_image(path: Path, camera: Camera, raw_env, title: str, lines: list[str]) -> np.ndarray:
    frame = _label_frame(_render_camera(camera, raw_env), title, lines)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"Unable to write image: {path}")
    return frame


def _save_collision_source_image(path: Path, camera: Camera, raw_env, collider_count: int) -> None:
    """Color the exact visual meshes used as PhysX collision inputs."""

    stage = omni.usd.get_context().get_stage()
    material = UsdShade.Material.Define(stage, "/World/ValidationLooks/CollisionInput")
    shader = UsdShade.Shader.Define(stage, "/World/ValidationLooks/CollisionInput/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.02, 0.55))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.0, 0.06))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    bindings = []
    for prim in stage.Traverse():
        if "/HaulTruck/" not in str(prim.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        binding_api = UsdShade.MaterialBindingAPI.Apply(prim)
        relationship = binding_api.GetDirectBindingRel()
        bindings.append((relationship, list(relationship.GetTargets())))
        binding_api.Bind(material)
    try:
        _save_camera_image(
            path,
            camera,
            raw_env,
            "Collision-source alignment",
            [
                f"Magenta: {collider_count} rendered meshes passed to PhysX",
                "Same dump body, chassis, suspension, and six tire surfaces",
            ],
        )
    finally:
        for relationship, targets in bindings:
            relationship.SetTargets(targets)


def _collider_manifest() -> dict:
    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.BBoxCache(0.0, ["default", "render"])
    colliders = []
    for prim in stage.Traverse():
        if "/HaulTruck/" not in str(prim.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        colliders.append(
            {
                "path": str(prim.GetPath()),
                "visual_mesh_is_collision_source": prim.IsA(UsdGeom.Mesh),
                "world_aabb_min": [round(float(value), 4) for value in bounds.GetMin()],
                "world_aabb_max": [round(float(value), 4) for value in bounds.GetMax()],
                "approximation": str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()),
            }
        )
    return {"collider_count": len(colliders), "colliders": colliders}


def _drop_grid(raw_env, nx: int, ny: int, layers: int) -> int:
    grains = raw_env._grains
    poses = _tensor(grains.data.body_link_pose_w)[0:1].clone()
    velocities = _tensor(grains.data.body_com_vel_w)[0:1].clone()
    points = []
    x_values = np.linspace(-9.05, -5.28, int(nx), dtype=np.float32) + float(TRUCK_SCENE_OFFSET_XY[0])
    y_values = np.linspace(-5.05, -0.42, int(ny), dtype=np.float32) + float(TRUCK_SCENE_OFFSET_XY[1])
    for layer in range(int(layers)):
        for x_index, x in enumerate(x_values):
            for y_index, y in enumerate(y_values):
                stagger = 0.045 if (layer + x_index + y_index) % 2 else -0.045
                points.append((float(x), float(y + stagger), 5.75 + 0.34 * layer))
    if len(points) != poses.shape[1]:
        raise RuntimeError(f"Drop grid has {len(points)} points for {poses.shape[1]} grains")
    origin = raw_env.scene.env_origins[0]
    poses[0, :, :3] = torch.as_tensor(points, device=raw_env.device) + origin
    poses[0, :, 3:7] = 0.0
    poses[0, :, 3] = 1.0
    velocities.zero_()
    env_ids = torch.tensor([0], device=raw_env.device)
    grains.write_body_link_pose_to_sim_index(body_poses=poses, env_ids=env_ids)
    grains.write_body_com_velocity_to_sim_index(body_velocities=velocities, env_ids=env_ids)
    return len(points)


def _retained_ids(raw_env) -> torch.Tensor:
    positions = _tensor(raw_env._grains.data.body_link_pos_w)[0] - raw_env.scene.env_origins[0]
    return (
        (
            (positions[:, 0] >= float(TRUCK_LADLE_BED_LO[0]) - 0.15)
            & (positions[:, 0] <= float(TRUCK_LADLE_BED_HI[0]) + 0.15)
            & (positions[:, 1] >= float(TRUCK_LADLE_BED_LO[1]) - 0.15)
            & (positions[:, 1] <= float(TRUCK_LADLE_BED_HI[1]) + 0.15)
            & (positions[:, 2] >= 1.8)
            & (positions[:, 2] <= 7.5)
        )
        .nonzero(as_tuple=False)
        .squeeze(-1)
    )


def _step_env(env, raw_env, seconds: float, camera: Camera | None = None) -> None:
    steps = max(int(round(float(seconds) / float(raw_env.step_dt))), 1)
    actions = torch.zeros((1, 4), device=raw_env.device)
    with torch.inference_mode():
        for _ in range(steps):
            env.step(actions)
            if camera is not None:
                camera.update(float(raw_env.step_dt), force_recompute=True)


def _write_departure_video(path: Path, env, raw_env, camera: Camera, controller: TruckDepartureController) -> None:
    fps = int(args_cli.fps)
    frames = max(int(round(float(args_cli.departure_s) * fps)), 2)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(args_cli.width), int(args_cli.height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {path}")

    departure_mid_y = float(TRUCK_TRANSLATION[1]) - 0.5 * float(args_cli.departure_distance)
    _set_camera(camera, raw_env, (30.0, departure_mid_y, 19.0), (-6.0, departure_mid_y, 2.5))
    physics_per_frame = max(int(round((1.0 / fps) / float(raw_env.cfg.sim.dt))), 1)
    try:
        with torch.inference_mode():
            for frame_index in range(frames):
                progress = frame_index / float(frames - 1)
                state = controller.move_to_progress(progress, float(args_cli.departure_distance))
                for _ in range(physics_per_frame):
                    raw_env.sim.step(render=False)
                    raw_env.scene.update(float(raw_env.cfg.sim.dt))
                controller.sync_cargo()
                raw_env.sim.forward()
                rgb = _render_camera(camera, raw_env, warmup=1)
                bgr = _label_frame(
                    rgb,
                    "Loaded truck departure",
                    [
                        f"Travel: {state.offset_m:5.1f} / {float(args_cli.departure_distance):.1f} m",
                        f"Cargo carried: {state.cargo_count} grains",
                        f"Wheel rigs: {controller.physical_wheel_count} physical wheels",
                    ],
                )
                writer.write(bgr)
    finally:
        writer.release()


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))

    expected_grains = int(args_cli.grid_nx) * int(args_cli.grid_ny) * int(args_cli.grid_layers)
    overrides = {
        "env.dem_grid_nx": int(args_cli.grid_nx),
        "env.dem_grid_ny": int(args_cli.grid_ny),
        "env.dem_grid_layers": int(args_cli.grid_layers),
        "env.grain_diameter": float(args_cli.grain_diameter),
        "env.grain_spacing_scale": 1.12,
        "env.episode_length_s": float(args_cli.settle_s + args_cli.hold_s + args_cli.departure_s + 20.0),
        "env.sim.render_interval": 6,
    }
    env = make_replay_env(
        task_cfg,
        str(task_cfg["gym_task"]),
        1,
        float(args_cli.settle_s + args_cli.hold_s + args_cli.departure_s + 20.0),
        42,
        args_cli.device,
        extra_overrides=overrides,
    )
    raw_env = env.unwrapped
    camera = None
    try:
        print("[truck-validation] resetting environment", flush=True)
        env.reset()
        print("[truck-validation] creating evidence camera", flush=True)
        camera = _camera(args_cli.width, args_cli.height)
        # The DirectRLEnv has already emitted PHYSICS_READY by this point. A
        # reset emits it again so the newly registered camera can initialize.
        raw_env.sim.reset()
        camera.reset()
        env.reset()
        print("[truck-validation] warming renderer", flush=True)
        parked_view_y = float(TRUCK_TRANSLATION[1]) + 1.72
        _set_camera(
            camera,
            raw_env,
            (-16.5, -1.5 + float(TRUCK_SCENE_OFFSET_XY[1]), 7.6),
            (TRUCK_TRANSLATION[0], parked_view_y, 2.8),
        )
        _step_env(env, raw_env, 0.3, camera)

        manifest = _collider_manifest()
        _save_camera_image(
            output_dir / "01_truck_visual.png",
            camera,
            raw_env,
            "Rendered truck",
            [
                f"Collision inputs: {manifest['collider_count']} matching visual meshes",
                "Load body, chassis, suspension, and six tires",
            ],
        )
        collision_path = output_dir / "02_collision_sources.png"
        _save_collision_source_image(
            collision_path,
            camera,
            raw_env,
            manifest["collider_count"],
        )

        dropped = _drop_grid(raw_env, args_cli.grid_nx, args_cli.grid_ny, args_cli.grid_layers)
        if dropped != expected_grains:
            raise RuntimeError(f"Expected {expected_grains} dropped grains, got {dropped}")
        _set_camera(
            camera,
            raw_env,
            (-14.0, 4.0 + float(TRUCK_SCENE_OFFSET_XY[1]), 10.5),
            (-7.1, -2.9 + float(TRUCK_SCENE_OFFSET_XY[1]), 3.3),
        )
        _step_env(env, raw_env, 0.55, camera)
        _save_camera_image(
            output_dir / "03_material_drop.png",
            camera,
            raw_env,
            "Physical drop test",
            [f"{dropped} rigid grains released above the bed", "Gravity and PhysX contacts enabled"],
        )

        remaining_settle = max(float(args_cli.settle_s) - 0.55, 0.1)
        _step_env(env, raw_env, remaining_settle, camera)
        settled_ids = _retained_ids(raw_env)
        settled_count = int(settled_ids.numel())
        _step_env(env, raw_env, float(args_cli.hold_s), camera)
        held_ids = _retained_ids(raw_env)
        held_count = int(held_ids.numel())
        retention = held_count / max(float(dropped), 1.0)
        hold_loss = settled_count - held_count

        _save_camera_image(
            output_dir / "04_material_retained.png",
            camera,
            raw_env,
            "Material retained after settling",
            [
                f"Held: {held_count}/{dropped} ({100.0 * retention:.1f}%)",
                f"Additional {float(args_cli.hold_s):.1f} s stationary hold loss: {hold_loss}",
            ],
        )

        controller = TruckDepartureController(raw_env)
        cargo_count = controller.capture_cargo()
        video_path = output_dir / "05_loaded_truck_departure.mp4"
        _write_departure_video(video_path, env, raw_env, camera, controller)
        final_frame = _label_frame(
            _render_camera(camera, raw_env),
            "Truck clear of loading zone",
            [
                f"Departure distance: {controller.state.offset_m:.1f} m",
                f"Cargo carried: {controller.state.cargo_count} grains",
                f"Wheel rigs: {controller.physical_wheel_count}",
            ],
        )
        final_path = output_dir / "06_departure_final.png"
        if not cv2.imwrite(str(final_path), final_frame):
            raise RuntimeError(f"Unable to write image: {final_path}")

        wheel_radii = sorted({round(float(wheel["radius"]), 4) for wheel in controller.wheels})
        final_wheel_angles = [
            round(wheel_angle_degrees(-controller.state.offset_m, radius), 2) for radius in wheel_radii
        ]
        cargo_pose_error = controller.max_cargo_pose_error_m()

        metrics = {
            **manifest,
            "collision_source_visualization": True,
            "dropped_grains": dropped,
            "retained_after_settle": settled_count,
            "retained_after_hold": held_count,
            "hold_loss": hold_loss,
            "retention_fraction": retention,
            "stationary_physics_test": True,
            "departure_cargo_mode": "rigid kinematic attachment after physical settling",
            "departure_cargo_count": cargo_count,
            "departure_cargo_max_pose_error_m": cargo_pose_error,
            "physical_wheel_count": controller.physical_wheel_count,
            "spinning_mesh_pieces": len(controller.wheels),
            "rolling_radii_m": wheel_radii,
            "final_wheel_rotation_degrees": final_wheel_angles,
            "departure_distance_m": controller.state.offset_m,
            "artifacts": {
                "truck_visual": "01_truck_visual.png",
                "collision_sources": collision_path.name,
                "material_drop": "03_material_drop.png",
                "material_retained": "04_material_retained.png",
                "departure_video": video_path.name,
                "departure_final": final_path.name,
            },
        }
        write_json_atomic(output_dir / "validation_metrics.json", metrics)
        print(json.dumps(metrics, indent=2), flush=True)

        if manifest["collider_count"] != 9:
            raise RuntimeError(f"Expected 9 truck colliders, found {manifest['collider_count']}")
        if retention < 0.95:
            raise RuntimeError(f"Truck retained only {100.0 * retention:.1f}% of the physical drop")
        if controller.physical_wheel_count != 6:
            raise RuntimeError(f"Expected 6 rolling wheels, rigged {controller.physical_wheel_count}")
        if cargo_pose_error > 1.0e-3:
            raise RuntimeError(f"Departing cargo drifted {cargo_pose_error:.6f} m from the truck bed")
        if not video_path.exists() or video_path.stat().st_size == 0:
            raise RuntimeError("Departure video was not produced")
        print(f"[truck-validation] PASS: evidence written to {output_dir}", flush=True)
    finally:
        if camera is not None:
            del camera
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
