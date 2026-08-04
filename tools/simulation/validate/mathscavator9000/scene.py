"""Capture visual evidence for the open pile and excavator access ramp.

Run through Isaac Lab's Python::

    isaaclab.bat -p tools/simulation/validate/mathscavator9000/scene.py
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
DEFAULT_OUTPUT = ROOT / "artifacts" / "scene_validation"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-config", "--task_config", dest="task_config", type=str, default=str(DEFAULT_TASK_CONFIG)
    )
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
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
from pxr import UsdGeom  # noqa: E402

from data_pipeline.common.config_utils import load_task_config, write_json_atomic  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    PLATFORM_CLEARANCE,
    PLATFORM_ELEVATION,
    POD_CENTER,
    POD_SIZE,
    RAMP_ANGLE,
    RAMP_COS,
    RAMP_RUN,
    RAMP_THICKNESS,
    RAMP_WIDTH,
    TRUCK_TRANSLATION,
)
from robots.mathscavator9000.sensors import (  # noqa: E402
    CAB_CAMERA_MODEL_BASE_ENV0,
    CAB_CAMERA_MODEL_HOUSING_ENV0,
    CAB_CAMERA_MODEL_LENS_ENV0,
    CAB_CAMERA_MODEL_MAST_ENV0,
)
from tools.common.recording import tensor_value as _tensor  # noqa: E402


def _camera() -> Camera:
    return Camera(
        cfg=CameraCfg(
            prim_path="/World/SceneValidationCamera",
            update_period=0.0,
            height=int(args_cli.height),
            width=int(args_cli.width),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=22.0,
                focus_distance=30.0,
                horizontal_aperture=24.0,
                clipping_range=(0.1, 1000.0),
            ),
        )
    )


def _set_camera(camera: Camera, raw_env, eye, target) -> None:
    camera.set_world_poses_from_view(
        torch.tensor([eye], device=raw_env.device, dtype=torch.float32),
        torch.tensor([target], device=raw_env.device, dtype=torch.float32),
    )


def _render(camera: Camera, raw_env) -> np.ndarray:
    for _ in range(3):
        raw_env.sim.render()
        camera.update(float(raw_env.cfg.sim.dt), force_recompute=True)
    rgb = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb[..., :3])


def _save_image(path: Path, camera: Camera, raw_env, title: str, subtitle: str) -> None:
    frame = cv2.cvtColor(_render(camera, raw_env), cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    cv2.rectangle(overlay, (18, 18), (min(frame.shape[1] - 18, 870), 118), (10, 14, 18), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(frame, title, (38, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (38, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"Unable to write image: {path}")


def _bounds(cache: UsdGeom.BBoxCache, stage, path: str) -> dict[str, list[float]]:
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise RuntimeError(f"Missing scene prim: {path}")
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return {
        "min": [float(value) for value in aligned.GetMin()],
        "max": [float(value) for value in aligned.GetMax()],
    }


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))

    env = make_replay_env(task_cfg, str(task_cfg["gym_task"]), 1, 5.0, 42, args_cli.device)
    raw_env = env.unwrapped
    camera = None
    try:
        env.reset()
        camera = _camera()
        raw_env.sim.reset()
        camera.reset()
        env.reset()

        actions = torch.zeros((1, 4), device=raw_env.device)
        settling_steps = 30
        with torch.inference_mode():
            for _ in range(settling_steps):
                env.step(actions)

        stage = omni.usd.get_context().get_stage()
        wall_paths = [str(prim.GetPath()) for prim in stage.Traverse() if "pit_wall" in prim.GetName().lower()]
        if wall_paths:
            raise RuntimeError(f"Open-pile validation found wall prims: {wall_paths}")

        grain_positions = _tensor(raw_env._grains.data.body_link_pos_w)[0].detach().cpu().numpy()
        grain_positions -= raw_env.scene.env_origins[0].detach().cpu().numpy()
        if grain_positions.shape != (3000, 3):
            raise RuntimeError(f"Expected realistic 3,000-stone mound, got {grain_positions.shape}")
        stone_diameters = np.asarray(raw_env._grain_diameters, dtype=np.float32)
        if not np.isclose(stone_diameters.min(), 0.10, atol=1.0e-6):
            raise RuntimeError(f"Expected 0.10 m minimum stone diameter, got {stone_diameters.min():.6f}")
        if not np.isclose(stone_diameters.max(), 1.00, atol=1.0e-6):
            raise RuntimeError(f"Expected 1.00 m maximum stone diameter, got {stone_diameters.max():.6f}")
        if np.unique(np.round(stone_diameters, decimals=4)).size <= 500:
            raise RuntimeError("Stone pile does not contain enough continuously varying sizes")
        pile_center = np.asarray(raw_env.cfg.mound_center_xy, dtype=np.float32)
        pile_radial = np.linalg.norm(grain_positions[:, :2] - pile_center, axis=1)
        pile_z = grain_positions[:, 2]
        low_radius = float(np.quantile(pile_radial[pile_z <= np.quantile(pile_z, 0.20)], 0.90))
        high_radius = float(np.quantile(pile_radial[pile_z >= np.quantile(pile_z, 0.90)], 0.90))
        if high_radius >= 0.60 * low_radius:
            raise RuntimeError(
                f"Pile is not sufficiently tapered: lower radius={low_radius:.3f}, upper radius={high_radius:.3f}"
            )
        pile_bounds = {
            "min": [float(value) for value in grain_positions.min(axis=0)],
            "max": [float(value) for value in grain_positions.max(axis=0)],
        }

        deck_path = "/World/envs/env_0/pod_deck"
        ramp_path = "/World/envs/env_0/pod_ramp"
        track_path = "/World/envs/env_0/Robot/base_link"
        truck_path = "/World/envs/env_0/HaulTruck"
        cache = UsdGeom.BBoxCache(0.0, ["default", "render", "proxy"])
        deck_bounds = _bounds(cache, stage, deck_path)
        ramp_bounds = _bounds(cache, stage, ramp_path)
        track_bounds = _bounds(cache, stage, track_path)
        camera_housing_bounds = _bounds(cache, stage, CAB_CAMERA_MODEL_HOUSING_ENV0)
        camera_lens_bounds = _bounds(cache, stage, CAB_CAMERA_MODEL_LENS_ENV0)
        camera_mast_bounds = _bounds(cache, stage, CAB_CAMERA_MODEL_MAST_ENV0)
        camera_base_bounds = _bounds(cache, stage, CAB_CAMERA_MODEL_BASE_ENV0)
        mast_gap = max(
            0.0,
            camera_mast_bounds["min"][2] - camera_housing_bounds["max"][2],
            camera_housing_bounds["min"][2] - camera_mast_bounds["max"][2],
        )
        if mast_gap > 0.01:
            raise RuntimeError(f"Cab camera mast does not meet housing: gap={mast_gap:.6f} m")
        base_gap = max(
            0.0,
            camera_mast_bounds["min"][2] - camera_base_bounds["max"][2],
            camera_base_bounds["min"][2] - camera_mast_bounds["max"][2],
        )
        if base_gap > 0.01:
            raise RuntimeError(f"Cab camera mast does not meet roof base: gap={base_gap:.6f} m")
        truck_prim = stage.GetPrimAtPath(truck_path)
        if not truck_prim.IsValid():
            raise RuntimeError(f"Missing scene prim: {truck_path}")
        truck_translation = [
            float(value) for value in UsdGeom.Xformable(truck_prim).GetLocalTransformation(0.0).ExtractTranslation()
        ]
        if not np.allclose(truck_translation, TRUCK_TRANSLATION, atol=1.0e-4):
            raise RuntimeError(f"Truck translation mismatch: stage={truck_translation}, expected={TRUCK_TRANSLATION}")

        track_clearance = [
            track_bounds["min"][0] - deck_bounds["min"][0],
            deck_bounds["max"][0] - track_bounds["max"][0],
            track_bounds["min"][1] - deck_bounds["min"][1],
            deck_bounds["max"][1] - track_bounds["max"][1],
        ]
        if min(track_clearance) < float(PLATFORM_CLEARANCE) - 0.02:
            raise RuntimeError(f"Track footprint does not have the required deck clearance: {track_clearance}")
        expected_ramp_bottom = float(-RAMP_THICKNESS * RAMP_COS)
        expected_ramp_top = float(PLATFORM_ELEVATION + POD_SIZE[2])
        if (
            abs(ramp_bounds["max"][2] - expected_ramp_top) > 0.02
            or abs(ramp_bounds["min"][2] - expected_ramp_bottom) > 0.02
        ):
            raise RuntimeError(f"Ramp does not bridge the elevated deck to ground: {ramp_bounds}")
        ramp_aabb_width = ramp_bounds["max"][0] - ramp_bounds["min"][0]
        if abs(ramp_aabb_width - float(RAMP_WIDTH)) > 0.02:
            raise RuntimeError(f"Ramp is rotated laterally instead of uphill: {ramp_bounds}")

        ramp_image = output_dir / "01_ramp_and_platform.png"
        _set_camera(camera, raw_env, (13.5, -21.0, 10.0), (0.0, -4.0, 1.0))
        _save_image(
            ramp_image,
            camera,
            raw_env,
            "Excavator platform and access ramp",
            f"Deck {POD_SIZE[0]:.2f} x {POD_SIZE[1]:.2f} m | "
            f"ramp run {RAMP_RUN:.2f} m | clearance {PLATFORM_CLEARANCE:.2f} m",
        )

        pile_image = output_dir / "02_open_pile.png"
        _set_camera(camera, raw_env, (12.5, 15.5, 9.5), (0.0, 4.4, 1.1))
        _save_image(
            pile_image,
            camera,
            raw_env,
            "Open 3,000-stone material pile",
            "Irregular convex stones: 0.10-1.00 m | no pit-wall prims",
        )

        default_view_image = output_dir / "03_default_view.png"
        _set_camera(camera, raw_env, raw_env.cfg.viewer_eye, raw_env.cfg.viewer_target)
        _save_image(
            default_view_image,
            camera,
            raw_env,
            "Default interactive camera",
            "Centered head-on along the excavator longitudinal axis",
        )

        camera_model_image = output_dir / "04_cab_camera_model.png"
        camera_center = 0.5 * (
            np.asarray(camera_housing_bounds["min"], dtype=np.float32)
            + np.asarray(camera_housing_bounds["max"], dtype=np.float32)
        )
        camera_eye = camera_center + np.asarray((-1.45, 1.25, 0.55), dtype=np.float32)
        _set_camera(camera, raw_env, tuple(camera_eye), tuple(camera_center))
        _save_image(
            camera_model_image,
            camera,
            raw_env,
            "Cab-mounted RGB-D camera",
            "Rugged RGB-D perception pod | optical center 0.30 m above roof",
        )

        metrics = {
            "pile_wall_prim_count": len(wall_paths),
            "pile_shape": "heterogeneous_stone_mound",
            "pile_grain_count": int(grain_positions.shape[0]),
            "stone_diameter_range_m": [float(stone_diameters.min()), float(stone_diameters.max())],
            "stone_diameter_quantiles_m": {
                "p50": float(np.quantile(stone_diameters, 0.50)),
                "p90": float(np.quantile(stone_diameters, 0.90)),
                "p98": float(np.quantile(stone_diameters, 0.98)),
            },
            "stone_size_variant_count": int(np.unique(np.round(stone_diameters, decimals=4)).size),
            "stone_color_count": int(np.unique(raw_env._grain_color_indices).size),
            "pile_settling_steps": settling_steps,
            "pile_settling_time_s": settling_steps * float(raw_env.step_dt),
            "pile_world_aabb": pile_bounds,
            "pile_lower_radius_p90_m": low_radius,
            "pile_upper_radius_p90_m": high_radius,
            "deck_size_m": [float(value) for value in POD_SIZE],
            "deck_center_m": [float(value) for value in POD_CENTER],
            "platform_clearance_m": float(PLATFORM_CLEARANCE),
            "platform_elevation_m": float(PLATFORM_ELEVATION),
            "ramp_width_m": float(RAMP_WIDTH),
            "ramp_horizontal_run_m": float(RAMP_RUN),
            "ramp_slope_degrees": float(np.degrees(RAMP_ANGLE)),
            "deck_world_aabb": deck_bounds,
            "ramp_world_aabb": ramp_bounds,
            "excavator_track_world_aabb": track_bounds,
            "cab_camera_housing_world_aabb": camera_housing_bounds,
            "cab_camera_lens_world_aabb": camera_lens_bounds,
            "cab_camera_mast_world_aabb": camera_mast_bounds,
            "cab_camera_base_world_aabb": camera_base_bounds,
            "cab_camera_housing_mast_gap_m": mast_gap,
            "cab_camera_mast_base_gap_m": base_gap,
            "track_edge_clearances_m": track_clearance,
            "truck_translation_m": truck_translation,
            "viewer_eye_m": [float(value) for value in raw_env.cfg.viewer_eye],
            "viewer_target_m": [float(value) for value in raw_env.cfg.viewer_target],
            "artifacts": {
                "ramp_and_platform": ramp_image.name,
                "open_pile": pile_image.name,
                "default_view": default_view_image.name,
                "cab_camera_model": camera_model_image.name,
            },
        }
        write_json_atomic(output_dir / "validation_metrics.json", metrics)
        print(json.dumps(metrics, indent=2), flush=True)
        print(f"[scene-validation] PASS: evidence written to {output_dir}", flush=True)
    finally:
        if camera is not None:
            del camera
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
