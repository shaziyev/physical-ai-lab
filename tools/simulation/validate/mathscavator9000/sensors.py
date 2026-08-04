"""Validate and capture the cab RGB, depth, and LiDAR sensors.

Run through Isaac Lab's Python::

    isaaclab.bat -p tools/simulation/validate/mathscavator9000/sensors.py --viz none --device cuda:0
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
DEFAULT_OUTPUT = ROOT / "artifacts" / "sensor_validation"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-config", "--task_config", dest="task_config", type=str, default=str(DEFAULT_TASK_CONFIG)
    )
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--warmup-steps", "--warmup_steps", dest="warmup_steps", type=int, default=8)
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_pipeline.common.config_utils import load_task_config, write_json_atomic  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env  # noqa: E402
from robots.mathscavator9000.sensors import (  # noqa: E402
    CAB_CAMERA_PRIM_ENV0,
    CAM_HEIGHT,
    CAM_WIDTH,
    CAMERA_MOUNT_XY,
    CAMERA_OPTICAL_HEIGHT_ABOVE_ROOF,
    CAMERA_ROOF_Z_AT_OPTICAL_CENTER,
    DEPTH_MAX_M,
    LIDAR_CHANNELS,
    LIDAR_HORIZONTAL_RES_DEG,
    LIDAR_MAX_M,
    LIDAR_RAY_COUNT,
    cab_sensor_observations,
    load_mount,
)


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Unable to write image: {path}")


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))

    env = make_replay_env(
        task_cfg,
        str(task_cfg["gym_task"]),
        1,
        5.0,
        42,
        args_cli.device,
        extra_overrides={"env.enable_cab_sensors": True},
    )
    raw_env = env.unwrapped
    try:
        env.reset()
        actions = torch.zeros((1, 4), device=raw_env.device)
        with torch.inference_mode():
            for _ in range(max(int(args_cli.warmup_steps), 2)):
                env.step(actions)

        expected_sensors = {"cab_cam", "cab_lidar"}
        missing = expected_sensors - set(raw_env.scene.sensors)
        if missing:
            raise RuntimeError(f"Missing cab sensors: {sorted(missing)}")

        observations = cab_sensor_observations(raw_env)
        rgb = observations["rgb"][0].detach().cpu().numpy()
        depth = observations["depth"][0, ..., 0].detach().cpu().numpy()
        scan = observations["scan"][0, 0].detach().cpu().numpy()

        expected_rgb_shape = (CAM_HEIGHT, CAM_WIDTH, 3)
        if rgb.shape != expected_rgb_shape:
            raise RuntimeError(f"Unexpected RGB shape: {rgb.shape}, expected {expected_rgb_shape}")
        if depth.shape != (CAM_HEIGHT, CAM_WIDTH):
            raise RuntimeError(f"Unexpected depth shape: {depth.shape}")
        if scan.shape != (LIDAR_RAY_COUNT,):
            raise RuntimeError(f"Unexpected LiDAR shape: {scan.shape}")

        rgb_std = float(rgb.std())
        depth_hit_fraction = float(np.mean(depth < 0.999))
        cab_foreground_fraction = float(np.mean(depth[CAM_HEIGHT // 2 :] * DEPTH_MAX_M < 1.0))
        lidar_hit_fraction = float(np.mean(scan < 0.999))
        mount = load_mount()
        expected_camera_pos = (
            *CAMERA_MOUNT_XY,
            CAMERA_ROOF_Z_AT_OPTICAL_CENTER + CAMERA_OPTICAL_HEIGHT_ABOVE_ROOF,
        )
        if not np.allclose(mount["camera"]["pos"], expected_camera_pos, atol=1.0e-6):
            raise RuntimeError(f"Cab camera mount mismatch: {mount['camera']['pos']}, expected {expected_camera_pos}")
        if rgb_std < 2.0:
            raise RuntimeError(f"Cab RGB image is blank or nearly uniform: std={rgb_std:.3f}")
        if depth_hit_fraction < 0.05:
            raise RuntimeError(f"Cab depth has too few finite hits: {depth_hit_fraction:.3f}")
        if cab_foreground_fraction < 0.05:
            raise RuntimeError(
                f"Cab roof is not visible in the lower RGB-D frame: near-field fraction={cab_foreground_fraction:.3f}"
            )
        if lidar_hit_fraction < 0.05:
            raise RuntimeError(f"Cab LiDAR has too few finite hits: {lidar_hit_fraction:.3f}")

        rgb_path = output_dir / "01_cab_rgb.png"
        _write_image(rgb_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        depth_u8 = np.rint(np.clip(depth, 0.0, 1.0) * 255.0).astype(np.uint8)
        depth_color = cv2.applyColorMap(255 - depth_u8, cv2.COLORMAP_TURBO)
        depth_path = output_dir / "02_cab_depth.png"
        _write_image(depth_path, depth_color)

        horizontal_samples = int(round(360.0 / LIDAR_HORIZONTAL_RES_DEG))
        lidar_image = np.rint(np.clip(scan.reshape(LIDAR_CHANNELS, horizontal_samples), 0.0, 1.0) * 255.0)
        lidar_image = cv2.applyColorMap(255 - lidar_image.astype(np.uint8), cv2.COLORMAP_TURBO)
        lidar_image = cv2.resize(
            lidar_image, (horizontal_samples * 4, LIDAR_CHANNELS * 8), interpolation=cv2.INTER_NEAREST
        )
        lidar_path = output_dir / "03_cab_lidar_range.png"
        _write_image(lidar_path, lidar_image)

        metrics = {
            "camera_prim": CAB_CAMERA_PRIM_ENV0,
            "mount": mount,
            "rgb": {"shape": list(rgb.shape), "dtype": str(rgb.dtype), "std": rgb_std},
            "depth": {
                "shape": list(depth.shape),
                "max_range_m": DEPTH_MAX_M,
                "hit_fraction": depth_hit_fraction,
                "cab_foreground_fraction": cab_foreground_fraction,
                "min_hit_m": float(depth[depth < 0.999].min() * DEPTH_MAX_M),
            },
            "lidar": {
                "shape": list(scan.shape),
                "rays": int(scan.size),
                "hit_fraction": lidar_hit_fraction,
                "min_hit_m": float(scan.min() * LIDAR_MAX_M),
            },
            "artifacts": {
                "rgb": rgb_path.name,
                "depth": depth_path.name,
                "lidar_range": lidar_path.name,
            },
        }
        write_json_atomic(output_dir / "validation_metrics.json", metrics)
        print(json.dumps(metrics, indent=2), flush=True)
        print(f"[sensor-validation] PASS: evidence written to {output_dir}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
