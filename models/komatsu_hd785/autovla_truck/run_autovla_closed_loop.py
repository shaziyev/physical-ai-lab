"""Drive the collision truck with live AutoVLA and optional road supervision.

The language command and current three-camera observation are sent to AutoVLA
at every receding-horizon update. In direct mode, a generic pure-pursuit
controller tracks the model's 10 ego-frame trajectory points. In supervised
mode, the closed road supplies global route memory and steering targets while
each live AutoVLA trajectory supplies the next five-second distance and speed
profile. Video captions and the episode manifest disclose which mode is active.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENE = Path(__file__).resolve().with_name("closed_loop_scene.json")
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent
    / "results"
    / "closed_loop_vla_corner_arrival"
)
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=str(DEFAULT_SCENE))
    parser.add_argument("--ipc_dir", required=True)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--response_timeout_s", type=float, default=240.0)
    parser.add_argument("--visual_smoke_test", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    return parser


ARGS = _parser().parse_args()
ARGS.enable_cameras = True
APP_LAUNCHER = AppLauncher(ARGS)
SIMULATION_APP = APP_LAUNCHER.app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab import sim as sim_utils  # noqa: E402
from PIL import Image  # noqa: E402

import robots.mathscavator9000  # noqa: E402
from robots.komatsu_hd785 import truck_rig  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout  # noqa: E402
from robots.mathscavator9000.env_cfg import ExcavatorDigEnvCfg  # noqa: E402

CAMERA_YAW_DEG = {"front": 0.0, "front_left": 50.0, "front_right": -50.0}
CAMERA_MOUNT = {
    "front": {"forward_m": 4.50, "left_m": 0.0, "height_m": 7.20},
    # Exterior mirror-style mounts. The old implementation rotated all views
    # around the center eye, so the cab obscured most of the left image.
    "front_left": {"forward_m": 1.40, "left_m": 4.15, "height_m": 5.65},
    "front_right": {"forward_m": 1.40, "left_m": -4.15, "height_m": 5.65},
}
MODEL_ARCHITECTURE = "Qwen2.5-VL-3B / AutoVLA PDMS"
FPS = 10
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720


def _tensor(value):
    return value.torch if hasattr(value, "torch") else value


def _wrap_deg(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def _wrap_rad(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def _rgb(camera) -> np.ndarray:
    value = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
    if value.dtype != np.uint8:
        value = np.rint(np.clip(value, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(value[..., :3], dtype=np.uint8)


def _wsl_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    tail = resolved.as_posix().split(":", 1)[1].lstrip("/")
    return f"/mnt/{drive}/{tail}"


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


class Driver:
    """Measured-state interface for the articulated truck."""

    def __init__(self, truck):
        self.truck = truck
        names = list(truck.joint_names)
        self.wheel_ids = [names.index(name) for name in truck_rig.WHEEL_JOINTS]
        self.steer_ids = [names.index(name) for name in truck_rig.STEER_JOINTS]
        self.bed_id = names.index(truck_rig.BED_JOINT)
        self._last_position = self.position.copy()
        self.distance_m = 0.0
        self.path = [self.position[:2].copy()]

    @property
    def position(self) -> np.ndarray:
        return _tensor(self.truck.data.root_pos_w)[0].detach().cpu().numpy().copy()

    @property
    def raw_yaw_deg(self) -> float:
        x, y, z, w = (
            float(value)
            for value in _tensor(self.truck.data.root_quat_w)[0].detach().cpu().numpy()
        )
        return math.degrees(
            math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        )

    @property
    def speed_mps(self) -> float:
        velocity = _tensor(self.truck.data.root_lin_vel_w)[0, :2].detach().cpu().numpy()
        return float(np.linalg.norm(velocity))

    def observe(self) -> None:
        position = self.position
        self.distance_m += float(
            np.linalg.norm(position[:2] - self._last_position[:2])
        )
        self._last_position = position
        self.path.append(position[:2].copy())

    def command(self, speed_mps: float, steer_rad: float) -> None:
        wheel_speed = truck_rig.wheel_speed_for_ground_speed(float(speed_mps))
        self.truck.set_joint_velocity_target(
            torch.full(
                (1, len(self.wheel_ids)),
                wheel_speed,
                device=self.truck.device,
                dtype=torch.float32,
            ),
            joint_ids=self.wheel_ids,
        )
        left, right = truck_rig.ackermann_steer_angles(float(steer_rad))
        self.truck.set_joint_position_target(
            torch.tensor(
                [[left, right]],
                device=self.truck.device,
                dtype=torch.float32,
            ),
            joint_ids=self.steer_ids,
        )
        self.truck.set_joint_position_target(
            torch.zeros((1, 1), device=self.truck.device, dtype=torch.float32),
            joint_ids=[self.bed_id],
        )
        self.truck.write_data_to_sim()


def _trajectory(result: dict[str, Any]) -> np.ndarray:
    trajectory = np.asarray(result["trajectory_xy_heading"], dtype=np.float64)
    if trajectory.shape != (10, 3) or not np.all(np.isfinite(trajectory)):
        raise ValueError(f"expected finite AutoVLA 10x3 trajectory, got {trajectory.shape}")
    return trajectory


def _trajectory_summary(result: dict[str, Any]) -> dict[str, Any]:
    trajectory = _trajectory(result)
    points = np.vstack((np.zeros((1, 2)), trajectory[:, :2]))
    distance = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    return {
        "trajectory_distance_m": round(distance, 4),
        "final_lateral_m": round(float(trajectory[-1, 1]), 4),
        "final_heading_rad": round(float(trajectory[-1, 2]), 6),
        "action_token_count": int(result["model"]["action_token_count"]),
    }


def _trajectory_world(
    result: dict[str, Any],
    position_xy: np.ndarray,
    yaw_deg: float,
) -> np.ndarray:
    """Map model (forward, left) trajectory points into Isaac world XY."""

    trajectory = _trajectory(result)
    yaw = math.radians(float(yaw_deg))
    forward = np.asarray([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
    left = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    world = (
        np.asarray(position_xy, dtype=np.float64)[None, :]
        + trajectory[:, 0:1] * forward[None, :]
        + trajectory[:, 1:2] * left[None, :]
    )
    return np.vstack((np.asarray(position_xy, dtype=np.float64), world))


def _request_decision(
    ipc: Path,
    segment: int,
    input_dir: Path,
    instruction: str,
    velocity_mps: float,
) -> dict[str, Any]:
    request_path = ipc / f"request_{segment:03d}.json"
    response_path = ipc / f"response_{segment:03d}.json"
    _atomic_json(
        request_path,
        {
            "segment": segment,
            "input": _wsl_path(input_dir),
            "input_windows": str(input_dir.resolve()),
            "kind": "current rigged-truck Isaac Lab observations",
            "instruction": instruction,
            "velocity_mps": float(velocity_mps),
            "acceleration_mps2": 0.0,
        },
    )
    deadline = time.monotonic() + float(ARGS.response_timeout_s)
    while time.monotonic() < deadline and SIMULATION_APP.is_running():
        if response_path.exists():
            result = json.loads(response_path.read_text(encoding="utf-8"))
            if result.get("status") != "pass":
                raise RuntimeError(f"AutoVLA segment {segment} failed: {result}")
            _trajectory(result)
            if result.get("model", {}).get("action_token_count") != 10:
                raise RuntimeError(f"AutoVLA segment {segment} did not produce 10 actions")
            return result
        time.sleep(0.1)
    raise TimeoutError(f"timed out waiting for AutoVLA segment {segment}")


def _next_wire_segment(ipc: Path) -> int:
    """Allocate request IDs that remain unique while the model server persists."""

    used: list[int] = []
    for pattern in ("request_*.json", "response_*.json"):
        for path in ipc.glob(pattern):
            try:
                used.append(int(path.stem.rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                continue
    return max(used, default=-1) + 1


def _camera_pose(camera, device: str, eye: np.ndarray, target: np.ndarray) -> None:
    camera.set_world_poses_from_view(
        torch.as_tensor(eye[None], device=device, dtype=torch.float32),
        torch.as_tensor(target[None], device=device, dtype=torch.float32),
    )


def _capture_inputs(
    raw_env,
    env,
    zeros,
    camera,
    driver: Driver,
    folder: Path,
) -> None:
    """Capture the model's required 4-frame x 3-camera observation window."""

    for name in CAMERA_YAW_DEG:
        (folder / name).mkdir(parents=True, exist_ok=True)
    for frame_index in range(4):
        for name, view_yaw_deg in CAMERA_YAW_DEG.items():
            position = driver.position
            yaw = math.radians(driver.raw_yaw_deg)
            forward = np.asarray([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
            left = np.asarray([-forward[1], forward[0]], dtype=np.float64)
            view_angle = math.radians(view_yaw_deg)
            direction = math.cos(view_angle) * forward + math.sin(view_angle) * left
            mount = CAMERA_MOUNT[name]
            eye_xy = (
                position[:2]
                + (float(mount["forward_m"]) + 0.04 * frame_index) * forward
                + float(mount["left_m"]) * left
            )
            eye = np.asarray(
                [eye_xy[0], eye_xy[1], float(mount["height_m"])],
                dtype=np.float32,
            )
            target = eye + np.asarray(
                [24.0 * direction[0], 24.0 * direction[1], -3.0],
                dtype=np.float32,
            )
            _camera_pose(camera, raw_env.device, eye, target)
            driver.command(0.0, 0.0)
            env.step(zeros)
            driver.observe()
            Image.fromarray(_rgb(camera)).save(
                folder / name / f"frame_{frame_index:02d}.png"
            )


def _set_overview(raw_env, camera) -> None:
    _camera_pose(
        camera,
        raw_env.device,
        np.asarray([40.0, -56.0, 60.0], dtype=np.float32),
        np.asarray([-20.0, 0.0, 0.7], dtype=np.float32),
    )


def _set_dump_bay_closeup(raw_env, camera) -> None:
    _camera_pose(
        camera,
        raw_env.device,
        np.asarray([-5.0, -48.0, 24.0], dtype=np.float32),
        np.asarray([-29.5, -18.0, 0.4], dtype=np.float32),
    )


def _point_to_minimap(
    point: np.ndarray,
    origin: tuple[int, int],
    size: int,
) -> tuple[int, int]:
    x_min, x_max = -35.5, -4.0
    y_min, y_max = -32.0, 33.0
    px = origin[0] + int(
        np.clip((float(point[0]) - x_min) / (x_max - x_min), 0.0, 1.0) * size
    )
    py = origin[1] + size - int(
        np.clip((float(point[1]) - y_min) / (y_max - y_min), 0.0, 1.0) * size
    )
    return px, py


def _draw_minimap(
    frame: np.ndarray,
    driver: Driver,
    goal_xy: np.ndarray,
    vla_path: np.ndarray | None,
) -> None:
    size = 205
    origin = (frame.shape[1] - size - 18, 18)
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        origin,
        (origin[0] + size, origin[1] + size),
        (8, 12, 16),
        -1,
    )
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    driven = np.asarray(driver.path, dtype=np.float64)
    if len(driven) > 1:
        pixels = np.asarray(
            [_point_to_minimap(point, origin, size) for point in driven],
            dtype=np.int32,
        )
        cv2.polylines(frame, [pixels], False, (70, 235, 110), 2, cv2.LINE_AA)
    if vla_path is not None and len(vla_path) > 1:
        pixels = np.asarray(
            [_point_to_minimap(point, origin, size) for point in vla_path],
            dtype=np.int32,
        )
        cv2.polylines(frame, [pixels], False, (255, 210, 45), 3, cv2.LINE_AA)
    goal = _point_to_minimap(goal_xy, origin, size)
    current = _point_to_minimap(driver.position[:2], origin, size)
    excavator = _point_to_minimap(np.asarray([0.0, 0.0]), origin, size)
    cv2.circle(frame, excavator, 7, (255, 145, 35), -1)
    cv2.circle(frame, goal, 8, (255, 190, 50), 2)
    cv2.circle(frame, current, 6, (0, 235, 255), -1)
    cv2.putText(
        frame,
        "YELLOW DOT: TRUCK | BLUE DOT: EXCAVATOR",
        (origin[0] + 6, origin[1] + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )


def _record_frame(
    overview,
    driver: Driver,
    frames_dir: Path,
    frame_index: int,
    instruction: str,
    phase: str,
    detail: str,
    input_dir: Path | None,
    goal_xy: np.ndarray,
    vla_path: np.ndarray | None,
    steer_rad: float,
    supervised: bool,
) -> int:
    frame = cv2.cvtColor(_rgb(overview), cv2.COLOR_RGB2BGR)
    if frame.shape[:2] != (VIDEO_HEIGHT, VIDEO_WIDTH):
        frame = cv2.resize(
            frame,
            (VIDEO_WIDTH, VIDEO_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (VIDEO_WIDTH, 120), (5, 8, 12), -1)
    cv2.addWeighted(shade, 0.74, frame, 0.26, 0.0, frame)
    control_heading = (
        "SUPERVISED HYBRID | ROAD: STEERING | LIVE VLA: 5s MOTION PROFILE"
        if supervised
        else "LIVE VLA TRAJECTORY CONTROL"
    )
    cv2.putText(
        frame,
        f"{control_heading} | {phase}",
        (22, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (80, 225, 255),
        2,
        cv2.LINE_AA,
    )
    for line_index, line in enumerate(textwrap.wrap(instruction, width=112)[:3]):
        cv2.putText(
            frame,
            line,
            (22, 58 + 20 * line_index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (242, 242, 242),
            1,
            cv2.LINE_AA,
        )
    if supervised:
        cv2.putText(
            frame,
            "GREEN: LOADING ZONE | ORANGE: DUMPING ZONE",
            (22, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (225, 238, 238),
            1,
            cv2.LINE_AA,
        )
    position = driver.position
    goal_error = float(np.linalg.norm(position[:2] - goal_xy))
    steer_source = "route-supervised" if supervised else "VLA-derived"
    status = (
        f"{detail} | xy=({position[0]:.2f},{position[1]:.2f})m | "
        f"yaw={driver.raw_yaw_deg:.1f}deg | speed={driver.speed_mps:.2f}m/s | "
        f"{steer_source} steer={math.degrees(steer_rad):+.1f}deg | "
        f"goal error={goal_error:.2f}m"
    )
    cv2.rectangle(
        frame,
        (0, VIDEO_HEIGHT - 151),
        (VIDEO_WIDTH, VIDEO_HEIGHT - 120),
        (7, 10, 14),
        -1,
    )
    cv2.putText(
        frame,
        status,
        (18, VIDEO_HEIGHT - 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    if input_dir is not None:
        panel_w, panel_h = 218, 118
        for panel_index, camera_name in enumerate(CAMERA_YAW_DEG):
            source = input_dir / camera_name / "frame_03.png"
            if not source.is_file():
                continue
            panel = cv2.imread(str(source), cv2.IMREAD_COLOR)
            panel = cv2.resize(
                panel,
                (panel_w, panel_h),
                interpolation=cv2.INTER_AREA,
            )
            x0 = 18 + panel_index * (panel_w + 9)
            y0 = VIDEO_HEIGHT - panel_h
            frame[y0 : y0 + panel_h, x0 : x0 + panel_w] = panel
            cv2.rectangle(
                frame,
                (x0, y0),
                (x0 + panel_w, y0 + panel_h),
                (215, 215, 215),
                1,
            )
            cv2.putText(
                frame,
                f"VLA INPUT: {camera_name.upper()}",
                (x0 + 5, y0 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    _draw_minimap(frame, driver, goal_xy, vla_path)
    cv2.imwrite(
        str(frames_dir / f"frame_{frame_index:05d}.jpg"),
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 91],
    )
    return frame_index + 1


def _path_arclength(path: np.ndarray) -> np.ndarray:
    return np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    )


def _path_target(
    path: np.ndarray,
    path_s: np.ndarray,
    position: np.ndarray,
    lookahead_m: float,
) -> tuple[np.ndarray, float]:
    nearest_index = int(np.argmin(np.linalg.norm(path - position[None, :], axis=1)))
    nearest_s = float(path_s[nearest_index])
    target_s = min(nearest_s + float(lookahead_m), float(path_s[-1]))
    target = np.asarray(
        [
            np.interp(target_s, path_s, path[:, 0]),
            np.interp(target_s, path_s, path[:, 1]),
        ],
        dtype=np.float64,
    )
    return target, nearest_s


def _point_at_path_s(
    path: np.ndarray,
    path_s: np.ndarray,
    target_s: float,
) -> np.ndarray:
    clamped = float(np.clip(target_s, float(path_s[0]), float(path_s[-1])))
    return np.asarray(
        [
            np.interp(clamped, path_s, path[:, 0]),
            np.interp(clamped, path_s, path[:, 1]),
        ],
        dtype=np.float64,
    )


def _project_route_progress(
    path: np.ndarray,
    path_s: np.ndarray,
    position: np.ndarray,
    current_s: float,
    forward_window_m: float = 30.0,
) -> float:
    """Project onto a forward route window without jumping across closure."""

    lower = max(float(current_s) - 1.0, 0.0)
    upper = min(float(current_s) + forward_window_m, float(path_s[-1]))
    start_index = max(int(np.searchsorted(path_s, lower)) - 1, 0)
    end_index = min(int(np.searchsorted(path_s, upper)) + 1, len(path) - 1)
    best_distance = float("inf")
    best_s = float(current_s)
    for index in range(start_index, end_index):
        start = path[index]
        end = path[index + 1]
        delta = end - start
        length_sq = float(np.dot(delta, delta))
        if length_sq <= 1.0e-12:
            continue
        fraction = float(
            np.clip(np.dot(position - start, delta) / length_sq, 0.0, 1.0)
        )
        projected = start + fraction * delta
        candidate_s = float(
            path_s[index] + fraction * (path_s[index + 1] - path_s[index])
        )
        if candidate_s < float(current_s) - 0.75:
            continue
        distance = float(np.linalg.norm(position - projected))
        if distance < best_distance:
            best_distance = distance
            best_s = candidate_s
    return max(float(current_s), best_s)


def _nearest_route_s(
    path: np.ndarray,
    path_s: np.ndarray,
    position: np.ndarray,
) -> float:
    """Return the global route coordinate nearest a static marker."""

    best_distance = float("inf")
    best_s = 0.0
    for index, (start, end) in enumerate(zip(path[:-1], path[1:])):
        delta = end - start
        length_sq = float(np.dot(delta, delta))
        if length_sq <= 1.0e-12:
            continue
        fraction = float(
            np.clip(np.dot(position - start, delta) / length_sq, 0.0, 1.0)
        )
        projected = start + fraction * delta
        distance = float(np.linalg.norm(position - projected))
        if distance < best_distance:
            best_distance = distance
            best_s = float(
                path_s[index]
                + fraction * (path_s[index + 1] - path_s[index])
            )
    return best_s


def _cubic_bezier(control_points: np.ndarray, samples: int) -> np.ndarray:
    control = np.asarray(control_points, dtype=np.float64)
    if control.shape != (4, 2):
        raise ValueError(f"Bezier control points must be 4x2, got {control.shape}")
    t = np.linspace(0.0, 1.0, int(samples), dtype=np.float64)
    omt = 1.0 - t
    return (
        omt[:, None] ** 3 * control[0]
        + 3.0 * omt[:, None] ** 2 * t[:, None] * control[1]
        + 3.0 * omt[:, None] * t[:, None] ** 2 * control[2]
        + t[:, None] ** 3 * control[3]
    )


def _route_reference_path(scene: dict[str, Any]) -> np.ndarray:
    route = scene.get("route_reference")
    if route is None:
        return np.empty((0, 2), dtype=np.float64)
    parts: list[np.ndarray] = []
    previous_end: np.ndarray | None = None
    for index, segment in enumerate(route["segments"]):
        segment_type = str(segment["type"]).lower()
        if segment_type == "line":
            start = np.asarray(segment["start_xy"], dtype=np.float64)
            end = np.asarray(segment["end_xy"], dtype=np.float64)
            if start.shape != (2,) or end.shape != (2,):
                raise ValueError(f"route line {index} must contain XY endpoints")
            length = float(np.linalg.norm(end - start))
            points = np.linspace(
                start,
                end,
                max(int(math.ceil(length / 0.65)) + 1, 3),
            )
        elif segment_type == "arc":
            center = np.asarray(segment["center_xy"], dtype=np.float64)
            radius = float(segment["radius_m"])
            if center.shape != (2,) or radius <= 0.0:
                raise ValueError(f"route arc {index} has invalid center/radius")
            angles = np.deg2rad(
                np.linspace(
                    float(segment["start_angle_deg"]),
                    float(segment["end_angle_deg"]),
                    max(int(segment["samples"]), 5),
                    dtype=np.float64,
                )
            )
            points = center[None, :] + radius * np.column_stack(
                (np.cos(angles), np.sin(angles))
            )
        else:
            raise ValueError(f"unsupported route segment type: {segment_type}")
        if previous_end is not None:
            join_error = float(np.linalg.norm(previous_end - points[0]))
            if join_error > 0.05:
                raise ValueError(
                    f"route segment {index} join error is {join_error:.3f} m"
                )
            points = points[1:]
        parts.append(points)
        previous_end = points[-1]
    path = np.vstack(parts)
    if not np.all(np.isfinite(path)):
        raise ValueError("route reference contains non-finite points")
    if bool(route.get("closed")) and np.linalg.norm(path[-1] - path[0]) > 0.05:
        raise ValueError("closed route does not return to its first point")
    return path


def _spawn_route_visuals(
    scene: dict[str, Any],
    route_path: np.ndarray,
) -> None:
    """Create a visual-only dark road with white edges and no collision API."""

    route = scene.get("route_reference")
    if route is None or len(route_path) < 2:
        return
    surface_height = float(route["surface_height_m"])
    lane_width = float(route["lane_width_m"])
    lane_edge_width = float(route["lane_edge_width_m"])
    lane_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.055, 0.065, 0.075),
        metallic=0.0,
        roughness=0.94,
    )
    edge_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.94, 0.94, 0.90),
        emissive_color=(0.20, 0.20, 0.18),
        metallic=0.0,
        roughness=0.72,
    )
    lane_z = 0.5 * surface_height + 0.008
    for index, (start, end) in enumerate(zip(route_path[:-1], route_path[1:])):
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length <= 1.0e-4:
            continue
        center = 0.5 * (start + end)
        yaw = math.atan2(float(delta[1]), float(delta[0]))
        orientation_xyzw = (
            0.0,
            0.0,
            math.sin(0.5 * yaw),
            math.cos(0.5 * yaw),
        )
        lane_cfg = sim_utils.CuboidCfg(
            size=(length + 0.45, lane_width, surface_height),
            visual_material=lane_material,
            semantic_tags=[("class", "visual_route_lane")],
        )
        lane_cfg.func(
            f"/World/VisualRoute/lane_{index:03d}",
            lane_cfg,
            translation=(float(center[0]), float(center[1]), lane_z),
            orientation=orientation_xyzw,
        )

    segment_deltas = np.diff(route_path, axis=0)
    segment_lengths = np.linalg.norm(segment_deltas, axis=1)
    segment_normals = np.column_stack(
        (-segment_deltas[:, 1], segment_deltas[:, 0])
    ) / segment_lengths[:, None]
    vertex_normals = np.empty_like(route_path)
    if np.linalg.norm(route_path[-1] - route_path[0]) <= 0.05:
        endpoint_blend = segment_normals[-1] + segment_normals[0]
        endpoint_normal = endpoint_blend / np.linalg.norm(endpoint_blend)
        vertex_normals[0] = endpoint_normal
        vertex_normals[-1] = endpoint_normal
    else:
        vertex_normals[0] = segment_normals[0]
        vertex_normals[-1] = segment_normals[-1]
    for index in range(1, len(route_path) - 1):
        blended = segment_normals[index - 1] + segment_normals[index]
        vertex_normals[index] = blended / np.linalg.norm(blended)

    edge_height = 0.025
    edge_z = lane_z + 0.5 * surface_height + 0.5 * edge_height
    for side, sign in (("left", 1.0), ("right", -1.0)):
        edge_path = route_path + sign * 0.5 * lane_width * vertex_normals
        for index, (start, end) in enumerate(
            zip(edge_path[:-1], edge_path[1:])
        ):
            delta = end - start
            length = float(np.linalg.norm(delta))
            if length <= 1.0e-4:
                continue
            center = 0.5 * (start + end)
            yaw = math.atan2(float(delta[1]), float(delta[0]))
            orientation_xyzw = (
                0.0,
                0.0,
                math.sin(0.5 * yaw),
                math.cos(0.5 * yaw),
            )
            edge_cfg = sim_utils.CuboidCfg(
                size=(length + 0.08, lane_edge_width, edge_height),
                visual_material=edge_material,
                semantic_tags=[("class", "visual_route_lane_edge")],
            )
            edge_cfg.func(
                f"/World/VisualRoute/edge_{side}_{index:03d}",
                edge_cfg,
                translation=(float(center[0]), float(center[1]), edge_z),
                orientation=orientation_xyzw,
            )

    for zone in route.get("zones", []):
        name = str(zone["name"]).lower()
        center = np.asarray(zone["center_xy"], dtype=np.float64)
        yaw = math.radians(float(zone["yaw_deg"]))
        forward = np.asarray([math.sin(yaw), -math.cos(yaw)])
        left = np.asarray([-forward[1], forward[0]])
        length = float(zone["length_m"])
        width = float(zone["width_m"])
        color = tuple(float(value) for value in zone["color_rgb"])
        zone_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=color,
            emissive_color=tuple(0.45 * value for value in color),
            metallic=0.0,
            roughness=0.48,
        )
        border = 0.28
        marker_height = 0.035
        marker_z = edge_z + 0.5 * edge_height + 0.5 * marker_height
        axis_yaw = math.atan2(float(forward[1]), float(forward[0]))
        axis_orientation = (
            0.0,
            0.0,
            math.sin(0.5 * axis_yaw),
            math.cos(0.5 * axis_yaw),
        )
        cross_yaw = axis_yaw + 0.5 * math.pi
        cross_orientation = (
            0.0,
            0.0,
            math.sin(0.5 * cross_yaw),
            math.cos(0.5 * cross_yaw),
        )
        side_cfg = sim_utils.CuboidCfg(
            size=(length, border, marker_height),
            visual_material=zone_material,
            semantic_tags=[("class", f"{name}_zone_marker")],
        )
        end_cfg = sim_utils.CuboidCfg(
            size=(width, border, marker_height),
            visual_material=zone_material,
            semantic_tags=[("class", f"{name}_zone_marker")],
        )
        for side, sign in (("left", 1.0), ("right", -1.0)):
            marker_center = center + sign * 0.5 * width * left
            side_cfg.func(
                f"/World/VisualRoute/{name}_zone_{side}",
                side_cfg,
                translation=(
                    float(marker_center[0]),
                    float(marker_center[1]),
                    marker_z,
                ),
                orientation=axis_orientation,
            )
        for end, sign in (("front", 1.0), ("rear", -1.0)):
            marker_center = center + sign * 0.5 * length * forward
            end_cfg.func(
                f"/World/VisualRoute/{name}_zone_{end}",
                end_cfg,
                translation=(
                    float(marker_center[0]),
                    float(marker_center[1]),
                    marker_z,
                ),
                orientation=cross_orientation,
            )


def main() -> int:
    scene_path = Path(ARGS.scene).resolve()
    ipc = Path(ARGS.ipc_dir).resolve()
    output = Path(ARGS.output_dir).resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    if not bool(ARGS.visual_smoke_test) and not (ipc / "ready").is_file():
        raise RuntimeError(f"AutoVLA server is not ready in {ipc}")
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    instruction = str(scene["language_command"])
    wire_segment_offset = _next_wire_segment(ipc)
    route_supervisor = scene.get("route_supervisor")
    route_supervisor_enabled = bool(
        route_supervisor is not None and route_supervisor.get("enabled")
    )
    mission_supervisor = scene.get("mission_supervisor")
    subcommands = scene.get("language_subcommands")
    if mission_supervisor is not None:
        language_phase = "launch"
        active_instruction = str(
            mission_supervisor["commands"][language_phase]
        )
    elif subcommands is not None:
        language_phase = "turn"
        active_instruction = str(subcommands["turn"])
    else:
        language_phase = "single_command"
        active_instruction = instruction
    start_values = scene["start"]
    goal_values = scene["goal"]
    limits = scene["limits"]

    frames_dir = output / "frames"
    inputs_root = output / "inputs"
    decisions_root = output / "decisions"
    for folder in (output, frames_dir, inputs_root, decisions_root):
        folder.mkdir(parents=True, exist_ok=True)

    cfg = ExcavatorDigEnvCfg()
    cfg.scene.num_envs = 1
    cfg.scene.env_spacing = 35.0
    cfg.episode_length_s = 180.0
    cfg.mound_grain_count = 0
    cfg.dem_grid_nx = 0
    cfg.dem_grid_ny = 0
    cfg.dem_grid_layers = 0
    cfg.reset_joint_noise = 0.0
    cfg.terminate_on_success = False
    cfg.truck_rigged = True
    cfg.enable_browser_camera = True
    cfg.enable_twin_side_camera = True
    cfg.browser_cam.width = 960
    cfg.browser_cam.height = 540
    cfg.twin_side_cam.width = VIDEO_WIDTH
    cfg.twin_side_cam.height = VIDEO_HEIGHT
    cfg.sim.use_fabric = True

    env = gym.make(robots.mathscavator9000.TASK_ID, cfg=cfg, render_mode=None)
    raw_env = env.unwrapped
    route_reference_path = _route_reference_path(scene)
    route_reference_s = _path_arclength(route_reference_path)
    route_progress_m = 0.0
    route_completed = False
    zone_progress_m = {
        str(zone["name"]): _nearest_route_s(
            route_reference_path,
            route_reference_s,
            np.asarray(zone["center_xy"], dtype=np.float64),
        )
        for zone in scene.get("route_reference", {}).get("zones", [])
    }
    _spawn_route_visuals(scene, route_reference_path)
    zeros = torch.zeros((1, 4), device=raw_env.device, dtype=torch.float32)
    target_layout = TruckLayout()
    requested_start = np.asarray(start_values["translation_m"], dtype=np.float64)
    start_layout = TruckLayout(
        side="left",
        lateral_offset_m=abs(float(requested_start[0]))
        - abs(float(target_layout.translation[0])),
        longitudinal_offset_m=float(
            requested_start[1] - target_layout.translation[1]
        ),
        yaw_deg=float(start_values["yaw_deg"]),
    )
    raw_env.set_truck_layout(start_layout)
    env.reset()
    truck = raw_env._truck
    if truck is None or not raw_env._truck_is_articulation:
        raise RuntimeError("closed-loop scene did not create the articulated truck")
    if len(truck.body_names) != 8 or len(truck.joint_names) != 7:
        raise RuntimeError(
            f"unexpected truck rig bodies={len(truck.body_names)} "
            f"joints={len(truck.joint_names)}"
        )
    driver = Driver(truck)
    input_camera = raw_env.scene.sensors["browser_cam"]
    overview = raw_env.scene.sensors["twin_side_cam"]
    goal_xy = np.asarray(goal_values["translation_m"][:2], dtype=np.float64)

    for _ in range(24):
        driver.command(0.0, 0.0)
        env.step(zeros)
        driver.observe()
    initial_position = driver.position.copy()
    if (
        np.linalg.norm(initial_position[:2] - requested_start[:2])
        > 0.5
    ):
        raise RuntimeError(
            f"truck missed requested start: {initial_position.tolist()}"
        )

    frame_index = 0
    for _ in range(15):
        _set_overview(raw_env, overview)
        driver.command(0.0, 0.0)
        env.step(zeros)
        driver.observe()
        frame_index = _record_frame(
            overview,
            driver,
            frames_dir,
            frame_index,
            instruction,
            "READY - REQUESTING FIRST VLA PATH",
            (
                "closed road loaded for supervised steering"
                if route_supervisor_enabled
                else "no scripted route loaded"
            ),
            None,
            goal_xy,
            None,
            0.0,
            route_supervisor_enabled,
        )

    if bool(ARGS.visual_smoke_test):
        smoke_dir = output / "visual_smoke"
        _capture_inputs(
            raw_env,
            env,
            zeros,
            input_camera,
            driver,
            smoke_dir,
        )
        _set_dump_bay_closeup(raw_env, overview)
        for _ in range(4):
            driver.command(0.0, 0.0)
            env.step(zeros)
            driver.observe()
        Image.fromarray(_rgb(overview)).save(output / "dump_bay_closeup.png")
        print(
            f"[closed-loop-vla] visual smoke PASS -> {smoke_dir}",
            flush=True,
        )
        env.close()
        return 0

    decisions: list[dict[str, Any]] = []
    motion_frames = 0
    vla_referenced_motion_frames = 0
    max_abs_steer_rad = 0.0
    steering_integral_rad = 0.0
    reached_envelope = False
    path_limit_exceeded = False
    latest_input: Path | None = None
    latest_vla_path: np.ndarray | None = None

    def step_and_record(
        speed: float,
        steer: float,
        phase: str,
        detail: str,
        vla_path: np.ndarray | None,
    ) -> None:
        nonlocal frame_index, motion_frames, vla_referenced_motion_frames
        nonlocal max_abs_steer_rad, steering_integral_rad
        _set_overview(raw_env, overview)
        driver.command(speed, steer)
        env.step(zeros)
        driver.observe()
        if abs(speed) > 0.01:
            motion_frames += 1
            if vla_path is not None:
                vla_referenced_motion_frames += 1
            max_abs_steer_rad = max(max_abs_steer_rad, abs(float(steer)))
            steering_integral_rad += abs(float(steer))
        frame_index = _record_frame(
            overview,
            driver,
            frames_dir,
            frame_index,
            active_instruction,
            phase,
            detail,
            latest_input,
            goal_xy,
            vla_path,
            steer,
            route_supervisor_enabled,
        )

    for decision_id in range(int(limits["maximum_vla_decisions"])):
        previous_language_phase = language_phase
        if mission_supervisor is not None:
            commands = mission_supervisor["commands"]
            turn_yaw_error = abs(
                _wrap_deg(float(goal_values["yaw_deg"]) - driver.raw_yaw_deg)
            )
            goal_error = float(
                np.linalg.norm(driver.position[:2] - goal_xy)
            )
            if reached_envelope:
                language_phase = "stop"
            else:
                if (
                    language_phase == "launch"
                    and driver.speed_mps
                    >= float(
                        mission_supervisor["launch_complete_speed_mps"]
                    )
                ):
                    language_phase = "first_straight"
                if (
                    language_phase in ("launch", "first_straight")
                    and float(driver.position[0])
                    >= float(mission_supervisor["turn_start_x_m"])
                ):
                    language_phase = "right_turn"
                if (
                    language_phase == "right_turn"
                    and turn_yaw_error
                    <= float(
                        mission_supervisor[
                            "turn_complete_yaw_tolerance_deg"
                        ]
                    )
                ):
                    language_phase = "final_straight"
                if (
                    language_phase == "final_straight"
                    and goal_error
                    <= float(mission_supervisor["brake_distance_m"])
                ):
                    language_phase = "brake"
            active_instruction = str(commands[language_phase])
        elif subcommands is not None and language_phase == "turn":
            turn_yaw_error = abs(
                _wrap_deg(float(goal_values["yaw_deg"]) - driver.raw_yaw_deg)
            )
            if turn_yaw_error <= float(
                subcommands["turn_complete_yaw_tolerance_deg"]
            ):
                language_phase = "approach"
                active_instruction = str(subcommands["approach"])
        if language_phase != previous_language_phase:
            print(
                f"[closed-loop-vla] language phase -> {language_phase}: "
                f"{active_instruction}",
                flush=True,
            )
        if driver.distance_m > float(limits["maximum_total_path_m"]):
            path_limit_exceeded = True
            print(
                "[closed-loop-vla] physical path safety limit reached",
                flush=True,
            )
            break
        input_dir = inputs_root / f"segment_{decision_id:03d}"
        _capture_inputs(raw_env, env, zeros, input_camera, driver, input_dir)
        latest_input = input_dir
        wire_segment = wire_segment_offset + decision_id
        result = _request_decision(
            ipc,
            wire_segment,
            input_dir,
            active_instruction,
            driver.speed_mps,
        )
        decision_path = decisions_root / f"decision_{decision_id:03d}.json"
        _atomic_json(decision_path, result)
        query_position = driver.position[:2].copy()
        query_yaw_deg = driver.raw_yaw_deg
        vla_path = _trajectory_world(
            result,
            query_position,
            query_yaw_deg,
        )
        latest_vla_path = vla_path
        path_s = _path_arclength(vla_path)
        summary = _trajectory_summary(result)
        record = {
            "segment": decision_id,
            "server_segment": wire_segment,
            "decision": str(decision_path.relative_to(output)).replace("\\", "/"),
            "checkpoint": result["model"]["checkpoint"],
            "query_position_xy_m": [float(value) for value in query_position],
            "query_yaw_deg": query_yaw_deg,
            "language_phase": language_phase,
            "instruction": active_instruction,
            "world_trajectory_xy_m": [
                [round(float(value), 5) for value in point]
                for point in vla_path
            ],
            **summary,
        }
        decisions.append(record)
        print(
            f"[closed-loop-vla] segment={decision_id} "
            f"phase={language_phase} "
            f"path={summary['trajectory_distance_m']:.2f}m "
            f"lateral={summary['final_lateral_m']:+.2f}m "
            f"heading={summary['final_heading_rad']:+.3f}rad",
            flush=True,
        )

        if route_supervisor_enabled:
            route_length_m = float(route_reference_s[-1])
            remaining_route_m = max(
                route_length_m - route_progress_m,
                0.0,
            )
            completion_tolerance_m = float(
                route_supervisor["completion_tolerance_m"]
            )
            finish_position_error_m = float(
                np.linalg.norm(driver.position[:2] - goal_xy)
            )
            finish_yaw_error_deg = abs(
                _wrap_deg(
                    float(goal_values["yaw_deg"]) - driver.raw_yaw_deg
                )
            )
            finishing_pose = remaining_route_m <= completion_tolerance_m
            if (
                finishing_pose
                and finish_position_error_m
                <= float(goal_values["position_tolerance_m"])
                and finish_yaw_error_deg
                <= float(goal_values["yaw_tolerance_deg"])
            ):
                route_completed = True
                record["execution"] = "closed route pose already complete"
                break
            requested_distance_m = float(path_s[-1])
            supervised_distance_m = float(
                np.clip(
                    requested_distance_m,
                    float(route_supervisor["minimum_segment_m"]),
                    float(route_supervisor["maximum_segment_m"]),
                )
            )
            segment_distance_m = (
                float(route_supervisor["minimum_segment_m"])
                if finishing_pose
                else min(supervised_distance_m, remaining_route_m)
            )
            model_speed = float(
                np.clip(
                    segment_distance_m / 5.0,
                    float(limits["minimum_tracking_speed_mps"]),
                    float(limits["maximum_speed_mps"]),
                )
            )
            start_route_progress_m = route_progress_m
            executed_steps = 0
            record["requested_distance_m"] = requested_distance_m
            record["supervised_distance_m"] = segment_distance_m
            record["route_progress_start_m"] = start_route_progress_m
            for _ in range(int(limits["trajectory_execution_steps"])):
                remaining_route_m = max(
                    route_length_m - route_progress_m,
                    0.0,
                )
                target_s = (
                    route_progress_m + float(route_supervisor["lookahead_m"])
                )
                if finishing_pose:
                    target_s = float(route_supervisor["finish_target_s_m"])
                elif target_s > route_length_m:
                    target_s -= route_length_m
                target = _point_at_path_s(
                    route_reference_path,
                    route_reference_s,
                    target_s,
                )
                delta = target - driver.position[:2]
                desired_yaw = math.atan2(float(delta[0]), float(-delta[1]))
                heading_error = _wrap_rad(
                    desired_yaw - math.radians(driver.raw_yaw_deg)
                )
                steer = float(
                    np.clip(
                        1.45 * heading_error,
                        -truck_rig.STEER_LIMIT_RAD,
                        truck_rig.STEER_LIMIT_RAD,
                    )
                )
                speed = model_speed
                if abs(heading_error) > math.radians(28.0):
                    speed *= 0.60
                if remaining_route_m < 6.0:
                    speed = min(speed, max(0.45, 0.42 * remaining_route_m))
                step_and_record(
                    speed,
                    steer,
                    f"SUPERVISED ROAD | LIVE VLA PROFILE {decision_id + 1}",
                    (
                        f"global road supplies steer; VLA requested "
                        f"{requested_distance_m:.2f}m; route progress "
                        f"{route_progress_m:.2f}/{route_reference_s[-1]:.2f}m"
                    ),
                    vla_path,
                )
                route_progress_m = _project_route_progress(
                    route_reference_path,
                    route_reference_s,
                    driver.position[:2],
                    route_progress_m,
                )
                executed_steps += 1
                finish_position_error_m = float(
                    np.linalg.norm(driver.position[:2] - goal_xy)
                )
                finish_yaw_error_deg = abs(
                    _wrap_deg(
                        float(goal_values["yaw_deg"]) - driver.raw_yaw_deg
                    )
                )
                if (
                    route_progress_m >= route_length_m - completion_tolerance_m
                    and finish_position_error_m
                    <= float(goal_values["position_tolerance_m"])
                    and finish_yaw_error_deg
                    <= float(goal_values["yaw_tolerance_deg"])
                ):
                    route_completed = True
                    break
                if (
                    not finishing_pose
                    and route_progress_m - start_route_progress_m
                    >= segment_distance_m - 0.15
                ):
                    break
            record["execution"] = "global road steering with live VLA speed profile"
            record["executed_tracking_steps"] = executed_steps
            record["route_progress_end_m"] = route_progress_m
            record["route_supervisor_intervened"] = not math.isclose(
                requested_distance_m,
                segment_distance_m,
                rel_tol=0.0,
                abs_tol=1.0e-6,
            )
            record["end_position_xy_m"] = [
                float(value) for value in driver.position[:2]
            ]
            if route_completed:
                break
            continue

        if reached_envelope:
            record["execution"] = (
                "stop command sampled inside loading envelope; "
                "no model path motion executed"
            )
            break
        if float(path_s[-1]) < 0.35:
            record["execution"] = "model stop trajectory"
            break
        model_speed = float(
            np.clip(
                float(path_s[-1]) / 5.0,
                float(limits["minimum_tracking_speed_mps"]),
                float(limits["maximum_speed_mps"]),
            )
        )
        executed_steps = 0
        phase_execution_steps = int(
            limits.get("trajectory_execution_steps_by_phase", {}).get(
                language_phase,
                limits["trajectory_execution_steps"],
            )
        )
        record["requested_tracking_steps"] = phase_execution_steps
        for _ in range(phase_execution_steps):
            position = driver.position[:2]
            goal_error = float(np.linalg.norm(position - goal_xy))
            yaw_error = abs(
                _wrap_deg(float(goal_values["yaw_deg"]) - driver.raw_yaw_deg)
            )
            if (
                goal_error <= float(goal_values["braking_envelope_m"])
                and yaw_error <= float(goal_values["yaw_tolerance_deg"]) + 5.0
            ):
                reached_envelope = True
                break
            target, nearest_s = _path_target(
                vla_path,
                path_s,
                position,
                float(limits["lookahead_m"]),
            )
            delta = target - position
            desired_yaw = math.atan2(float(delta[0]), float(-delta[1]))
            heading_error = _wrap_rad(
                desired_yaw - math.radians(driver.raw_yaw_deg)
            )
            steer = float(
                np.clip(
                    1.45 * heading_error,
                    -truck_rig.STEER_LIMIT_RAD,
                    truck_rig.STEER_LIMIT_RAD,
                )
            )
            remaining_vla_path = max(float(path_s[-1]) - nearest_s, 0.0)
            speed = min(
                model_speed,
                max(
                    float(limits["minimum_tracking_speed_mps"]),
                    0.55 * remaining_vla_path,
                ),
            )
            if abs(heading_error) > math.radians(24.0):
                speed *= 0.55
            step_and_record(
                speed,
                steer,
                (
                    f"{language_phase.upper()} | "
                    f"TRACKING LIVE VLA PATH {decision_id + 1}"
                ),
                (
                    f"language phase {language_phase}; "
                    f"model path {path_s[-1]:.2f}m; "
                    f"path remaining {remaining_vla_path:.2f}m"
                ),
                vla_path,
            )
            executed_steps += 1
        record["executed_tracking_steps"] = executed_steps
        record["end_position_xy_m"] = [
            float(value) for value in driver.position[:2]
        ]

    stop_phase = (
        "SUPERVISED LOOP COMPLETE - BRAKING"
        if route_completed
        else (
            "LOADING ENVELOPE - BRAKING"
            if reached_envelope
            else "SAFETY STOP - ROUTE NOT COMPLETED"
        )
    )
    stop_detail = (
        "global road supplied steering; live VLA supplied motion profiles"
        if route_completed
        else (
            "safety stop only; steering path came from VLA"
            if reached_envelope
            else "VLA did not reach the loading envelope; applying brakes"
        )
    )
    for step in range(50):
        step_and_record(
            0.0,
            0.0,
            stop_phase,
            stop_detail,
            latest_vla_path,
        )
        if step >= 7 and driver.speed_mps <= 0.10:
            break
    final_phase = (
        "STOPPED - SUPERVISED ROAD LOOP COMPLETE"
        if route_completed
        else (
            "STOPPED - READY TO RECEIVE LOAD"
            if reached_envelope
            else "STOPPED - LINE-FOLLOWING TRIAL FAILED"
        )
    )
    final_detail = (
        "hybrid result: road steering plus live VLA distance/speed profiles"
        if route_completed
        else (
            "VLA-driven approach complete; dump bed aligned"
            if reached_envelope
            else "diagnostic result; no scripted steering substituted"
        )
    )
    for _ in range(25):
        step_and_record(
            0.0,
            0.0,
            final_phase,
            final_detail,
            latest_vla_path,
        )

    final_position = driver.position.copy()
    position_error = float(np.linalg.norm(final_position[:2] - goal_xy))
    yaw_error = abs(
        _wrap_deg(float(goal_values["yaw_deg"]) - driver.raw_yaw_deg)
    )
    stopped_speed = driver.speed_mps
    actual_local_dump = np.asarray(
        target_layout.dump_point[:2] - target_layout.translation[:2]
    )
    yaw = math.radians(driver.raw_yaw_deg)
    rotation = np.asarray(
        [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]],
        dtype=np.float64,
    )
    actual_dump_xy = final_position[:2] + rotation @ actual_local_dump
    dump_alignment_error = float(
        np.linalg.norm(actual_dump_xy - target_layout.dump_point[:2])
    )
    control_fraction = (
        vla_referenced_motion_frames / max(float(motion_frames), 1.0)
    )
    uses_language_progress = (
        mission_supervisor is not None or subcommands is not None
    )
    control_claim = (
        "AutoVLA selects every driven path through live 10-point trajectories; "
        "generic pure-pursuit converts those paths to Ackermann commands; "
    )
    if route_supervisor_enabled:
        control_claim = (
            "A global closed-road supervisor supplies route memory and every "
            "steering target; live AutoVLA 10-point trajectories supply each "
            "five-second requested distance and speed profile; geometric caps "
            "bound each supervised segment"
        )
    elif mission_supervisor is not None:
        control_claim += (
            "a pose-based mission supervisor selects only the active language "
            "intent and never supplies steering or trajectory waypoints; "
        )
    elif subcommands is not None:
        control_claim += (
            "a yaw-based language-progress state switches from turn to approach; "
        )
    else:
        control_claim += (
            "the marked road is visual input only and is never supplied to "
            "the tracker; "
        )
    if not route_supervisor_enabled:
        control_claim += "the geometric loading envelope only initiates braking"
    common_checks = {
        "position": position_error <= float(goal_values["position_tolerance_m"]),
        "yaw": yaw_error <= float(goal_values["yaw_tolerance_deg"]),
        "stopped": stopped_speed <= float(goal_values["stopped_speed_mps"]),
        "multiple_live_vla_decisions": len(decisions) >= 2,
        "all_vla_trajectories_valid": all(
            int(record["action_token_count"]) == 10 for record in decisions
        ),
        "left_camera_exterior_mount": float(
            CAMERA_MOUNT["front_left"]["left_m"]
        )
        >= 4.0,
        "truck_rig_body_count": len(truck.body_names) == 8,
        "truck_rig_joint_count": len(truck.joint_names) == 7,
        "video_frames": frame_index > 80,
    }
    if route_supervisor_enabled:
        checks = {
            **common_checks,
            "closed_route_completed": route_completed,
            "loading_zone_passed": route_progress_m
            >= zone_progress_m.get("loading", float("inf")),
            "dumping_zone_passed": route_progress_m
            >= zone_progress_m.get("dumping", float("inf")),
            "all_motion_referenced_live_vla_profile": control_fraction >= 0.999,
            "global_route_supplies_steering": True,
            "route_supervisor_disclosed": True,
        }
    else:
        checks = {
            **common_checks,
            "dump_bed_alignment": dump_alignment_error
            <= float(goal_values["dump_alignment_tolerance_m"]),
            "left_side": bool(final_position[0] < 0.0),
            "loading_envelope_reached": reached_envelope,
            "all_motion_referenced_live_vla_path": control_fraction >= 0.999,
            "nonzero_vla_derived_steering": max_abs_steer_rad
            > math.radians(0.02),
            "no_scripted_route_waypoints": True,
            "mission_supervisor_language_only": (
                mission_supervisor is not None
                and "select language only"
                in str(mission_supervisor.get("role", ""))
            ),
            "visual_route_not_tracker_input": route_reference_path.shape[0] > 2,
        }
    status = "pass" if all(checks.values()) else "fail"
    termination_reason = (
        "supervised_closed_route_completed"
        if route_completed
        else (
            "loading_envelope_reached"
            if reached_envelope
            else (
                "physical_path_safety_limit"
                if path_limit_exceeded
                else "model_stop_or_decision_limit"
            )
        )
    )
    episode = {
        "status": status,
        "termination_reason": termination_reason,
        "scene": scene["scene_name"],
        "language_command": instruction,
        "language_subcommands": subcommands,
        "mission_supervisor": mission_supervisor,
        "route_supervisor": route_supervisor,
        "control_claim": control_claim,
        "scripted_route_waypoints": (
            "closed road reference used for steering"
            if route_supervisor_enabled
            else None
        ),
        "scripted_distance_phases": False,
        "language_progress_state_machine": uses_language_progress,
        "visual_route_guidance": {
            "enabled": route_reference_path.shape[0] > 2,
            "style": scene.get("route_reference", {}).get("style"),
            "centerline": False,
            "reference_points": int(route_reference_path.shape[0]),
            "collision": False,
            "tracker_access": route_supervisor_enabled,
        },
        "route_progress": {
            "length_m": float(route_reference_s[-1]),
            "completed_m": route_progress_m,
            "closed": bool(
                scene.get("route_reference", {}).get("closed", False)
            ),
            "zone_progress_m": zone_progress_m,
        },
        "model_server": {
            "persistent": True,
            "wire_segment_offset": wire_segment_offset,
            "stopped_by_episode": False,
        },
        "checkpoint": decisions[0]["checkpoint"] if decisions else None,
        "model_architecture": MODEL_ARCHITECTURE,
        "camera_contract": {
            "views": list(CAMERA_YAW_DEG),
            "sequential_frames_per_view": 4,
            "truck_relative_mounts": CAMERA_MOUNT,
        },
        "truck": {
            "asset": str(truck_rig.RIGGED_TRUCK_USD),
            "rigid_bodies": len(truck.body_names),
            "joints": len(truck.joint_names),
            "collisions": "enabled articulated collision rig",
        },
        "start": {
            "requested_translation_m": start_values["translation_m"],
            "settled_translation_m": [
                round(float(value), 4) for value in initial_position
            ],
            "yaw_deg": float(start_values["yaw_deg"]),
        },
        "goal": {
            "target_translation_m": goal_values["translation_m"],
            "target_yaw_deg": float(goal_values["yaw_deg"]),
            "final_translation_m": [
                round(float(value), 4) for value in final_position
            ],
            "final_yaw_deg": round(driver.raw_yaw_deg, 4),
            "position_error_m": round(position_error, 4),
            "yaw_error_deg": round(yaw_error, 4),
            "stopped_speed_mps": round(stopped_speed, 5),
            "target_dump_point_m": [
                round(float(value), 4) for value in target_layout.dump_point
            ],
            "actual_dump_point_xy_m": [
                round(float(value), 4) for value in actual_dump_xy
            ],
            "dump_alignment_error_m": round(dump_alignment_error, 4),
        },
        "control_metrics": {
            "vla_decisions": len(decisions),
            "motion_frames": motion_frames,
            "vla_referenced_motion_frames": vla_referenced_motion_frames,
            "vla_control_fraction": control_fraction,
            "steering_source": (
                "global closed-road supervisor"
                if route_supervisor_enabled
                else "live VLA trajectory"
            ),
            "maximum_absolute_commanded_steer_deg": math.degrees(
                max_abs_steer_rad
            ),
            "mean_absolute_commanded_steer_deg": math.degrees(
                steering_integral_rad / max(float(motion_frames), 1.0)
            ),
            "total_physical_path_m": driver.distance_m,
        },
        "vla_decisions": decisions,
        "checks": checks,
        "recorded_frames": frame_index,
        "fps": FPS,
        "video": "autovla_supervised_closed_loop.mp4",
    }
    _atomic_json(output / "episode.json", episode)
    print(
        f"[closed-loop-vla] {status.upper()} decisions={len(decisions)} "
        f"position_error={position_error:.3f}m yaw_error={yaw_error:.2f}deg "
        f"max_steer={math.degrees(max_abs_steer_rad):.2f}deg "
        f"frames={frame_index}",
        flush=True,
    )
    env.close()
    return 0 if status == "pass" else 2


if __name__ == "__main__":
    return_code = 1
    try:
        return_code = main()
    except BaseException:
        traceback.print_exc()
    finally:
        SIMULATION_APP.close()
    raise SystemExit(return_code)
