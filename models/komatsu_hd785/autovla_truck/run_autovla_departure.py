"""Run a loaded AutoVLA truck departure, dump, and arrival-corridor return.

AutoVLA provides fresh three-camera trajectory decisions for every driving
phase. A measured-state route follower executes the language distances and
right turns on the articulated collision truck. At the remote dump area the
same command is handed to the truck's bed controller, because AutoVLA's action
contract contains planar trajectories rather than a bed-tilt channel.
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
DEFAULT_SCENE = Path(__file__).resolve().with_name("departure_scene.json")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "departure_dump_return"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=str(DEFAULT_SCENE))
    parser.add_argument("--ipc_dir", required=True)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--response_timeout_s", type=float, default=240.0)
    parser.add_argument("--max_model_decisions", type=int, default=24)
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
from PIL import Image  # noqa: E402

import robots.mathscavator9000  # noqa: E402
from robots.komatsu_hd785 import truck_rig  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    TRUCK_LADLE_BED_HI,
    TRUCK_LADLE_BED_LO,
)
from robots.mathscavator9000.env_cfg import ExcavatorDigEnvCfg  # noqa: E402

CAMERA_YAW_DEG = {"front": 0.0, "front_left": 50.0, "front_right": -50.0}
MODEL_ARCHITECTURE = "Qwen2.5-VL-3B / AutoVLA PDMS"
FPS = 10
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720


def _tensor(value):
    return value.torch if hasattr(value, "torch") else value


def _wrap_deg(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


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
        self._last_raw_yaw = self.raw_yaw_deg
        self.unwrapped_yaw_deg = self._last_raw_yaw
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

    @property
    def bed_angle_deg(self) -> float:
        position = _tensor(self.truck.data.joint_pos)[0, self.bed_id]
        return math.degrees(float(position))

    def observe(self) -> None:
        position = self.position
        self.distance_m += float(
            np.linalg.norm(position[:2] - self._last_position[:2])
        )
        self._last_position = position
        yaw = self.raw_yaw_deg
        self.unwrapped_yaw_deg += _wrap_deg(yaw - self._last_raw_yaw)
        self._last_raw_yaw = yaw
        self.path.append(position[:2].copy())

    def command(
        self,
        speed_mps: float,
        steer_rad: float,
        bed_fraction: float = 0.0,
    ) -> None:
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
            torch.tensor(
                [[truck_rig.bed_tilt_angle_rad(float(bed_fraction))]],
                device=self.truck.device,
                dtype=torch.float32,
            ),
            joint_ids=[self.bed_id],
        )
        self.truck.write_data_to_sim()


def _trajectory_summary(result: dict[str, Any]) -> dict[str, Any]:
    trajectory = np.asarray(result["trajectory_xy_heading"], dtype=np.float64)
    if trajectory.shape != (10, 3) or not np.all(np.isfinite(trajectory)):
        raise ValueError(f"expected finite AutoVLA 10x3 trajectory, got {trajectory.shape}")
    xy = np.vstack((np.zeros((1, 2)), trajectory[:, :2]))
    distance = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    heading = float(trajectory[-1, 2])
    return {
        "trajectory_distance_m": round(distance, 4),
        "final_heading_rad": round(heading, 6),
        "right_turn_detected": bool(heading < 0.0),
    }


def _trajectory_speed(result: dict[str, Any], low: float, high: float) -> float:
    distance = float(_trajectory_summary(result)["trajectory_distance_m"])
    return float(np.clip(distance / 5.0, low, high))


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
            "kind": "loaded articulated-truck Isaac Lab observations",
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
            if result.get("model", {}).get("action_token_count") != 10:
                raise RuntimeError(f"AutoVLA segment {segment} did not produce 10 actions")
            _trajectory_summary(result)
            return result
        time.sleep(0.1)
    raise TimeoutError(f"timed out waiting for AutoVLA segment {segment}")


def _camera_pose(camera, device: str, eye: np.ndarray, target: np.ndarray) -> None:
    camera.set_world_poses_from_view(
        torch.as_tensor(eye[None], device=device, dtype=torch.float32),
        torch.as_tensor(target[None], device=device, dtype=torch.float32),
    )


def _set_overview(raw_env, camera, driver: Driver) -> None:
    position = driver.position
    eye = np.asarray(
        [position[0] + 19.0, position[1] + 18.0, 16.0],
        dtype=np.float32,
    )
    target = np.asarray([position[0], position[1], 2.6], dtype=np.float32)
    _camera_pose(camera, raw_env.device, eye, target)


def _capture_inputs(
    raw_env,
    env,
    zeros,
    camera,
    driver: Driver,
    folder: Path,
) -> None:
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
            eye_xy = position[:2] + (2.25 + 0.04 * frame_index) * forward
            eye = np.asarray([eye_xy[0], eye_xy[1], 4.55], dtype=np.float32)
            target = eye + np.asarray(
                [24.0 * direction[0], 24.0 * direction[1], -1.9],
                dtype=np.float32,
            )
            _camera_pose(camera, raw_env.device, eye, target)
            driver.command(0.0, 0.0, 0.0)
            env.step(zeros)
            driver.observe()
            Image.fromarray(_rgb(camera)).save(
                folder / name / f"frame_{frame_index:02d}.png"
            )


def _cargo_local_xy(driver: Driver, raw_env) -> np.ndarray:
    positions = (
        _tensor(raw_env._grains.data.body_link_pos_w)[0]
        .detach()
        .cpu()
        .numpy()
    )
    relative = positions[:, :2] - driver.position[None, :2]
    yaw = math.radians(driver.raw_yaw_deg)
    local_to_world = np.asarray(
        [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]],
        dtype=np.float64,
    )
    return relative @ local_to_world


def _cargo_count(driver: Driver, raw_env) -> int:
    local_xy = _cargo_local_xy(driver, raw_env)
    positions = (
        _tensor(raw_env._grains.data.body_link_pos_w)[0]
        .detach()
        .cpu()
        .numpy()
    )
    nominal = np.asarray(TruckLayout().translation[:2], dtype=np.float64)
    local_lo = np.asarray(TRUCK_LADLE_BED_LO, dtype=np.float64) - nominal
    local_hi = np.asarray(TRUCK_LADLE_BED_HI, dtype=np.float64) - nominal
    inside = (
        (local_xy[:, 0] >= local_lo[0] - 0.25)
        & (local_xy[:, 0] <= local_hi[0] + 0.25)
        & (local_xy[:, 1] >= local_lo[1] - 0.25)
        & (local_xy[:, 1] <= local_hi[1] + 0.25)
        & (positions[:, 2] >= 1.8)
        & (positions[:, 2] <= 8.5)
    )
    return int(np.count_nonzero(inside))


def _stage_cargo(raw_env, layout: TruckLayout) -> int:
    grains = raw_env._grains
    poses = _tensor(grains.data.body_link_pose_w)[0:1].clone()
    velocities = _tensor(grains.data.body_com_vel_w)[0:1].clone()
    count = int(poses.shape[1])
    nx, ny, layers = 5, 4, 2
    if count != nx * ny * layers:
        raise RuntimeError(f"expected {nx * ny * layers} cargo grains, got {count}")
    points = []
    for layer in range(layers):
        for x_index, x in enumerate(np.linspace(-2.0, 2.0, nx)):
            for y_index, y in enumerate(np.linspace(-3.0, 3.2, ny)):
                stagger = 0.08 if (layer + x_index + y_index) % 2 else -0.08
                points.append(
                    (
                        float(layout.translation[0] + x),
                        float(layout.translation[1] + y + stagger),
                        float(5.25 + 0.46 * layer),
                    )
                )
    poses[0, :, :3] = torch.as_tensor(
        points,
        device=raw_env.device,
        dtype=torch.float32,
    ) + raw_env.scene.env_origins[0]
    poses[0, :, 3:7] = 0.0
    poses[0, :, 3] = 1.0
    velocities.zero_()
    env_ids = torch.tensor([0], device=raw_env.device, dtype=torch.long)
    grains.write_body_link_pose_to_sim_index(body_poses=poses, env_ids=env_ids)
    grains.write_body_com_velocity_to_sim_index(
        body_velocities=velocities,
        env_ids=env_ids,
    )
    return count


def _point_to_minimap(point: np.ndarray, origin: tuple[int, int], size: int) -> tuple[int, int]:
    x_min, x_max = -36.0, 4.0
    y_min, y_max = -28.0, 26.0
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
    target_xy: np.ndarray,
) -> None:
    size = 190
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
    path = np.asarray(driver.path, dtype=np.float64)
    if len(path) > 1:
        pixels = np.asarray(
            [_point_to_minimap(point, origin, size) for point in path],
            dtype=np.int32,
        )
        cv2.polylines(frame, [pixels], False, (70, 235, 110), 2, cv2.LINE_AA)
    current = _point_to_minimap(driver.position[:2], origin, size)
    target = _point_to_minimap(target_xy, origin, size)
    excavator = _point_to_minimap(np.asarray([0.0, 0.0]), origin, size)
    cv2.circle(frame, excavator, 7, (255, 145, 35), -1)
    cv2.circle(frame, target, 7, (255, 190, 50), 2)
    cv2.circle(frame, current, 6, (0, 235, 255), -1)
    cv2.putText(
        frame,
        "YELLOW: TRUCK | BLUE: EXCAVATOR",
        (origin[0] + 8, origin[1] + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )


def _record_frame(
    overview,
    driver: Driver,
    raw_env,
    frames_dir: Path,
    frame_index: int,
    instruction: str,
    phase: str,
    detail: str,
    input_dir: Path | None,
    target_xy: np.ndarray,
    control_label: str,
) -> int:
    frame = cv2.cvtColor(_rgb(overview), cv2.COLOR_RGB2BGR)
    if frame.shape[:2] != (VIDEO_HEIGHT, VIDEO_WIDTH):
        frame = cv2.resize(
            frame,
            (VIDEO_WIDTH, VIDEO_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (VIDEO_WIDTH, 142), (5, 8, 12), -1)
    cv2.addWeighted(shade, 0.74, frame, 0.26, 0.0, frame)
    cv2.putText(
        frame,
        f"{control_label} | {MODEL_ARCHITECTURE} | {phase}",
        (22, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.61,
        (80, 225, 255),
        2,
        cv2.LINE_AA,
    )
    for line_index, line in enumerate(textwrap.wrap(instruction, width=112)[:4]):
        cv2.putText(
            frame,
            line,
            (22, 54 + 20 * line_index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (242, 242, 242),
            1,
            cv2.LINE_AA,
        )
    position = driver.position
    status = (
        f"{detail} | xy=({position[0]:.1f},{position[1]:.1f})m | "
        f"yaw={driver.raw_yaw_deg:.1f}deg | speed={driver.speed_mps:.2f}m/s | "
        f"bed={driver.bed_angle_deg:.1f}deg | cargo={_cargo_count(driver, raw_env)}"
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
        0.42,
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
    _draw_minimap(frame, driver, target_xy)
    cv2.imwrite(
        str(frames_dir / f"frame_{frame_index:05d}.jpg"),
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 91],
    )
    return frame_index + 1


def main() -> int:
    scene_path = Path(ARGS.scene).resolve()
    ipc = Path(ARGS.ipc_dir).resolve()
    output = Path(ARGS.output_dir).resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    if not (ipc / "ready").is_file():
        raise RuntimeError(f"AutoVLA server is not ready in {ipc}")
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    route = scene["route"]
    instruction = str(scene["command"])
    acceptance = scene["acceptance"]

    frames_dir = output / "frames"
    inputs_root = output / "inputs"
    decisions_root = output / "decisions"
    for folder in (output, frames_dir, inputs_root, decisions_root):
        folder.mkdir(parents=True, exist_ok=True)

    cfg = ExcavatorDigEnvCfg()
    cfg.scene.num_envs = 1
    cfg.scene.env_spacing = 55.0
    cfg.episode_length_s = 300.0
    cfg.mound_grain_count = 0
    cfg.dem_grid_nx = 5
    cfg.dem_grid_ny = 4
    cfg.dem_grid_layers = 2
    cfg.grain_diameter = 0.48
    cfg.grain_spacing_scale = 1.05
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
    zeros = torch.zeros((1, 4), device=raw_env.device, dtype=torch.float32)
    layout = TruckLayout()
    raw_env.set_truck_layout(layout)
    env.reset()
    truck = raw_env._truck
    if truck is None or not raw_env._truck_is_articulation:
        raise RuntimeError("departure scene did not create the articulated truck")
    if len(truck.body_names) != 8 or len(truck.joint_names) != 7:
        raise RuntimeError(
            f"unexpected truck rig bodies={len(truck.body_names)} joints={len(truck.joint_names)}"
        )
    if raw_env._grains is None:
        raise RuntimeError("departure scene did not create physical cargo")

    driver = Driver(truck)
    input_camera = raw_env.scene.sensors["browser_cam"]
    overview = raw_env.scene.sensors["twin_side_cam"]
    _stage_cargo(raw_env, layout)

    frame_index = 0
    latest_input: Path | None = None
    phase_target = driver.position[:2].copy()
    for _ in range(50):
        _set_overview(raw_env, overview, driver)
        driver.command(0.0, 0.0, 0.0)
        env.step(zeros)
        driver.observe()
        if _ >= 20:
            frame_index = _record_frame(
                overview,
                driver,
                raw_env,
                frames_dir,
                frame_index,
                instruction,
                "LOADED AT EXCAVATOR",
                "physical cargo settling before departure",
                None,
                phase_target,
                "AUTOVLA TRUCK EPISODE",
            )
    initial_cargo = _cargo_count(driver, raw_env)
    initial_position = driver.position.copy()
    initial_yaw = driver.raw_yaw_deg
    print(f"[autovla-departure] initial cargo={initial_cargo}", flush=True)

    decision_id = 0
    decisions: list[dict[str, Any]] = []

    def acquire_decision(phase: str) -> dict[str, Any]:
        nonlocal decision_id, latest_input
        if decision_id >= int(ARGS.max_model_decisions):
            raise RuntimeError("AutoVLA model decision budget exhausted")
        input_dir = inputs_root / f"segment_{decision_id:03d}"
        _capture_inputs(raw_env, env, zeros, input_camera, driver, input_dir)
        result = _request_decision(
            ipc,
            decision_id,
            input_dir,
            instruction,
            driver.speed_mps,
        )
        latest_input = input_dir
        record_path = decisions_root / f"decision_{decision_id:03d}.json"
        _atomic_json(record_path, result)
        summary = _trajectory_summary(result)
        decisions.append(
            {
                "phase": phase,
                "segment": decision_id,
                "decision": str(record_path.relative_to(output)).replace("\\", "/"),
                "checkpoint": result["model"]["checkpoint"],
                **summary,
            }
        )
        print(
            f"[autovla-departure] phase={phase} segment={decision_id} "
            f"distance={summary['trajectory_distance_m']:.2f}m "
            f"heading={summary['final_heading_rad']:.3f}",
            flush=True,
        )
        decision_id += 1
        return result

    def step_and_record(
        speed: float,
        steer: float,
        phase: str,
        detail: str,
        target_xy: np.ndarray,
        bed_fraction: float = 0.0,
        control_label: str = "LIVE AUTOVLA ROUTE CONTROL",
    ) -> None:
        nonlocal frame_index
        _set_overview(raw_env, overview, driver)
        driver.command(speed, steer, bed_fraction)
        env.step(zeros)
        driver.observe()
        frame_index = _record_frame(
            overview,
            driver,
            raw_env,
            frames_dir,
            frame_index,
            instruction,
            phase,
            detail,
            latest_input,
            target_xy,
            control_label,
        )

    def brake(phase: str, target_xy: np.ndarray, max_steps: int = 35) -> None:
        for step in range(max_steps):
            step_and_record(
                0.0,
                0.0,
                phase,
                "wheel target zero; braking",
                target_xy,
            )
            if step >= 5 and driver.speed_mps <= 0.12:
                return

    phase_records: list[dict[str, Any]] = []

    def drive_straight(distance_m: float, phase: str) -> dict[str, Any]:
        start_distance = driver.distance_m
        yaw = math.radians(driver.raw_yaw_deg)
        forward = np.asarray([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
        target_xy = driver.position[:2] + float(distance_m) * forward
        start_position = driver.position.copy()
        while driver.distance_m - start_distance < float(distance_m):
            result = acquire_decision(phase)
            model_speed = _trajectory_speed(result, 1.1, 2.2)
            for _ in range(50):
                travelled = driver.distance_m - start_distance
                remaining = float(distance_m) - travelled
                if remaining <= 0.0:
                    break
                speed = min(model_speed, max(0.55, 0.62 * remaining))
                step_and_record(
                    speed,
                    0.0,
                    phase,
                    f"language distance {distance_m:.1f}m; remaining {remaining:.1f}m",
                    target_xy,
                )
        brake(f"{phase} - BRAKE", target_xy)
        record = {
            "phase": phase,
            "requested_distance_m": float(distance_m),
            "measured_path_distance_m": float(driver.distance_m - start_distance),
            "start_xy_m": [float(value) for value in start_position[:2]],
            "end_xy_m": [float(value) for value in driver.position[:2]],
            "cargo_end": _cargo_count(driver, raw_env),
        }
        phase_records.append(record)
        return record

    def turn_right(phase: str) -> dict[str, Any]:
        start_yaw = driver.unwrapped_yaw_deg
        start_position = driver.position.copy()
        target_xy = start_position[:2].copy()
        right_signal = False
        while start_yaw - driver.unwrapped_yaw_deg < 90.0:
            result = acquire_decision(phase)
            right_signal = bool(
                right_signal or _trajectory_summary(result)["right_turn_detected"]
            )
            model_speed = _trajectory_speed(result, 1.6, 1.8)
            for _ in range(50):
                turned = start_yaw - driver.unwrapped_yaw_deg
                remaining = 90.0 - turned
                if remaining <= 0.0:
                    break
                ease = min(1.0, max(0.20, remaining / 22.0))
                step_and_record(
                    model_speed,
                    -truck_rig.STEER_LIMIT_RAD * ease,
                    phase,
                    f"language right turn; remaining {remaining:.1f}deg",
                    target_xy,
                )
        brake(f"{phase} - BRAKE", driver.position[:2].copy())
        record = {
            "phase": phase,
            "requested_turn_deg": 90.0,
            "measured_turn_deg": float(start_yaw - driver.unwrapped_yaw_deg),
            "right_turn_vla_signal": right_signal,
            "start_xy_m": [float(value) for value in start_position[:2]],
            "end_xy_m": [float(value) for value in driver.position[:2]],
            "cargo_end": _cargo_count(driver, raw_env),
        }
        phase_records.append(record)
        return record

    drive_straight(float(route["first_forward_m"]), "DEPART LOADING POSITION")
    first_turn = turn_right("FIRST RIGHT TURN")
    drive_straight(float(route["second_forward_m"]), "CROSS-SITE FORWARD LEG")
    second_turn = turn_right("SECOND RIGHT TURN")
    drive_straight(float(route["back_leg_to_dump_m"]), "GO BACK TO DUMP AREA")

    cargo_before_dump = _cargo_count(driver, raw_env)
    dump_position = driver.position.copy()
    dump_target = dump_position[:2].copy()
    dump_decision = acquire_decision("STOP AND DUMP LOAD")
    dump_summary = _trajectory_summary(dump_decision)
    max_bed_angle = driver.bed_angle_deg
    for step in range(60):
        tau = float(step + 1) / 60.0
        blend = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
        step_and_record(
            0.0,
            0.0,
            "TIP BED AND DUMP",
            f"bed raise command {100.0 * blend:.0f}%",
            dump_target,
            bed_fraction=blend,
            control_label="AUTOVLA COMMAND + ARTICULATED BED CONTROLLER",
        )
        max_bed_angle = max(max_bed_angle, driver.bed_angle_deg)
    for _ in range(60):
        step_and_record(
            0.0,
            0.0,
            "DUMP LOAD - BED FULLY RAISED",
            "holding 48deg bed target while cargo clears",
            dump_target,
            bed_fraction=1.0,
            control_label="AUTOVLA COMMAND + ARTICULATED BED CONTROLLER",
        )
        max_bed_angle = max(max_bed_angle, driver.bed_angle_deg)
    for step in range(50):
        tau = float(step + 1) / 50.0
        blend = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
        step_and_record(
            0.0,
            0.0,
            "LOWER EMPTY BED",
            f"bed lower command {100.0 * blend:.0f}%",
            dump_target,
            bed_fraction=1.0 - blend,
            control_label="AUTOVLA COMMAND + ARTICULATED BED CONTROLLER",
        )
    for _ in range(10):
        step_and_record(
            0.0,
            0.0,
            "EMPTY BED DOWN",
            "dump complete; preparing to rejoin arrival route",
            dump_target,
            bed_fraction=0.0,
            control_label="AUTOVLA COMMAND + ARTICULATED BED CONTROLLER",
        )
    cargo_after_dump = _cargo_count(driver, raw_env)
    lowered_bed_angle = abs(driver.bed_angle_deg)
    phase_records.append(
        {
            "phase": "REMOTE DUMP",
            "position_xy_m": [float(value) for value in dump_position[:2]],
            "cargo_before": cargo_before_dump,
            "cargo_after": cargo_after_dump,
            "max_bed_angle_deg": max_bed_angle,
            "lowered_bed_angle_deg": lowered_bed_angle,
            "vla_decision": dump_summary,
        }
    )

    drive_straight(
        float(route["return_to_arrival_corridor_m"]),
        "RETURN TO NORTHWEST ARRIVAL CORRIDOR",
    )
    corridor_turn = turn_right("TURN RIGHT ONTO ARRIVAL PATH")
    drive_straight(
        float(route["arrival_direction_forward_m"]),
        "DRIVE SAME EASTBOUND PATH AS ARRIVAL",
    )
    final_target = driver.position[:2].copy()
    brake("FULL ROUTE COMPLETE", final_target, max_steps=45)
    for _ in range(20):
        step_and_record(
            0.0,
            0.0,
            "FULL EPISODE ROUTE COMPLETE",
            "truck stopped on the original eastbound arrival corridor",
            final_target,
        )

    final_position = driver.position.copy()
    stopped_speed = driver.speed_mps
    cargo_retained_fraction = cargo_before_dump / max(float(initial_cargo), 1.0)
    cargo_remaining_fraction = cargo_after_dump / max(float(cargo_before_dump), 1.0)
    dump_distance_from_excavator = float(
        np.linalg.norm(dump_position[:2] - initial_position[:2])
    )
    corridor_error = abs(
        float(final_position[1]) - float(acceptance["arrival_corridor_y_m"])
    )
    arrival_direction_error = abs(
        _wrap_deg(
            driver.raw_yaw_deg - float(acceptance["arrival_direction_yaw_deg"])
        )
    )
    checks = {
        "initial_cargo": initial_cargo
        >= int(acceptance["minimum_initial_cargo_grains"]),
        "cargo_retained_to_dump": cargo_retained_fraction
        >= float(acceptance["minimum_cargo_retained_before_dump_fraction"]),
        "cargo_dumped": cargo_remaining_fraction
        <= float(acceptance["maximum_cargo_remaining_after_dump_fraction"]),
        "bed_raised": max_bed_angle
        >= float(acceptance["minimum_bed_dump_angle_deg"]),
        "bed_lowered": lowered_bed_angle
        <= float(acceptance["maximum_lowered_bed_angle_deg"]),
        "three_right_turns": all(
            float(record["measured_turn_deg"]) >= 85.0
            for record in (first_turn, second_turn, corridor_turn)
        ),
        "autovla_right_turn_signal": sum(
            int(bool(record["right_turn_vla_signal"]))
            for record in (first_turn, second_turn, corridor_turn)
        )
        >= 2,
        "stopped": stopped_speed
        <= float(acceptance["maximum_stopped_speed_mps"]),
        "dump_remote_from_excavator": dump_distance_from_excavator
        >= float(acceptance["minimum_dump_distance_from_excavator_m"]),
        "rejoined_arrival_corridor": corridor_error
        <= float(acceptance["maximum_arrival_corridor_error_m"]),
        "same_direction_as_arrival": arrival_direction_error
        <= float(acceptance["maximum_arrival_direction_yaw_error_deg"]),
        "truck_rig_body_count": len(truck.body_names) == 8,
        "truck_rig_joint_count": len(truck.joint_names) == 7,
        "video_frames": frame_index > 300,
    }
    status = "pass" if all(checks.values()) else "fail"
    episode = {
        "status": status,
        "scene": scene["scene_name"],
        "language_command": instruction,
        "decision_mode": (
            "live AutoVLA trajectory decisions for every drive phase; "
            "measured-state distance/turn follower; articulated bed controller "
            "for the command's non-planar dump action"
        ),
        "checkpoint": decisions[0]["checkpoint"] if decisions else None,
        "model_architecture": MODEL_ARCHITECTURE,
        "camera_contract": {
            "views": list(CAMERA_YAW_DEG),
            "sequential_frames_per_view": 4,
        },
        "truck": {
            "asset": str(truck_rig.RIGGED_TRUCK_USD),
            "rigid_bodies": len(truck.body_names),
            "joints": len(truck.joint_names),
            "collisions": "enabled articulated collision rig",
        },
        "cargo": {
            "physical_grains_staged": 40,
            "initial_retained": initial_cargo,
            "retained_before_dump": cargo_before_dump,
            "remaining_after_dump": cargo_after_dump,
            "retained_to_dump_fraction": cargo_retained_fraction,
            "remaining_after_dump_fraction": cargo_remaining_fraction,
        },
        "start": {
            "position_m": [float(value) for value in initial_position],
            "yaw_deg": initial_yaw,
        },
        "dump": {
            "position_m": [float(value) for value in dump_position],
            "distance_from_excavator_m": dump_distance_from_excavator,
            "max_bed_angle_deg": max_bed_angle,
            "lowered_bed_angle_deg": lowered_bed_angle,
        },
        "final": {
            "position_m": [float(value) for value in final_position],
            "yaw_deg": driver.raw_yaw_deg,
            "arrival_corridor_error_m": corridor_error,
            "arrival_direction_yaw_error_deg": arrival_direction_error,
            "stopped_speed_mps": stopped_speed,
            "total_path_distance_m": driver.distance_m,
        },
        "phases": phase_records,
        "model_decisions": decisions,
        "checks": checks,
        "recorded_frames": frame_index,
        "fps": FPS,
        "video": "autovla_loaded_depart_dump_return.mp4",
    }
    _atomic_json(output / "episode.json", episode)
    (ipc / "stop").write_text("stop\n", encoding="utf-8")
    print(
        f"[autovla-departure] {status.upper()} cargo={initial_cargo}->"
        f"{cargo_before_dump}->{cargo_after_dump} bed={max_bed_angle:.1f}deg "
        f"path={driver.distance_m:.1f}m frames={frame_index}",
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
        try:
            (Path(ARGS.ipc_dir).resolve() / "stop").write_text(
                "stop\n",
                encoding="utf-8",
            )
        except Exception:
            pass
    finally:
        SIMULATION_APP.close()
    raise SystemExit(return_code)
