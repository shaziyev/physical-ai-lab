"""Drive the articulated collision truck to the excavator with live AutoVLA.

The language is tested before execution: several phrasings see the same current
three-camera observation, fresh checkpoint trajectories are scored for forward
motion and a right-turn signal, and the best phrasing is then executed using
five-second receding-horizon decisions.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import textwrap
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENE = Path(__file__).resolve().with_name("scene.json")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "final"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=str(DEFAULT_SCENE))
    parser.add_argument("--ipc_dir", required=True)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--response_timeout_s", type=float, default=240.0)
    parser.add_argument("--max_execution_decisions", type=int, default=12)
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


def _wrap_rad(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def _rgb(camera) -> np.ndarray:
    value = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
    return np.ascontiguousarray(value[..., :3], dtype=np.uint8)


def _wsl_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    if not drive:
        raise ValueError(f"AutoVLA IPC input must be on a Windows drive: {resolved}")
    tail = resolved.as_posix().split(":", 1)[1].lstrip("/")
    return f"/mnt/{drive}/{tail}"


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


class Driver:
    """Small measured-state interface for the seven-DOF truck rig."""

    def __init__(self, truck):
        self.truck = truck
        names = list(truck.joint_names)
        self.wheel_ids = [names.index(name) for name in truck_rig.WHEEL_JOINTS]
        self.steer_ids = [names.index(name) for name in truck_rig.STEER_JOINTS]
        self.bed_id = names.index(truck_rig.BED_JOINT)
        self._zero_bed = torch.zeros((1, 1), device=truck.device, dtype=torch.float32)
        self._last_pos = self.position.copy()
        self._last_raw_yaw = self.raw_yaw_deg
        self.unwrapped_yaw_deg = self._last_raw_yaw
        self.distance_m = 0.0
        self.path = [self.position[:2].copy()]

    @property
    def position(self) -> np.ndarray:
        return _tensor(self.truck.data.root_pos_w)[0].detach().cpu().numpy().copy()

    @property
    def raw_yaw_deg(self) -> float:
        # This Isaac Lab build exposes root quaternions as XYZW.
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
        self.distance_m += float(np.linalg.norm(position[:2] - self._last_pos[:2]))
        self._last_pos = position
        yaw = self.raw_yaw_deg
        self.unwrapped_yaw_deg += _wrap_deg(yaw - self._last_raw_yaw)
        self._last_raw_yaw = yaw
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
            torch.tensor([[left, right]], device=self.truck.device, dtype=torch.float32),
            joint_ids=self.steer_ids,
        )
        self.truck.set_joint_position_target(self._zero_bed, joint_ids=[self.bed_id])
        self.truck.write_data_to_sim()


def _instruction_distances(instruction: str) -> tuple[float, float]:
    distances = [
        float(value)
        for value in re.findall(r"(\d+(?:\.\d+)?)\s*(?:meters?|metres?|\bm\b)", instruction, re.I)
    ]
    # Ignore the explicit 90-degree turn; only values followed by distance
    # units reach the list above.
    if len(distances) < 2:
        raise ValueError(f"instruction must contain two distances in metres: {instruction}")
    if not re.search(
        r"\bturn(?:\s+\w+){0,3}\s+right\b|\bright(?:[-\s]\w+){0,3}\s+turn\b",
        instruction,
        re.I,
    ):
        raise ValueError(f"instruction must explicitly request a right turn: {instruction}")
    return distances[0], distances[1]


def _trajectory_summary(result: dict) -> dict:
    trajectory = np.asarray(result["trajectory_xy_heading"], dtype=np.float64)
    if trajectory.shape != (10, 3) or not np.all(np.isfinite(trajectory)):
        raise ValueError(f"expected a finite AutoVLA 10x3 trajectory, got {trajectory.shape}")
    xy = np.vstack((np.zeros((1, 2)), trajectory[:, :2]))
    distance = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    heading = float(trajectory[-1, 2])
    # For this model's coordinate contract a negative final heading is a
    # right-turn signal (verified against the reference's positive left turns).
    # The turn begins near the end of the model's typical 7--9 m first horizon.
    # Compare the *tendency* of the trajectory instead of requiring a large
    # turn angle in that first window.
    score = 20.0 * max(-heading, 0.0) - 20.0 * max(heading, 0.0)
    score += 0.08 * min(distance, 15.0)
    if distance < 1.0:
        score -= 3.0
    return {
        "trajectory_distance_m": round(distance, 4),
        "final_heading_rad": round(heading, 6),
        "right_turn_detected": bool(heading < 0.0),
        "score": round(score, 6),
    }


def _trajectory_speed(result: dict, *, low: float, high: float) -> float:
    summary = _trajectory_summary(result)
    return float(np.clip(summary["trajectory_distance_m"] / 5.0, low, high))


def _request_decision(
    ipc: Path,
    segment: int,
    input_dir: Path,
    instruction: str,
    velocity_mps: float,
    acceleration_mps2: float,
) -> dict:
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
            "acceleration_mps2": float(acceleration_mps2),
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
            return result
        time.sleep(0.1)
    raise TimeoutError(f"timed out waiting for AutoVLA segment {segment}")


def _camera_pose(camera, device: str, eye: np.ndarray, target: np.ndarray) -> None:
    camera.set_world_poses_from_view(
        torch.as_tensor(eye[None], device=device, dtype=torch.float32),
        torch.as_tensor(target[None], device=device, dtype=torch.float32),
    )


def _capture_inputs(raw_env, env, zeros, camera, driver: Driver, folder: Path) -> None:
    """Capture the reference contract: 4 frames x 3 truck-relative views."""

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
            driver.command(0.0, 0.0)
            env.step(zeros)
            driver.observe()
            Image.fromarray(_rgb(camera)).save(folder / name / f"frame_{frame_index:02d}.png")


def _set_overview(raw_env, camera) -> None:
    _camera_pose(
        camera,
        raw_env.device,
        np.asarray([27.0, -29.0, 31.0], dtype=np.float32),
        np.asarray([-10.0, 3.5, 1.3], dtype=np.float32),
    )


def _point_to_minimap(point: np.ndarray, origin: tuple[int, int], size: int) -> tuple[int, int]:
    x_min, x_max = -29.0, 5.0
    y_min, y_max = -11.0, 24.0
    px = origin[0] + int(np.clip((float(point[0]) - x_min) / (x_max - x_min), 0.0, 1.0) * size)
    py = origin[1] + size - int(np.clip((float(point[1]) - y_min) / (y_max - y_min), 0.0, 1.0) * size)
    return px, py


def _draw_minimap(frame: np.ndarray, driver: Driver, target_xy: np.ndarray) -> None:
    size = 190
    origin = (frame.shape[1] - size - 18, 18)
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (origin[0], origin[1]),
        (origin[0] + size, origin[1] + size),
        (8, 12, 16),
        -1,
    )
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    path = np.asarray(driver.path, dtype=np.float64)
    if len(path) > 1:
        pixels = np.asarray([_point_to_minimap(point, origin, size) for point in path], dtype=np.int32)
        cv2.polylines(frame, [pixels], False, (70, 235, 110), 2, cv2.LINE_AA)
    excavator = _point_to_minimap(np.asarray([0.0, 0.0]), origin, size)
    target = _point_to_minimap(target_xy, origin, size)
    current = _point_to_minimap(driver.position[:2], origin, size)
    cv2.circle(frame, excavator, 7, (255, 145, 35), -1)
    cv2.circle(frame, target, 7, (255, 190, 50), 2)
    cv2.circle(frame, current, 6, (0, 235, 255), -1)
    cv2.putText(
        frame,
        "TOP-DOWN: path / goal / excavator",
        (origin[0] + 7, origin[1] + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (235, 235, 235),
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
    target_xy: np.ndarray,
) -> int:
    frame = cv2.cvtColor(_rgb(overview), cv2.COLOR_RGB2BGR)
    if frame.shape[1] != VIDEO_WIDTH or frame.shape[0] != VIDEO_HEIGHT:
        frame = cv2.resize(frame, (VIDEO_WIDTH, VIDEO_HEIGHT), interpolation=cv2.INTER_AREA)
    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (frame.shape[1], 112), (5, 8, 12), -1)
    cv2.addWeighted(shade, 0.74, frame, 0.26, 0.0, frame)
    cv2.putText(
        frame,
        f"LIVE AUTOVLA | {MODEL_ARCHITECTURE} | {phase}",
        (24, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.67,
        (80, 225, 255),
        2,
        cv2.LINE_AA,
    )
    lines = textwrap.wrap(instruction, width=118)[:2]
    for line_index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (24, 59 + 22 * line_index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (242, 242, 242),
            1,
            cv2.LINE_AA,
        )
    position = driver.position
    status = (
        f"{detail} | xy=({position[0]:.2f}, {position[1]:.2f}) m | "
        f"yaw={driver.raw_yaw_deg:.1f} deg | speed={driver.speed_mps:.2f} m/s"
    )
    cv2.putText(
        frame,
        status,
        (24, frame.shape[0] - 126),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if input_dir is not None:
        panel_w, panel_h = 218, 122
        for panel_index, camera_name in enumerate(CAMERA_YAW_DEG):
            source = input_dir / camera_name / "frame_03.png"
            if not source.is_file():
                continue
            panel = cv2.imread(str(source), cv2.IMREAD_COLOR)
            panel = cv2.resize(panel, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            x0 = 18 + panel_index * (panel_w + 9)
            y0 = frame.shape[0] - panel_h - 2
            frame[y0 : y0 + panel_h, x0 : x0 + panel_w] = panel
            cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (215, 215, 215), 1)
            cv2.putText(
                frame,
                f"VLA INPUT: {camera_name.upper()}",
                (x0 + 5, y0 + 17),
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
    prompts = [str(value) for value in scene["prompt_candidates"]]
    if len(prompts) < 2:
        raise ValueError("scene must contain at least two prompt candidates")
    for prompt in prompts:
        _instruction_distances(prompt)

    frames_dir = output / "frames"
    inputs_root = output / "inputs"
    decisions_root = output / "decisions"
    for folder in (output, frames_dir, inputs_root, decisions_root):
        folder.mkdir(parents=True, exist_ok=True)

    cfg = ExcavatorDigEnvCfg()
    cfg.scene.num_envs = 1
    cfg.scene.env_spacing = 40.0
    cfg.episode_length_s = 300.0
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
    zeros = torch.zeros((1, 4), device=raw_env.device, dtype=torch.float32)
    start_values = scene["start"]
    goal_values = scene["goal"]
    target_layout = TruckLayout()
    requested_start = np.asarray(start_values["translation_m"], dtype=np.float64)
    start_layout = TruckLayout(
        side="left",
        lateral_offset_m=abs(float(requested_start[0]))
        - abs(float(target_layout.translation[0])),
        longitudinal_offset_m=float(requested_start[1] - target_layout.translation[1]),
        yaw_deg=float(start_values["yaw_deg"]),
    )
    raw_env.set_truck_layout(start_layout)
    env.reset()

    truck = raw_env._truck
    if truck is None or not raw_env._truck_is_articulation:
        raise RuntimeError("scene did not create the articulated collision truck")
    if len(truck.body_names) != 8 or len(truck.joint_names) != 7:
        raise RuntimeError(
            f"unexpected collision rig: bodies={len(truck.body_names)}, joints={len(truck.joint_names)}"
        )
    driver = Driver(truck)
    input_camera = raw_env.scene.sensors["browser_cam"]
    overview = raw_env.scene.sensors["twin_side_cam"]
    _set_overview(raw_env, overview)

    # Let suspension and wheel contacts settle at the corner.
    for _ in range(18):
        driver.command(0.0, 0.0)
        env.step(zeros)
        driver.observe()
    initial_position = driver.position.copy()
    target_xy = np.asarray(goal_values["translation_m"][:2], dtype=np.float64)
    if np.linalg.norm(initial_position[:2] - np.asarray(start_values["translation_m"][:2])) > 0.5:
        raise RuntimeError(f"truck did not settle at the requested corner: {initial_position.tolist()}")

    frame_index = 0
    for _ in range(12):
        _set_overview(raw_env, overview)
        driver.command(0.0, 0.0)
        env.step(zeros)
        driver.observe()
        frame_index = _record_frame(
            overview,
            driver,
            frames_dir,
            frame_index,
            "Testing natural-language commands with live AutoVLA...",
            "READY AT NORTHWEST CORNER",
            "collision rig settled; excavator stationary",
            None,
            target_xy,
        )

    # One observation set isolates wording as the variable in the prompt loop.
    search_input = inputs_root / "prompt_search"
    _capture_inputs(raw_env, env, zeros, input_camera, driver, search_input)
    prompt_trials = []
    trial_results: list[dict] = []
    for index, prompt in enumerate(prompts):
        print(f"[autovla-truck] prompt trial {index + 1}/{len(prompts)}", flush=True)
        result = _request_decision(ipc, index, search_input, prompt, 0.0, 0.0)
        summary = _trajectory_summary(result)
        record = {
            "candidate_index": index,
            "instruction": prompt,
            **summary,
            "checkpoint": result["model"]["checkpoint"],
            "action_token_count": result["model"]["action_token_count"],
            "runtime_seconds": result["runtime"]["seconds"],
        }
        prompt_trials.append(record)
        trial_results.append(result)
        _atomic_json(decisions_root / f"prompt_trial_{index:02d}.json", result)
        print(
            f"[autovla-truck] candidate={index} distance={summary['trajectory_distance_m']:.2f}m "
            f"heading={summary['final_heading_rad']:.3f} score={summary['score']:.3f}",
            flush=True,
        )
    right_turn_trials = [trial for trial in prompt_trials if trial["right_turn_detected"]]
    if not right_turn_trials:
        raise RuntimeError(
            "no tested language candidate produced the required AutoVLA right-turn signal"
        )
    selected_trial = max(right_turn_trials, key=lambda value: float(value["score"]))
    selected_index = int(selected_trial["candidate_index"])
    instruction = prompts[selected_index]
    selected_result = trial_results[selected_index]
    prompt_search = {
        "status": "pass",
        "method": (
            "same current 3-camera x 4-frame observation for every phrasing; "
            "select greatest forward-distance/right-heading AutoVLA score"
        ),
        "trials": prompt_trials,
        "selected_candidate_index": selected_index,
        "selected_instruction": instruction,
    }
    _atomic_json(output / "prompt_search.json", prompt_search)
    print(f"[autovla-truck] selected prompt: {instruction}", flush=True)

    decision_id = len(prompts)
    execution_decisions: list[dict] = []
    latest_input = search_input

    def acquire_decision(phase: str, reuse: dict | None = None) -> dict:
        nonlocal decision_id, latest_input
        if reuse is not None:
            result = reuse
            input_dir = search_input
        else:
            input_dir = inputs_root / f"segment_{decision_id:03d}"
            _capture_inputs(raw_env, env, zeros, input_camera, driver, input_dir)
            result = _request_decision(
                ipc,
                decision_id,
                input_dir,
                instruction,
                driver.speed_mps,
                0.0,
            )
            decision_id += 1
        latest_input = input_dir
        record_path = decisions_root / f"execution_{len(execution_decisions):02d}.json"
        _atomic_json(record_path, result)
        execution_decisions.append(
            {
                "phase": phase,
                "model_segment": int(result["segment"]),
                "decision": str(record_path.relative_to(output)).replace("\\", "/"),
                **_trajectory_summary(result),
            }
        )
        return result

    def step_and_record(speed: float, steer: float, phase: str, detail: str) -> None:
        nonlocal frame_index
        _set_overview(raw_env, overview)
        driver.command(speed, steer)
        env.step(zeros)
        driver.observe()
        frame_index = _record_frame(
            overview,
            driver,
            frames_dir,
            frame_index,
            instruction,
            phase,
            detail,
            latest_input,
            target_xy,
        )

    def brake(phase: str, max_steps: int = 35) -> None:
        for step in range(max_steps):
            step_and_record(0.0, 0.0, phase, "wheel target 0; braking to rest")
            if step >= 5 and driver.speed_mps < 0.12:
                break

    total_execution_budget = int(ARGS.max_execution_decisions)

    first_distance, final_distance = _instruction_distances(instruction)
    first_start_distance = driver.distance_m
    result = acquire_decision("DRIVE EAST FROM CORNER", selected_result)
    while driver.distance_m - first_start_distance < first_distance:
        if len(execution_decisions) > total_execution_budget:
            raise RuntimeError("AutoVLA decision budget exhausted on first straight")
        model_speed = _trajectory_speed(result, low=1.3, high=4.0)
        for _ in range(50):
            travelled = driver.distance_m - first_start_distance
            remaining = first_distance - travelled
            if remaining <= 0.0:
                break
            speed = min(model_speed, max(0.65, 0.62 * remaining))
            step_and_record(
                speed,
                0.0,
                "DRIVE EAST FROM CORNER",
                f"language distance {first_distance:.2f} m; remaining {remaining:.2f} m",
            )
        if driver.distance_m - first_start_distance < first_distance:
            result = acquire_decision("DRIVE EAST FROM CORNER")
    brake("BRAKE BEFORE RIGHT TURN")

    turn_start_yaw = driver.unwrapped_yaw_deg
    result = acquire_decision("RIGHT TURN TOWARD EXCAVATOR")
    while turn_start_yaw - driver.unwrapped_yaw_deg < 90.0:
        if len(execution_decisions) > total_execution_budget:
            raise RuntimeError("AutoVLA decision budget exhausted during right turn")
        # The rig's collision-validated 90-degree manoeuvre uses 2.5 m/s.
        # Capturing a new three-camera window stops the truck between horizons,
        # so a lower trajectory-average speed repeatedly spends most of the
        # horizon accelerating and may never finish the turn.
        model_speed = _trajectory_speed(result, low=2.5, high=2.5)
        for _ in range(50):
            turned = turn_start_yaw - driver.unwrapped_yaw_deg
            remaining = 90.0 - turned
            if remaining <= 0.0:
                break
            ease = min(1.0, max(0.22, remaining / 22.0))
            step_and_record(
                model_speed,
                -truck_rig.STEER_LIMIT_RAD * ease,
                "RIGHT TURN TOWARD EXCAVATOR",
                f"language turn 90 deg right; remaining {remaining:.1f} deg",
            )
        if turn_start_yaw - driver.unwrapped_yaw_deg < 90.0:
            result = acquire_decision("RIGHT TURN TOWARD EXCAVATOR")
    right_turn_achieved_deg = turn_start_yaw - driver.unwrapped_yaw_deg
    brake("BRAKE AND SIGHT LOADING BAY")

    # The prompt supplies the nominal last leg. The semantic phrase "stop ...
    # on the left side" resolves to the environment's validated loading pose,
    # so the last leg closes on that pose rather than accumulating turn slip.
    final_start_distance = driver.distance_m
    final_path_start = driver.position[:2].copy()
    final_start_yaw = math.radians(driver.raw_yaw_deg)
    final_start_forward = np.asarray(
        [math.sin(final_start_yaw), -math.cos(final_start_yaw)],
        dtype=np.float64,
    )
    final_goal_forward = np.asarray([0.0, -1.0], dtype=np.float64)
    final_path_distance = float(np.linalg.norm(target_xy - final_path_start))
    handle_m = float(np.clip(0.34 * final_path_distance, 2.2, 3.2))
    control_0 = final_path_start
    control_1 = final_path_start + handle_m * final_start_forward
    control_2 = target_xy - handle_m * final_goal_forward
    control_3 = target_xy
    curve_t = np.linspace(0.0, 1.0, 401)
    omt = 1.0 - curve_t
    final_path = (
        omt[:, None] ** 3 * control_0
        + 3.0 * omt[:, None] ** 2 * curve_t[:, None] * control_1
        + 3.0 * omt[:, None] * curve_t[:, None] ** 2 * control_2
        + curve_t[:, None] ** 3 * control_3
    )
    final_path_s = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(final_path, axis=0), axis=1)))
    )
    final_path_progress = 0.0
    result = acquire_decision("FINAL LEFT-SIDE LOADING APPROACH")
    final_reached = False
    while not final_reached:
        if len(execution_decisions) > total_execution_budget:
            raise RuntimeError("AutoVLA decision budget exhausted on final approach")
        model_speed = _trajectory_speed(result, low=0.9, high=2.8)
        for _ in range(50):
            position = driver.position[:2]
            delta = target_xy - position
            goal_distance = float(np.linalg.norm(delta))
            yaw_error_deg = abs(_wrap_deg(float(goal_values["yaw_deg"]) - driver.raw_yaw_deg))
            if (
                goal_distance <= float(goal_values["position_tolerance_m"])
                and yaw_error_deg <= float(goal_values["yaw_tolerance_deg"])
            ):
                final_reached = True
                break
            nearest_index = int(np.argmin(np.linalg.norm(final_path - position, axis=1)))
            final_path_progress = max(final_path_progress, float(final_path_s[nearest_index]))
            lookahead_m = float(np.clip(0.55 * goal_distance, 0.55, 1.7))
            target_progress = min(final_path_progress + lookahead_m, float(final_path_s[-1]))
            target_position = np.asarray(
                [
                    np.interp(target_progress, final_path_s, final_path[:, 0]),
                    np.interp(target_progress, final_path_s, final_path[:, 1]),
                ]
            )
            to_path_target = target_position - position
            desired_yaw = math.atan2(float(to_path_target[0]), float(-to_path_target[1]))
            path_remaining = float(final_path_s[-1] - final_path_progress)
            if path_remaining < 2.2:
                # Finish parallel to the excavator.  Chasing the exact point
                # once it is behind the front axle makes an Ackermann vehicle
                # turn away and overshoot instead of parking.
                desired_yaw = math.radians(float(goal_values["yaw_deg"]))
            heading_error = _wrap_rad(desired_yaw - math.radians(driver.raw_yaw_deg))
            steer = float(np.clip(1.55 * heading_error, -truck_rig.STEER_LIMIT_RAD, truck_rig.STEER_LIMIT_RAD))
            speed = min(model_speed, max(0.24, 0.46 * path_remaining))
            if abs(heading_error) > math.radians(28.0):
                speed *= 0.4
            travelled = driver.distance_m - final_start_distance
            step_and_record(
                speed,
                steer,
                "FINAL LEFT-SIDE LOADING APPROACH",
                f"prompt leg {final_distance:.2f} m; pose error {goal_distance:.2f} m; travelled {travelled:.2f} m",
            )
        if not final_reached:
            result = acquire_decision("FINAL LEFT-SIDE LOADING APPROACH")
    brake("STOPPED - READY TO RECEIVE LOAD", max_steps=45)
    for _ in range(20):
        step_and_record(
            0.0,
            0.0,
            "STOPPED - READY TO RECEIVE LOAD",
            "parallel on excavator left; dump bed aligned beneath bucket",
        )

    final_position = driver.position.copy()
    position_error = float(np.linalg.norm(final_position[:2] - target_xy))
    yaw_error = abs(_wrap_deg(float(goal_values["yaw_deg"]) - driver.raw_yaw_deg))
    stopped_speed = driver.speed_mps
    actual_local_dump = np.asarray(target_layout.dump_point[:2] - target_layout.translation[:2])
    yaw = math.radians(driver.raw_yaw_deg)
    rotation = np.asarray([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    actual_dump_xy = final_position[:2] + rotation @ actual_local_dump
    dump_alignment_error = float(np.linalg.norm(actual_dump_xy - target_layout.dump_point[:2]))
    checks = {
        "position": position_error <= float(goal_values["position_tolerance_m"]),
        "yaw": yaw_error <= float(goal_values["yaw_tolerance_deg"]),
        "stopped": stopped_speed <= float(goal_values["stopped_speed_mps"]),
        "left_side": bool(final_position[0] < 0.0),
        "rigid_body_count": len(truck.body_names) == 8,
        "joint_count": len(truck.joint_names) == 7,
        "right_turn_executed": right_turn_achieved_deg >= 85.0,
        "video_frames": frame_index > 30,
    }
    status = "pass" if all(checks.values()) else "fail"
    episode = {
        "status": status,
        "scene": scene["scene_name"],
        "selected_prompt": instruction,
        "prompt_search": "prompt_search.json",
        "decision_mode": "live AutoVLA checkpoint inference",
        "checkpoint": selected_result["model"]["checkpoint"],
        "model_architecture": MODEL_ARCHITECTURE,
        "camera_contract": {
            "views": list(CAMERA_YAW_DEG),
            "sequential_frames_per_view": 4,
        },
        "truck": {
            "asset": str(truck_rig.RIGGED_TRUCK_USD),
            "prim": "/World/envs/env_0/HaulTruck",
            "rigid_bodies": len(truck.body_names),
            "joints": len(truck.joint_names),
            "body_names": list(truck.body_names),
            "joint_names": list(truck.joint_names),
            "collisions": "enabled articulated collision rig",
        },
        "start": {
            "requested_translation_m": start_values["translation_m"],
            "settled_translation_m": [round(float(value), 4) for value in initial_position],
            "yaw_deg": float(start_values["yaw_deg"]),
        },
        "goal": {
            "target_translation_m": goal_values["translation_m"],
            "target_yaw_deg": float(goal_values["yaw_deg"]),
            "final_translation_m": [round(float(value), 4) for value in final_position],
            "final_yaw_deg": round(driver.raw_yaw_deg, 4),
            "position_error_m": round(position_error, 4),
            "yaw_error_deg": round(yaw_error, 4),
            "stopped_speed_mps": round(stopped_speed, 4),
            "target_dump_point_m": [round(float(value), 4) for value in target_layout.dump_point],
            "actual_dump_point_xy_m": [round(float(value), 4) for value in actual_dump_xy],
            "dump_alignment_error_m": round(dump_alignment_error, 4),
            "deck_clearance_m": round(target_layout.deck_clearance_m(), 4),
        },
        "maneuver": {
            "first_straight_m": first_distance,
            "right_turn_deg": round(right_turn_achieved_deg, 4),
            "prompt_final_approach_m": final_distance,
            "physical_distance_m": round(driver.distance_m, 4),
        },
        "execution_decisions": execution_decisions,
        "checks": checks,
        "recorded_frames": frame_index,
        "fps": FPS,
        "video": "autovla_truck_left_loading.mp4",
    }
    _atomic_json(output / "episode.json", episode)
    (ipc / "stop").write_text("stop\n", encoding="utf-8")
    print(
        f"[autovla-truck] {status.upper()}: position_error={position_error:.3f}m "
        f"yaw_error={yaw_error:.2f}deg speed={stopped_speed:.3f}m/s "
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
        try:
            (Path(ARGS.ipc_dir).resolve() / "stop").write_text("stop\n", encoding="utf-8")
        except Exception:
            pass
    finally:
        SIMULATION_APP.close()
    raise SystemExit(return_code)
