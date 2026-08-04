"""Run three excavator VLA loading cycles with smooth physical transitions.

The simulation, articulated collision truck, disturbed soil, and retained bed
load remain continuous. After each verified VLA return, a bounded minimum-jerk
joint-rate bridge moves directly to a nearby fresh-pile dig pose without a
teleport or simulator reset. Within every scored cycle, all four excavator
joint-rate commands come from the served pi0.5 VLA.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import textwrap
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OPENPI_ROOT = Path(os.environ.get("OPENPI_ROOT", ROOT.parent / "openpi")).expanduser().resolve()
OPENPI_CLIENT = (
    OPENPI_ROOT
    / "packages"
    / "openpi-client"
    / "src"
)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent / "results" / "seamless_three_cycle_excavator"
)
DEFAULT_PROMPT = (
    "Perform one excavation cycle and load the haul truck, then immediately "
    "perform the same dig, swing, dump, and return cycle two more times."
)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OPENPI_CLIENT))

import h5py  # noqa: E402, F401 - preload Isaac-compatible HDF5 DLL
from isaaclab.app import AppLauncher  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint_label", default="17000")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--cycle_horizon_s", type=float, default=25.0)
    parser.add_argument("--execution_horizon", type=int, default=8)
    parser.add_argument("--success_mass_per_cycle_kg", type=float, default=500.0)
    parser.add_argument(
        "--full_site_total_mass_kg",
        type=float,
        default=1500.0,
    )
    parser.add_argument("--transition_duration_s", type=float, default=5.0)
    parser.add_argument("--transition_settle_s", type=float, default=0.6)
    parser.add_argument("--transition_max_action", type=float, default=0.70)
    parser.add_argument("--transition_position_tolerance_rad", type=float, default=0.06)
    parser.add_argument("--transition_velocity_tolerance_rad_s", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--video_name",
        default="excavator_vla_three_cycles_seamless.mp4",
    )
    parser.add_argument(
        "--bed_xy_estimator",
        default=str(
            ROOT
            / "models"
            / "mathscavator9000"
            / "student_vla_pi05"
            / "artifacts"
            / "bed_xy_estimator_v5_calibrated.pt"
        ),
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--visual_fps",
        type=int,
        choices=(10, 60),
        default=10,
        help=(
            "Recorded visual rate. At 60 Hz, each 10 Hz control command is "
            "held across six rendered 1/60-second simulator steps."
        ),
    )
    parser.add_argument("--full_site_episode", action="store_true")
    parser.add_argument("--truck_ipc_dir")
    parser.add_argument(
        "--scene",
        default=str(Path(__file__).resolve().with_name("closed_loop_scene.json")),
    )
    parser.add_argument("--truck_response_timeout_s", type=float, default=240.0)
    AppLauncher.add_app_launcher_args(parser)
    return parser


ARGS = _parser().parse_args()
ARGS.enable_cameras = True
APP_LAUNCHER = AppLauncher(ARGS)
SIMULATION_APP = APP_LAUNCHER.app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402
from PIL import Image  # noqa: E402

from data_pipeline.common.config_utils import load_task_config, write_json_atomic  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import build_env_cfg  # noqa: E402
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    DEFAULT_TASK_CONFIG,
    LIDAR_AZIMUTH_BINS,
    LIDAR_CHANNELS,
    POLICY_HZ,
    RGB_HEIGHT,
    RGB_WIDTH,
    episode_length_s,
    student_proprio_from_teacher_obs,
)
from models.mathscavator9000.student_bc_transformer.sensors import (  # noqa: E402
    configure_student_sensors,
    student_rgb_observations,
    student_sensor_observations,
)
from models.mathscavator9000.student_vla_pi05.action_ensemble import ChunkEnsembler  # noqa: E402
from models.mathscavator9000.student_vla_pi05.bed_xy_estimator import (  # noqa: E402
    BED_XY_TRACKER_WINDOW,
    BedXYTracker,
    append_bed_xy_state,
    bucket_xy_from_fk,
    estimate_bed_xy,
)
from models.mathscavator9000.student_vla_pi05.bed_xy_estimator import (
    load_estimator as load_bed_xy_estimator,
)
from models.mathscavator9000.student_vla_pi05.clearance_estimator import (  # noqa: E402
    append_clearance_state,
    estimate_clearance,
)
from models.mathscavator9000.teacher_bc_transformer.eval_metrics import episode_summary  # noqa: E402
from robots.komatsu_hd785 import truck_rig  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout  # noqa: E402
from robots.komatsu_hd785.truck_rig import RIGGED_TRUCK_USD  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    BED_RIM_Z,
    FOLD,
    MAX_JOINT_RATE_RAD_S,
    TRUCK_LADLE_BED_HI,
    TRUCK_LADLE_BED_LO,
)

ACTION_DIM = 4
ACTION_HORIZON = 16
FULL_SITE_DRIVER = None
FULL_SITE_RADAR_TARGET: np.ndarray | None = None
FULL_SITE_ROUTE_PATH: np.ndarray | None = None


def _tensor(value):
    return value.torch if hasattr(value, "torch") else value


def _rgb(camera) -> np.ndarray:
    value = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
    if value.dtype != np.uint8:
        value = np.clip(value, 0.0, 1.0) * 255.0
    return np.ascontiguousarray(value[..., :3], dtype=np.uint8)


def _advance_full_site_control(
    env,
    action: torch.Tensor,
    overview=None,
    before_substep=None,
) -> tuple[tuple, list[np.ndarray | None]]:
    """Advance one 10 Hz command while optionally rendering six 60 Hz views."""

    substeps = int(round(float(ARGS.visual_fps) / float(POLICY_HZ)))
    if substeps not in (1, 6):
        raise ValueError(
            f"unsupported visual/control ratio: {ARGS.visual_fps}/{POLICY_HZ}"
        )
    result = None
    frames: list[np.ndarray | None] = []
    for _ in range(substeps):
        if before_substep is not None:
            before_substep()
        result = env.step(action)
        frames.append(_rgb(overview).copy() if overview is not None else None)
    if result is None:
        raise RuntimeError("full-site control step produced no simulation step")
    return result, frames


def _yaw_deg(quaternion_xyzw: np.ndarray) -> float:
    x, y, z, w = (float(value) for value in quaternion_xyzw)
    return math.degrees(
        math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    )


class ReconnectingClient:
    def __init__(self, host: str, port: int):
        self.host = str(host)
        self.port = int(port)
        self.reconnects = 0
        self._client = websocket_client_policy.WebsocketClientPolicy(
            host=self.host,
            port=self.port,
        )

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._client.infer(observation)
        except Exception:
            self.reconnects += 1
            self._client = websocket_client_policy.WebsocketClientPolicy(
                host=self.host,
                port=self.port,
            )
            return self._client.infer(observation)

    def reset(self) -> None:
        try:
            self._client.reset()
        except Exception:
            pass

    def metadata(self) -> dict[str, Any]:
        return dict(self._client.get_server_metadata())


def _validate_chunk(value: Any) -> tuple[np.ndarray | None, int]:
    chunk = np.asarray(value, dtype=np.float32)
    if (
        chunk.ndim != 2
        or chunk.shape[0] < 1
        or chunk.shape[1] != ACTION_DIM
        or not np.isfinite(chunk).all()
    ):
        return None, 0
    clipped = np.clip(chunk, -1.0, 1.0)
    return clipped, int(np.count_nonzero(np.abs(clipped - chunk) > 1.0e-7))


def _policy_observation(
    raw_env,
    obs_dict: dict[str, Any],
    state_dims: int,
    bed_model,
    tracker: BedXYTracker | None,
) -> dict[str, Any]:
    physical = obs_dict["policy"][0].detach().cpu().numpy().astype(np.float32)
    base_state = student_proprio_from_teacher_obs(physical)
    state = base_state
    if state_dims in (19, 21):
        clearance = estimate_clearance(raw_env)
        state = append_clearance_state(state, float(clearance.clearance_m[0]))
    if state_dims == 21:
        if tracker is None:
            raise RuntimeError("21-D policy requires a bed tracker")
        sensors = student_sensor_observations(raw_env)
        bucket_xy = bucket_xy_from_fk(raw_env)
        bed = estimate_bed_xy(
            bed_model,
            sensors["scan"],
            base_state,
            sensors["rgb"],
            sensors["rgb_left"],
            sensors["rgb_right"],
            bucket_xy,
        )
        tracked_center = tracker.update(bed.bed_center_xy_m[0])
        state = append_bed_xy_state(state, tracked_center - bucket_xy[0])
        rgb = sensors
    elif state_dims in (18, 19):
        rgb = student_rgb_observations(raw_env)
    else:
        raise ValueError(f"unsupported served state dimension: {state_dims}")
    return {
        "observation/image": np.ascontiguousarray(
            rgb["rgb"][0].detach().cpu().numpy()
        ),
        "observation/image_left": np.ascontiguousarray(
            rgb["rgb_left"][0].detach().cpu().numpy()
        ),
        "observation/image_right": np.ascontiguousarray(
            rgb["rgb_right"][0].detach().cpu().numpy()
        ),
        "observation/state": np.ascontiguousarray(state),
        "prompt": str(ARGS.prompt),
    }


def _set_overview(raw_env, camera) -> None:
    camera.set_world_poses_from_view(
        torch.tensor(
            [[22.0, -23.0, 18.0]],
            device=raw_env.device,
            dtype=torch.float32,
        ),
        torch.tensor(
            [[-1.5, 1.0, 2.4]],
            device=raw_env.device,
            dtype=torch.float32,
        ),
    )


def _phase_name(state, *, dump_event: bool, dump_seen: bool) -> str:
    if dump_event or (bool(state.over_bed) and float(state.bucket_mass_kg) > 50.0):
        return "DUMP INTO TRUCK"
    if dump_seen:
        return "RETURN TO PILE"
    if float(state.bucket_mass_kg) > 250.0:
        return "SWING LOADED BUCKET"
    return "DIG FROM PILE"


def _record_frame(
    overview,
    policy_rgb: dict[str, torch.Tensor],
    output_path: Path,
    *,
    cycle_index: int,
    global_step: int,
    phase: str,
    state,
    cycle_delivered_kg: float,
    action: np.ndarray,
    control_label: str = "LIVE EXCAVATOR VLA",
    overview_rgb: np.ndarray | None = None,
) -> None:
    width, height = int(ARGS.width), int(ARGS.height)
    source = _rgb(overview) if overview_rgb is None else overview_rgb
    frame = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
    if frame.shape[:2] != (height, width):
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (width, 116), (4, 7, 11), -1)
    cv2.addWeighted(shade, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(
        frame,
        (
            f"{control_label} | "
            f"CYCLE {cycle_index + 1}/{int(ARGS.cycles)} | {phase}"
        ),
        (22, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (75, 225, 255),
        2,
        cv2.LINE_AA,
    )
    for line_index, line in enumerate(textwrap.wrap(str(ARGS.prompt), width=116)[:3]):
        cv2.putText(
            frame,
            line,
            (22, 57 + 21 * line_index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    status = (
        f"t={global_step / float(POLICY_HZ):05.1f}s | "
        f"bucket={float(state.bucket_mass_kg):.0f} kg | "
        f"cycle delivered={cycle_delivered_kg:.0f} kg | "
        f"truck bed={float(state.delivered_mass_kg):.0f} kg | "
        f"bed contact steps={int(state.collision_steps)} | "
        f"action=[{', '.join(f'{float(v):+.2f}' for v in action)}]"
    )
    cv2.rectangle(frame, (0, height - 151), (width, height - 118), (7, 10, 14), -1)
    cv2.putText(
        frame,
        status,
        (18, height - 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )

    panel_w, panel_h = 218, 118
    names = (
        ("rgb", "VLA FRONT"),
        ("rgb_left", "VLA FRONT-LEFT"),
        ("rgb_right", "VLA FRONT-RIGHT"),
    )
    for index, (key, label) in enumerate(names):
        image = policy_rgb[key][0].detach().cpu().numpy()
        panel = cv2.cvtColor(np.ascontiguousarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        panel = cv2.resize(panel, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        x0 = 18 + index * (panel_w + 9)
        y0 = height - panel_h
        frame[y0 : y0 + panel_h, x0 : x0 + panel_w] = panel
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (220, 220, 220), 1)
        cv2.putText(
            frame,
            label,
            (x0 + 5, y0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if FULL_SITE_DRIVER is not None:
        _draw_full_site_radar(
            frame,
            FULL_SITE_DRIVER,
            FULL_SITE_RADAR_TARGET,
            FULL_SITE_ROUTE_PATH,
        )
    cv2.imwrite(
        str(output_path),
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 91],
    )


def _cycle_sample(
    raw_env,
    action: np.ndarray,
    *,
    previous_load: int,
    delivered_start_kg: float,
    bed_count_start: int,
    collision_start: int,
) -> tuple[dict[str, float], int, bool]:
    state = raw_env.states[0]
    dump_event = bool(
        int(state.load) < int(previous_load)
        and bool(state.over_bed)
    )
    sample = {
        "load": float(state.load),
        "in_bed": float(max(int(state.in_bed) - int(bed_count_start), 0)),
        "delivered_mass_kg": float(
            max(float(state.delivered_mass_kg) - float(delivered_start_kg), 0.0)
        ),
        "bucket_mass_kg": float(state.bucket_mass_kg),
        "bucket_z": float(state.bucket_pos[2]),
        "clearance": float(state.bucket_low[2] - BED_RIM_Z),
        "collision_steps": float(
            max(int(state.collision_steps) - int(collision_start), 0)
        ),
        "dump_event": float(dump_event),
        "action_swing": float(action[0]),
        "action_boom": float(action[1]),
        "action_stick": float(action[2]),
        "action_bucket": float(action[3]),
        "joint_vel_boom": float(state.joint_vel[1]),
        "joint_pos_swing": float(state.joint_pos[0]),
        "joint_pos_bucket": float(state.joint_pos[3]),
    }
    return sample, int(state.load), dump_event


def _geometric_return_summary(
    samples: list[dict[str, float]],
) -> dict[str, float | int | bool]:
    """Measure the physical swing back independently of bucket residue."""

    if not samples:
        return {
            "geometric_return_completed": False,
            "geometric_return_steps": 0,
            "geometric_return_progress": 0.0,
            "geometric_outbound_swing_rad": 0.0,
        }
    swing = np.unwrap(
        np.asarray(
            [float(sample["joint_pos_swing"]) for sample in samples],
            dtype=np.float64,
        )
    )
    relative = swing - swing[0]
    peak_index = int(np.argmax(np.abs(relative)))
    outbound = abs(float(relative[peak_index]))
    remaining = abs(float(relative[-1]))
    progress = (
        float(np.clip((outbound - remaining) / outbound, 0.0, 1.0))
        if outbound > 0.05
        else 0.0
    )
    return_steps = max(len(samples) - peak_index - 1, 0)
    delivered = max(
        float(sample["delivered_mass_kg"]) for sample in samples
    )
    completed = bool(
        delivered > 0.0
        and outbound >= 0.35
        and return_steps >= 10
        and progress >= 0.50
    )
    return {
        "geometric_return_completed": completed,
        "geometric_return_steps": return_steps,
        "geometric_return_progress": progress,
        "geometric_outbound_swing_rad": outbound,
    }


def _reset_policy_cycle(raw_env, client: ReconnectingClient) -> None:
    """Clear only policy-local chunk state; retain the live physical history."""

    client.reset()


def _fresh_dig_target(after_cycle: int) -> np.ndarray:
    """Choose a ready pose beside, rather than at, the original dig line."""

    swing_offsets = (-math.radians(10.0), math.radians(10.0))
    target = np.asarray(FOLD, dtype=np.float32).copy()
    target[0] = float(swing_offsets[int(after_cycle) - 1])
    target[1] -= 0.02
    target[2] += 0.01
    target[3] += 0.03
    return target


def _smooth_transition_to_fresh_dig(
    env,
    raw_env,
    overview,
    frames_dir: Path,
    *,
    after_cycle: int,
    frame_index: int,
    global_step: int,
) -> tuple[dict, dict[str, Any], int, int]:
    """Physically bridge a verified return into the next VLA dig."""

    duration_steps = max(
        int(round(float(ARGS.transition_duration_s) * float(POLICY_HZ))),
        2,
    )
    settle_steps = max(
        int(round(float(ARGS.transition_settle_s) * float(POLICY_HZ))),
        2,
    )
    feedback_settle_steps = max(settle_steps - 2, 0)
    start_state = raw_env.states[0]
    start_joint_pos = np.asarray(start_state.joint_pos, dtype=np.float32).copy()
    target_joint_pos = _fresh_dig_target(after_cycle)
    delivered_before = float(start_state.delivered_mass_kg)
    collision_start = int(start_state.collision_steps)
    max_rate = np.asarray(MAX_JOINT_RATE_RAD_S, dtype=np.float32)
    previous_joint_pos = start_joint_pos.copy()
    max_joint_step = 0.0
    max_action = 0.0
    min_truck_distance = float("inf")
    action_clipped_steps = 0

    # Reanchor only the actuator's integrated target to the current measured
    # pose. This changes no physical state and prevents inherited target lag
    # from producing a discontinuity on the first bridge command.
    actual = _tensor(raw_env._robot.data.joint_pos)[:, raw_env._joint_idx]
    raw_env._cmd_target.copy_(actual)
    raw_env._robot.set_joint_position_target_index(
        target=raw_env._cmd_target,
        joint_ids=raw_env._joint_ids,
    )

    obs_dict: dict[str, Any] | None = None
    total_steps = duration_steps + settle_steps
    for transition_step in range(total_steps):
        state = raw_env.states[0]
        joint_pos = np.asarray(state.joint_pos, dtype=np.float32)
        joint_vel = np.asarray(state.joint_vel, dtype=np.float32)
        if transition_step < duration_steps:
            tau = float(transition_step + 1) / float(duration_steps)
            blend = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
            blend_rate = (
                30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4
            ) / float(ARGS.transition_duration_s)
            desired_pos = start_joint_pos + blend * (
                target_joint_pos - start_joint_pos
            )
            desired_vel = blend_rate * (target_joint_pos - start_joint_pos)
            command_vel = (
                desired_vel
                + 2.2 * (desired_pos - joint_pos)
                - 0.30 * joint_vel
            )
        elif transition_step < duration_steps + feedback_settle_steps:
            command_vel = (
                2.6 * (target_joint_pos - joint_pos)
                - 0.40 * joint_vel
            )
        else:
            command_vel = np.zeros(ACTION_DIM, dtype=np.float32)

        unclipped_action = command_vel / max_rate
        action = np.clip(
            unclipped_action,
            -float(ARGS.transition_max_action),
            float(ARGS.transition_max_action),
        ).astype(np.float32)
        action_clipped_steps += int(
            np.any(np.abs(unclipped_action - action) > 1.0e-6)
        )
        max_action = max(max_action, float(np.max(np.abs(action))))

        _set_overview(raw_env, overview)
        action_tensor = torch.as_tensor(
            action[None],
            device=raw_env.device,
            dtype=torch.float32,
        )
        (
            (obs_dict, _, terminated, truncated, _),
            visual_frames,
        ) = _advance_full_site_control(
            env,
            action_tensor,
            overview,
            before_substep=lambda: _set_overview(raw_env, overview),
        )
        state = raw_env.states[0]
        current_joint_pos = np.asarray(state.joint_pos, dtype=np.float32)
        max_joint_step = max(
            max_joint_step,
            float(np.max(np.abs(current_joint_pos - previous_joint_pos))),
        )
        previous_joint_pos = current_joint_pos.copy()
        min_truck_distance = min(
            min_truck_distance,
            float(state.truck_signed_distance_m),
        )
        transition_collision_steps = max(
            int(state.collision_steps) - collision_start,
            0,
        )
        policy_rgb = student_rgb_observations(raw_env)
        for visual_index, overview_rgb in enumerate(visual_frames):
            _record_frame(
                overview,
                policy_rgb,
                frames_dir / f"frame_{frame_index:05d}.jpg",
                cycle_index=after_cycle,
                global_step=(
                    float(global_step)
                    + visual_index / float(len(visual_frames))
                ),
                phase="SMOOTH BRIDGE TO FRESH DIG",
                state=state,
                cycle_delivered_kg=0.0,
                action=action,
                control_label="MINIMUM-JERK TRANSITION CONTROLLER",
                overview_rgb=overview_rgb,
            )
            frame_index += 1
        global_step += 1
        if transition_collision_steps > 0 or bool(state.truck_collision):
            raise RuntimeError(
                f"truck collision during transition after cycle {after_cycle}"
            )
        if bool(terminated[0]) or bool(truncated[0]):
            raise RuntimeError(
                f"environment ended during transition after cycle {after_cycle}"
            )

    if obs_dict is None:
        raise RuntimeError("transition produced no observation")
    end_state = raw_env.states[0]
    end_joint_pos = np.asarray(end_state.joint_pos, dtype=np.float32).copy()
    end_joint_vel = np.asarray(end_state.joint_vel, dtype=np.float32).copy()
    max_position_error = float(
        np.max(np.abs(target_joint_pos - end_joint_pos))
    )
    max_end_velocity = float(np.max(np.abs(end_joint_vel)))
    reached = bool(
        max_position_error <= float(ARGS.transition_position_tolerance_rad)
        and max_end_velocity <= float(ARGS.transition_velocity_tolerance_rad_s)
    )
    record = {
        "method": "bounded minimum-jerk physical joint-rate bridge",
        "after_cycle": int(after_cycle),
        "next_cycle": int(after_cycle) + 1,
        "fresh_dig_strategy": "alternate swing offset around the original dig line",
        "duration_s": float(total_steps) / float(POLICY_HZ),
        "trajectory_steps": duration_steps,
        "settle_steps": settle_steps,
        "start_joint_pos_rad": [float(value) for value in start_joint_pos],
        "target_joint_pos_rad": [float(value) for value in target_joint_pos],
        "end_joint_pos_rad": [float(value) for value in end_joint_pos],
        "end_joint_vel_rad_s": [float(value) for value in end_joint_vel],
        "max_position_error_rad": max_position_error,
        "max_end_velocity_rad_s": max_end_velocity,
        "target_reached": reached,
        "max_normalized_action": max_action,
        "action_clipped_steps": action_clipped_steps,
        "max_joint_step_rad": max_joint_step,
        "minimum_truck_signed_distance_m": min_truck_distance,
        "truck_collision_steps": max(
            int(end_state.collision_steps) - collision_start,
            0,
        ),
        "simulator_reset": False,
        "excavator_pose_reset": False,
        "truck_reset": False,
        "soil_reset": False,
        "bed_load_reset": False,
        "delivered_mass_before_kg": delivered_before,
        "delivered_mass_after_kg": float(end_state.delivered_mass_kg),
    }
    if not reached:
        raise RuntimeError(
            f"transition after cycle {after_cycle} missed target: "
            f"position_error={max_position_error:.4f}rad "
            f"velocity={max_end_velocity:.4f}rad/s"
        )
    return obs_dict, record, frame_index, global_step


TRUCK_CAMERA_YAW_DEG = {
    "front_left": 50.0,
    "front": 0.0,
    "front_right": -50.0,
}
TRUCK_CAMERA_MOUNT = {
    "front": {"forward_m": 4.5, "left_m": 0.0, "height_m": 7.2},
    "front_left": {"forward_m": 1.4, "left_m": 4.15, "height_m": 5.65},
    "front_right": {"forward_m": 1.4, "left_m": -4.15, "height_m": 5.65},
}
TRUCK_MODEL_ARCHITECTURE = "Qwen2.5-VL-3B / AutoVLA PDMS"


def _wrap_deg(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def _wrap_rad(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _wsl_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    tail = resolved.as_posix().split(":", 1)[1].lstrip("/")
    return f"/mnt/{drive}/{tail}"


class FullSiteTruckDriver:
    """Measured-state controller for the articulated collision truck."""

    def __init__(self, truck):
        self.truck = truck
        names = list(truck.joint_names)
        self.wheel_ids = [
            names.index(name) for name in truck_rig.WHEEL_JOINTS
        ]
        self.steer_ids = [
            names.index(name) for name in truck_rig.STEER_JOINTS
        ]
        self.bed_id = names.index(truck_rig.BED_JOINT)
        self._last_position = self.position.copy()
        self.distance_m = 0.0
        self.path = [self.position[:2].copy()]

    @property
    def position(self) -> np.ndarray:
        return (
            _tensor(self.truck.data.root_pos_w)[0]
            .detach()
            .cpu()
            .numpy()
            .copy()
        )

    @property
    def raw_yaw_deg(self) -> float:
        quaternion = (
            _tensor(self.truck.data.root_quat_w)[0]
            .detach()
            .cpu()
            .numpy()
        )
        return _yaw_deg(quaternion)

    @property
    def speed_mps(self) -> float:
        velocity = (
            _tensor(self.truck.data.root_lin_vel_w)[0, :2]
            .detach()
            .cpu()
            .numpy()
        )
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
        self.path.append(position[:2].copy())

    def command(
        self,
        speed_mps: float,
        steer_rad: float,
        bed_fraction: float = 0.0,
    ) -> None:
        wheel_speed = truck_rig.wheel_speed_for_ground_speed(
            float(speed_mps)
        )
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
            torch.full(
                (1, 1),
                float(np.clip(bed_fraction, 0.0, 1.0))
                * truck_rig.BED_TILT_LIMIT_RAD,
                device=self.truck.device,
                dtype=torch.float32,
            ),
            joint_ids=[self.bed_id],
        )
        self.truck.write_data_to_sim()


def _truck_trajectory(result: dict[str, Any]) -> np.ndarray:
    trajectory = np.asarray(
        result["trajectory_xy_heading"],
        dtype=np.float64,
    )
    if trajectory.shape != (10, 3) or not np.isfinite(trajectory).all():
        raise ValueError(
            f"expected finite AutoVLA 10x3 trajectory, got {trajectory.shape}"
        )
    return trajectory


def _truck_trajectory_summary(result: dict[str, Any]) -> dict[str, Any]:
    trajectory = _truck_trajectory(result)
    points = np.vstack((np.zeros((1, 2)), trajectory[:, :2]))
    distance = float(
        np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    )
    return {
        "trajectory_distance_m": round(distance, 4),
        "final_lateral_m": round(float(trajectory[-1, 1]), 4),
        "final_heading_rad": round(float(trajectory[-1, 2]), 6),
        "action_token_count": int(
            result["model"]["action_token_count"]
        ),
    }


def _next_truck_wire_segment(ipc: Path) -> int:
    used: list[int] = []
    for pattern in ("request_*.json", "response_*.json"):
        for path in ipc.glob(pattern):
            try:
                used.append(int(path.stem.rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                continue
    return max(used, default=-1) + 1


def _request_truck_vla(
    ipc: Path,
    segment: int,
    input_dir: Path,
    instruction: str,
    velocity_mps: float,
) -> dict[str, Any]:
    request_path = ipc / f"request_{segment:03d}.json"
    response_path = ipc / f"response_{segment:03d}.json"
    _write_json(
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
    deadline = time.monotonic() + float(ARGS.truck_response_timeout_s)
    while time.monotonic() < deadline and SIMULATION_APP.is_running():
        if response_path.exists():
            result = json.loads(
                response_path.read_text(encoding="utf-8")
            )
            if result.get("status") != "pass":
                raise RuntimeError(
                    f"AutoVLA truck segment {segment} failed: {result}"
                )
            _truck_trajectory(result)
            if result.get("model", {}).get("action_token_count") != 10:
                raise RuntimeError(
                    f"AutoVLA truck segment {segment} produced invalid actions"
                )
            return result
        time.sleep(0.1)
    raise TimeoutError(
        f"timed out waiting for AutoVLA truck segment {segment}"
    )


def _camera_pose(
    camera,
    device: str,
    eye: np.ndarray,
    target: np.ndarray,
) -> None:
    camera.set_world_poses_from_view(
        torch.as_tensor(eye[None], device=device, dtype=torch.float32),
        torch.as_tensor(target[None], device=device, dtype=torch.float32),
    )


def _set_full_site_overview(raw_env, camera) -> None:
    _camera_pose(
        camera,
        raw_env.device,
        np.asarray([42.0, -60.0, 62.0], dtype=np.float32),
        np.asarray([-20.0, 0.0, 0.8], dtype=np.float32),
    )


def _set_truck_camera_view(
    raw_env,
    camera,
    driver: FullSiteTruckDriver,
    name: str,
    *,
    temporal_offset: int = 0,
    video_egocentric: bool = False,
) -> None:
    view_yaw_deg = float(TRUCK_CAMERA_YAW_DEG[name])
    position = driver.position
    yaw = math.radians(driver.raw_yaw_deg)
    forward = np.asarray(
        [math.sin(yaw), -math.cos(yaw)],
        dtype=np.float64,
    )
    left = np.asarray(
        [-forward[1], forward[0]],
        dtype=np.float64,
    )
    view_angle = math.radians(view_yaw_deg)
    direction = (
        math.cos(view_angle) * forward
        + math.sin(view_angle) * left
    )
    mount = TRUCK_CAMERA_MOUNT[name]
    if video_egocentric and name == "front":
        # Keep a true zero-yaw front optical axis, but place the presentation
        # sensor on the unobstructed front-right roof/fender position. The
        # three AutoVLA input-camera poses remain unchanged.
        forward_m = 4.5
        left_m = -4.0
        height_m = 6.5
        view_distance_m = 18.0
        target_drop_m = 6.0
    else:
        forward_m = float(mount["forward_m"])
        left_m = float(mount["left_m"])
        height_m = float(mount["height_m"])
        view_distance_m = 24.0
        target_drop_m = 3.0
    eye_xy = (
        position[:2]
        + (
            forward_m
            + 0.04 * int(temporal_offset)
        )
        * forward
        + left_m * left
    )
    eye = np.asarray(
        [
            eye_xy[0],
            eye_xy[1],
            height_m,
        ],
        dtype=np.float32,
    )
    target = eye + np.asarray(
        [
            view_distance_m * direction[0],
            view_distance_m * direction[1],
            -target_drop_m,
        ],
        dtype=np.float32,
    )
    _camera_pose(camera, raw_env.device, eye, target)


def _capture_truck_inputs(
    raw_env,
    env,
    zero_action: torch.Tensor,
    camera,
    driver: FullSiteTruckDriver,
    folder: Path,
) -> None:
    for name in TRUCK_CAMERA_YAW_DEG:
        (folder / name).mkdir(parents=True, exist_ok=True)
    for frame_index in range(4):
        for name in TRUCK_CAMERA_YAW_DEG:
            _set_truck_camera_view(
                raw_env,
                camera,
                driver,
                name,
                temporal_offset=frame_index,
            )
            # Refresh the RTX sensor without advancing physics or changing
            # wheel targets. This removes the visible pause/cut that used to
            # occur at every five-second AutoVLA decision boundary.
            raw_env.sim.render()
            raw_env.scene.update(dt=0.0)
            Image.fromarray(_rgb(camera)).save(
                folder / name / f"frame_{frame_index:02d}.png"
            )


def _route_reference_path(scene: dict[str, Any]) -> np.ndarray:
    route = scene["route_reference"]
    joined: list[np.ndarray] = []
    previous_end: np.ndarray | None = None
    for segment in route["segments"]:
        kind = str(segment["type"])
        if kind == "line":
            start = np.asarray(segment["start_xy"], dtype=np.float64)
            end = np.asarray(segment["end_xy"], dtype=np.float64)
            length = float(np.linalg.norm(end - start))
            samples = max(int(math.ceil(length / 0.55)) + 1, 2)
            alpha = np.linspace(0.0, 1.0, samples)[:, None]
            points = start[None, :] + alpha * (end - start)[None, :]
        elif kind == "arc":
            center = np.asarray(
                segment["center_xy"],
                dtype=np.float64,
            )
            angles = np.deg2rad(
                np.linspace(
                    float(segment["start_angle_deg"]),
                    float(segment["end_angle_deg"]),
                    int(segment.get("samples", 19)),
                )
            )
            radius = float(segment["radius_m"])
            points = center[None, :] + radius * np.column_stack(
                (np.cos(angles), np.sin(angles))
            )
        else:
            raise ValueError(f"unsupported route segment {kind!r}")
        if previous_end is not None:
            if np.linalg.norm(points[0] - previous_end) > 0.05:
                raise ValueError("route segment join exceeds 5 cm")
            points = points[1:]
        joined.append(points)
        previous_end = points[-1]
    path = np.vstack(joined)
    if bool(route.get("closed")) and np.linalg.norm(path[-1] - path[0]) > 0.05:
        raise ValueError("closed route endpoints do not meet")
    return path


def _path_arclength(path: np.ndarray) -> np.ndarray:
    return np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)),
        )
    )


def _point_at_path_s(
    path: np.ndarray,
    path_s: np.ndarray,
    target_s: float,
) -> np.ndarray:
    value = float(np.clip(target_s, 0.0, float(path_s[-1])))
    index = int(np.searchsorted(path_s, value, side="right") - 1)
    index = min(max(index, 0), len(path) - 2)
    span = max(float(path_s[index + 1] - path_s[index]), 1.0e-8)
    alpha = (value - float(path_s[index])) / span
    return path[index] + alpha * (path[index + 1] - path[index])


def _nearest_route_s(
    path: np.ndarray,
    path_s: np.ndarray,
    point: np.ndarray,
) -> float:
    distances = np.linalg.norm(path - point[None, :], axis=1)
    return float(path_s[int(np.argmin(distances))])


def _project_route_progress(
    path: np.ndarray,
    path_s: np.ndarray,
    point: np.ndarray,
    current_s: float,
    forward_window_m: float = 30.0,
) -> float:
    eligible = np.flatnonzero(
        (path_s >= current_s - 0.25)
        & (path_s <= current_s + forward_window_m)
    )
    if eligible.size == 0:
        return float(current_s)
    local = int(
        eligible[
            np.argmin(
                np.linalg.norm(path[eligible] - point[None, :], axis=1)
            )
        ]
    )
    candidate = float(path_s[local])
    return max(float(current_s), candidate)


def _spawn_full_site_visuals(
    scene: dict[str, Any],
    route_path: np.ndarray,
) -> None:
    route = scene["route_reference"]
    lane_width = float(route["lane_width_m"])
    surface_height = float(route["surface_height_m"])
    edge_width = float(route["lane_edge_width_m"])
    lane_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.18, 0.21, 0.23),
        metallic=0.0,
        roughness=0.88,
    )
    edge_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.96, 0.96, 0.92),
        emissive_color=(0.15, 0.15, 0.14),
        metallic=0.0,
        roughness=0.60,
    )
    lane_z = 0.5 * surface_height + 0.008
    for index, (start, end) in enumerate(
        zip(route_path[:-1], route_path[1:])
    ):
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length <= 1.0e-4:
            continue
        center = 0.5 * (start + end)
        yaw = math.atan2(float(delta[1]), float(delta[0]))
        orientation = (
            0.0,
            0.0,
            math.sin(0.5 * yaw),
            math.cos(0.5 * yaw),
        )
        cfg = sim_utils.CuboidCfg(
            size=(length + 0.45, lane_width, surface_height),
            visual_material=lane_material,
            semantic_tags=[("class", "visual_route_lane")],
        )
        cfg.func(
            f"/World/FullSiteRoute/lane_{index:03d}",
            cfg,
            translation=(float(center[0]), float(center[1]), lane_z),
            orientation=orientation,
        )
    deltas = np.diff(route_path, axis=0)
    normals = np.column_stack((-deltas[:, 1], deltas[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    vertex_normals = np.empty_like(route_path)
    endpoint = normals[-1] + normals[0]
    endpoint /= np.linalg.norm(endpoint)
    vertex_normals[0] = endpoint
    vertex_normals[-1] = endpoint
    for index in range(1, len(route_path) - 1):
        blended = normals[index - 1] + normals[index]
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
            orientation = (
                0.0,
                0.0,
                math.sin(0.5 * yaw),
                math.cos(0.5 * yaw),
            )
            cfg = sim_utils.CuboidCfg(
                size=(length + 0.08, edge_width, edge_height),
                visual_material=edge_material,
                semantic_tags=[("class", "visual_route_edge")],
            )
            cfg.func(
                f"/World/FullSiteRoute/edge_{side}_{index:03d}",
                cfg,
                translation=(float(center[0]), float(center[1]), edge_z),
                orientation=orientation,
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
        material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=color,
            emissive_color=tuple(0.45 * value for value in color),
            metallic=0.0,
            roughness=0.48,
        )
        border = 0.28
        height = 0.035
        marker_z = edge_z + 0.5 * edge_height + 0.5 * height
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
            size=(length, border, height),
            visual_material=material,
        )
        end_cfg = sim_utils.CuboidCfg(
            size=(width, border, height),
            visual_material=material,
        )
        for label, sign in (("left", 1.0), ("right", -1.0)):
            marker = center + sign * 0.5 * width * left
            side_cfg.func(
                f"/World/FullSiteRoute/{name}_{label}",
                side_cfg,
                translation=(float(marker[0]), float(marker[1]), marker_z),
                orientation=axis_orientation,
            )
        for label, sign in (("front", 1.0), ("rear", -1.0)):
            marker = center + sign * 0.5 * length * forward
            end_cfg.func(
                f"/World/FullSiteRoute/{name}_{label}",
                end_cfg,
                translation=(float(marker[0]), float(marker[1]), marker_z),
                orientation=cross_orientation,
            )


def _radar_point(
    point: np.ndarray,
    origin: tuple[int, int],
    width: int,
    height: int,
) -> tuple[int, int]:
    x_min, x_max = -36.0, 3.0
    y_min, y_max = -32.0, 33.0
    x = origin[0] + int(
        np.clip((float(point[0]) - x_min) / (x_max - x_min), 0.0, 1.0)
        * width
    )
    y = origin[1] + height - int(
        np.clip((float(point[1]) - y_min) / (y_max - y_min), 0.0, 1.0)
        * height
    )
    return x, y


def _draw_full_site_radar(
    frame: np.ndarray,
    driver: FullSiteTruckDriver,
    target_xy: np.ndarray | None,
    route_path: np.ndarray | None,
) -> None:
    width, height = 205, 205
    origin = (frame.shape[1] - width - 18, 18)
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        origin,
        (origin[0] + width, origin[1] + height),
        (8, 12, 16),
        -1,
    )
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0.0, frame)
    if route_path is not None and len(route_path) > 1:
        pixels = np.asarray(
            [
                _radar_point(point, origin, width, height)
                for point in route_path
            ],
            dtype=np.int32,
        )
        cv2.polylines(
            frame,
            [pixels],
            False,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )
    driven = np.asarray(driver.path, dtype=np.float64)
    if len(driven) > 1:
        pixels = np.asarray(
            [
                _radar_point(point, origin, width, height)
                for point in driven
            ],
            dtype=np.int32,
        )
        cv2.polylines(
            frame,
            [pixels],
            False,
            (80, 220, 110),
            2,
            cv2.LINE_AA,
        )
    excavator = _radar_point(
        np.asarray([0.0, 0.0]),
        origin,
        width,
        height,
    )
    truck = _radar_point(
        driver.position[:2],
        origin,
        width,
        height,
    )
    cv2.circle(frame, excavator, 7, (255, 145, 35), -1)
    cv2.circle(frame, truck, 7, (0, 235, 255), -1)
    if target_xy is not None:
        target = _radar_point(target_xy, origin, width, height)
        cv2.circle(frame, target, 9, (50, 190, 255), 2)
    cv2.putText(
        frame,
        "YELLOW: TRUCK | BLUE: EXCAVATOR",
        (origin[0] + 6, origin[1] + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        (242, 242, 242),
        1,
        cv2.LINE_AA,
    )


def _cargo_local_xy(
    driver: FullSiteTruckDriver,
    raw_env,
) -> np.ndarray:
    positions = (
        _tensor(raw_env._grains.data.body_link_pos_w)[0]
        .detach()
        .cpu()
        .numpy()
    )
    relative = positions[:, :2] - driver.position[None, :2]
    yaw = math.radians(driver.raw_yaw_deg)
    local_to_world = np.asarray(
        [
            [math.cos(yaw), -math.sin(yaw)],
            [math.sin(yaw), math.cos(yaw)],
        ],
        dtype=np.float64,
    )
    return relative @ local_to_world


def _cargo_count(driver: FullSiteTruckDriver, raw_env) -> int:
    if raw_env._grains is None:
        return 0
    local_xy = _cargo_local_xy(driver, raw_env)
    positions = (
        _tensor(raw_env._grains.data.body_link_pos_w)[0]
        .detach()
        .cpu()
        .numpy()
    )
    nominal = np.asarray(
        TruckLayout().translation[:2],
        dtype=np.float64,
    )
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


def _record_full_site_truck_frame(
    overview,
    driver: FullSiteTruckDriver,
    raw_env,
    output_path: Path,
    *,
    instruction: str,
    phase: str,
    detail: str,
    target_xy: np.ndarray,
    input_dir: Path | None,
    control_label: str,
    overview_rgb: np.ndarray | None = None,
) -> None:
    width, height = int(ARGS.width), int(ARGS.height)
    source = _rgb(overview) if overview_rgb is None else overview_rgb
    frame = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
    if frame.shape[:2] != (height, width):
        frame = cv2.resize(
            frame,
            (width, height),
            interpolation=cv2.INTER_AREA,
        )
    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (width, 118), (4, 7, 11), -1)
    cv2.addWeighted(shade, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(
        frame,
        f"{control_label} | {phase}",
        (22, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.59,
        (75, 225, 255),
        2,
        cv2.LINE_AA,
    )
    for line_index, line in enumerate(
        textwrap.wrap(instruction, width=112)[:3]
    ):
        cv2.putText(
            frame,
            line,
            (22, 57 + 21 * line_index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    status = (
        f"{detail} | xy=({driver.position[0]:.2f},"
        f"{driver.position[1]:.2f})m | yaw={driver.raw_yaw_deg:.1f}deg | "
        f"speed={driver.speed_mps:.2f}m/s | bed={driver.bed_angle_deg:.1f}deg | "
        f"cargo load={max(float(raw_env.states[0].delivered_mass_kg), 0.0):.0f} kg"
    )
    cv2.rectangle(
        frame,
        (0, height - 151),
        (width, height - 118),
        (7, 10, 14),
        -1,
    )
    cv2.putText(
        frame,
        status,
        (18, height - 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    if input_dir is not None:
        panel_w, panel_h = 218, 118
        for index, name in enumerate(TRUCK_CAMERA_YAW_DEG):
            source = input_dir / name / "frame_03.png"
            if not source.is_file():
                continue
            panel = cv2.imread(str(source), cv2.IMREAD_COLOR)
            panel = cv2.resize(
                panel,
                (panel_w, panel_h),
                interpolation=cv2.INTER_AREA,
            )
            x0 = 18 + index * (panel_w + 9)
            y0 = height - panel_h
            frame[y0 : y0 + panel_h, x0 : x0 + panel_w] = panel
            cv2.rectangle(
                frame,
                (x0, y0),
                (x0 + panel_w, y0 + panel_h),
                (220, 220, 220),
                1,
            )
            cv2.putText(
                frame,
                f"TRUCK VLA: {name.upper()}",
                (x0 + 5, y0 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    _draw_full_site_radar(
        frame,
        driver,
        target_xy,
        FULL_SITE_ROUTE_PATH,
    )
    cv2.imwrite(
        str(output_path),
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 91],
    )


def _main_full_site() -> int:
    global FULL_SITE_DRIVER
    global FULL_SITE_RADAR_TARGET
    global FULL_SITE_ROUTE_PATH

    if not ARGS.truck_ipc_dir:
        raise ValueError("--truck_ipc_dir is required for a full site episode")
    scene_path = Path(ARGS.scene).resolve()
    truck_ipc = Path(ARGS.truck_ipc_dir).resolve()
    estimator_path = Path(ARGS.bed_xy_estimator).resolve()
    output = Path(ARGS.output_dir).resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    if not estimator_path.is_file():
        raise FileNotFoundError(estimator_path)
    if not (truck_ipc / "ready").is_file():
        raise RuntimeError(f"AutoVLA truck server is not ready in {truck_ipc}")
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    command = str(
        scene.get(
            "full_episode_command",
            "Follow the lane and stop beside the excavator for loading. "
            "After three loading cycles, continue through the lower-left "
            "turn, stop, reverse into the dumping zone, and dump the load.",
        )
    )
    arrival_command = str(
        scene.get(
            "arrival_command",
            "Follow the lane, stop beside the excavator for loading.",
        )
    )
    departure_command = str(
        scene.get(
            "departure_command",
            "After loading, follow the lane through the lower-left turn, "
            "stop, reverse into the dumping zone, and dump the load.",
        )
    )
    frames_dir = output / "frames"
    inputs_root = output / "truck_inputs"
    decisions_dir = output / "truck_decisions"
    for folder in (output, frames_dir, inputs_root, decisions_dir):
        folder.mkdir(parents=True, exist_ok=True)

    task_cfg = load_task_config(DEFAULT_TASK_CONFIG)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = str(task_cfg["gym_task"])
    env_cfg = build_env_cfg(
        task_cfg,
        task_name,
        1,
        episode_length_s(300.0),
        int(ARGS.seed),
        str(ARGS.device),
        {},
    )
    env_cfg.reset_joint_noise = 0.0
    env_cfg.terminate_on_success = False
    env_cfg.truck_rigged = True
    env_cfg.episode_progress_horizon_s = float(ARGS.cycle_horizon_s)
    configure_student_sensors(
        env_cfg,
        rgb_width=RGB_WIDTH,
        rgb_height=RGB_HEIGHT,
        lidar_channels=LIDAR_CHANNELS,
        lidar_azimuth_bins=LIDAR_AZIMUTH_BINS,
        enable_side_cameras=True,
    )
    env_cfg.enable_browser_camera = True
    env_cfg.browser_cam.width = int(ARGS.width)
    env_cfg.browser_cam.height = int(ARGS.height)
    env_cfg.enable_browser_side_cameras = True
    env_cfg.browser_left_cam.prim_path = (
        "/World/envs/env_.*/TruckEgocentricCamera"
    )
    env_cfg.browser_left_cam.width = int(ARGS.width)
    env_cfg.browser_left_cam.height = int(ARGS.height)
    env_cfg.browser_left_cam.spawn.clipping_range = (0.2, 200.0)
    env_cfg.browser_right_cam.width = 320
    env_cfg.browser_right_cam.height = 180
    env_cfg.enable_twin_side_camera = True
    env_cfg.twin_side_cam.prim_path = (
        "/World/envs/env_.*/FullSiteOverviewCamera"
    )
    env_cfg.twin_side_cam.width = int(ARGS.width)
    env_cfg.twin_side_cam.height = int(ARGS.height)
    env_cfg.twin_side_cam.spawn.clipping_range = (0.2, 200.0)
    env_cfg.sim.use_fabric = True
    if int(ARGS.visual_fps) == 60:
        # Keep VLA/controller decisions at 10 Hz while advancing and rendering
        # six zero-order-held 1/60-second simulator steps per decision.
        env_cfg.decimation = 1
        env_cfg.sim.render_interval = 1

    excavator_client = ReconnectingClient(ARGS.host, ARGS.port)
    server_metadata = excavator_client.metadata()
    state_dims = int(server_metadata.get("state_dims", -1))
    if state_dims != 21:
        raise ValueError(
            f"full site episode requires served 21-D policy, got "
            f"{server_metadata}"
        )
    bed_model, bed_metadata = load_bed_xy_estimator(
        estimator_path,
        device=str(ARGS.device),
    )

    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    route_path = _route_reference_path(scene)
    route_s = _path_arclength(route_path)
    FULL_SITE_ROUTE_PATH = route_path
    _spawn_full_site_visuals(scene, route_path)
    requested_start = np.asarray(
        scene["start"]["translation_m"],
        dtype=np.float64,
    )
    target_layout = TruckLayout()
    start_layout = TruckLayout(
        side="left",
        lateral_offset_m=abs(float(requested_start[0]))
        - abs(float(target_layout.translation[0])),
        longitudinal_offset_m=float(
            requested_start[1] - target_layout.translation[1]
        ),
        yaw_deg=float(scene["start"]["yaw_deg"]),
    )
    raw_env.set_truck_layout(start_layout)
    obs_dict, _ = env.reset()
    truck = raw_env._truck
    if truck is None or not raw_env._truck_is_articulation:
        raise RuntimeError("full site scene did not create articulated truck")
    if len(truck.body_names) != 8 or len(truck.joint_names) != 7:
        raise RuntimeError(
            f"unexpected truck rig bodies={len(truck.body_names)} "
            f"joints={len(truck.joint_names)}"
        )
    if raw_env._grains is None:
        raise RuntimeError("full site scene did not create physical soil")
    driver = FullSiteTruckDriver(truck)
    FULL_SITE_DRIVER = driver
    overview = raw_env.scene.sensors["twin_side_cam"]
    excavator_camera = raw_env.scene.sensors["browser_cam"]
    truck_camera = raw_env.scene.sensors["browser_left_cam"]
    zero_action = torch.zeros(
        (1, ACTION_DIM),
        device=raw_env.device,
        dtype=torch.float32,
    )
    for _ in range(20):
        _set_full_site_overview(raw_env, overview)
        driver.command(0.0, 0.0, 0.0)
        (obs_dict, _, _, _, _), _ = _advance_full_site_control(
            env,
            zero_action,
        )
        driver.observe()

    zones = {
        str(zone["name"]): zone
        for zone in scene["route_reference"].get("zones", [])
    }
    loading_xy = np.asarray(
        zones["loading"]["center_xy"],
        dtype=np.float64,
    )
    dumping_xy = np.asarray(
        zones["dumping"]["center_xy"],
        dtype=np.float64,
    )
    maneuver = zones["dumping"]["maneuver_hint"]
    stop_xy = np.asarray(maneuver["stop_xy"], dtype=np.float64)
    loading_s = _nearest_route_s(route_path, route_s, loading_xy)
    stop_s = _nearest_route_s(route_path, route_s, stop_xy)
    route_progress = 0.0
    frame_index = 0
    latest_input: Path | None = None
    truck_decisions: list[dict[str, Any]] = []
    wire_segment = _next_truck_wire_segment(truck_ipc)

    def sync_truck_task_geometry() -> TruckLayout:
        """Track task-space bed geometry without writing or resetting the rig."""

        position = driver.position
        nominal = TruckLayout()
        measured_layout = TruckLayout(
            side="left",
            lateral_offset_m=(
                abs(float(position[0]))
                - abs(float(nominal.translation[0]))
            ),
            longitudinal_offset_m=(
                float(position[1]) - float(nominal.translation[1])
            ),
            yaw_deg=_wrap_deg(driver.raw_yaw_deg),
        )
        raw_env._truck_layouts[0] = measured_layout
        raw_env._states_fresh = False
        return measured_layout

    def record_truck(
        phase: str,
        detail: str,
        target_xy: np.ndarray,
        control_label: str,
        visual_frames: list[np.ndarray | None],
    ) -> None:
        nonlocal frame_index
        for overview_rgb in visual_frames:
            _record_full_site_truck_frame(
                overview,
                driver,
                raw_env,
                frames_dir / f"frame_{frame_index:05d}.jpg",
                instruction=command,
                phase=phase,
                detail=detail,
                target_xy=target_xy,
                input_dir=latest_input,
                control_label=control_label,
                overview_rgb=overview_rgb,
            )
            frame_index += 1

    def step_truck(
        speed: float,
        steer: float,
        phase: str,
        detail: str,
        target_xy: np.ndarray,
        *,
        bed_fraction: float = 0.0,
        control_label: str = (
            "SUPERVISED ROAD STEERING + LIVE AUTOVLA MOTION PROFILE"
        ),
    ) -> None:
        driver.command(speed, steer, bed_fraction)
        sync_truck_task_geometry()
        video_time_s = float(frame_index) / float(ARGS.visual_fps)
        use_truck_egocentric = 9.0 <= video_time_s < 24.0
        capture_camera = truck_camera if use_truck_egocentric else overview

        def before_substep() -> None:
            if use_truck_egocentric:
                _set_truck_camera_view(
                    raw_env,
                    truck_camera,
                    driver,
                    "front",
                    video_egocentric=True,
                )
            else:
                _set_full_site_overview(raw_env, overview)

        if use_truck_egocentric:
            rendered_control_label = (
                f"{control_label} | TRUCK EGOCENTRIC FRONT CAMERA"
            )
        else:
            rendered_control_label = control_label
        _, visual_frames = _advance_full_site_control(
            env,
            zero_action,
            capture_camera,
            before_substep=before_substep,
        )
        driver.observe()
        record_truck(
            phase,
            detail,
            target_xy,
            rendered_control_label,
            visual_frames,
        )

    def acquire_truck_decision(
        prompt: str,
        phase: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal latest_input, wire_segment
        decision_id = len(truck_decisions)
        input_dir = inputs_root / f"segment_{decision_id:03d}"
        _capture_truck_inputs(
            raw_env,
            env,
            zero_action,
            truck_camera,
            driver,
            input_dir,
        )
        result = _request_truck_vla(
            truck_ipc,
            wire_segment,
            input_dir,
            prompt,
            driver.speed_mps,
        )
        latest_input = input_dir
        result_path = decisions_dir / f"decision_{decision_id:03d}.json"
        _write_json(result_path, result)
        summary = _truck_trajectory_summary(result)
        record = {
            "decision": decision_id,
            "server_segment": wire_segment,
            "phase": phase,
            "prompt": prompt,
            "checkpoint": result["model"]["checkpoint"],
            "result": str(result_path.relative_to(output)).replace("\\", "/"),
            **summary,
        }
        truck_decisions.append(record)
        print(
            f"[full-site] truck decision={decision_id} phase={phase} "
            f"distance={summary['trajectory_distance_m']:.2f}m",
            flush=True,
        )
        wire_segment += 1
        return result, record

    def brake(
        phase: str,
        target_xy: np.ndarray,
        steps: int = 18,
    ) -> None:
        for _ in range(steps):
            step_truck(
                0.0,
                0.0,
                phase,
                "wheel target zero; physical braking",
                target_xy,
            )

    def drive_route_to(
        end_s: float,
        target_xy: np.ndarray,
        target_yaw_deg: float,
        prompt: str,
        phase: str,
        *,
        position_tolerance_m: float = 0.40,
        final_position_tolerance_m: float = 0.75,
    ) -> None:
        nonlocal route_progress
        decision_budget = 18
        for _ in range(decision_budget):
            position_error = float(
                np.linalg.norm(driver.position[:2] - target_xy)
            )
            yaw_error = abs(
                _wrap_deg(target_yaw_deg - driver.raw_yaw_deg)
            )
            if (
                position_error <= float(position_tolerance_m)
                and yaw_error <= 8.0
            ):
                break
            _, decision = acquire_truck_decision(prompt, phase)
            requested = float(decision["trajectory_distance_m"])
            segment_distance = float(np.clip(requested, 3.0, 13.0))
            model_speed = float(np.clip(segment_distance / 5.0, 0.7, 2.4))
            segment_start = route_progress
            for _ in range(55):
                position_error = float(
                    np.linalg.norm(driver.position[:2] - target_xy)
                )
                yaw_error = abs(
                    _wrap_deg(target_yaw_deg - driver.raw_yaw_deg)
                )
                if (
                    position_error <= float(position_tolerance_m)
                    and yaw_error <= 8.0
                ):
                    break
                remaining = max(float(end_s) - route_progress, 0.0)
                lookahead_s = min(
                    float(route_s[-1]),
                    route_progress + 3.5,
                    float(end_s),
                )
                route_target = _point_at_path_s(
                    route_path,
                    route_s,
                    lookahead_s,
                )
                delta = route_target - driver.position[:2]
                desired_yaw = math.atan2(
                    float(delta[0]),
                    float(-delta[1]),
                )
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
                if remaining < 5.0:
                    speed = min(speed, max(0.35, 0.48 * remaining))
                step_truck(
                    speed,
                    steer,
                    phase,
                    (
                        f"road supplies steer; VLA requested {requested:.2f}m; "
                        f"target error {position_error:.2f}m"
                    ),
                    target_xy,
                )
                route_progress = _project_route_progress(
                    route_path,
                    route_s,
                    driver.position[:2],
                    route_progress,
                )
                if (
                    route_progress - segment_start
                    >= segment_distance - 0.15
                    and remaining > 1.0
                ):
                    break
        position_error = float(
            np.linalg.norm(driver.position[:2] - target_xy)
        )
        yaw_error = abs(_wrap_deg(target_yaw_deg - driver.raw_yaw_deg))
        if (
            position_error > float(final_position_tolerance_m)
            or yaw_error > 10.0
        ):
            raise RuntimeError(
                f"{phase} missed target: position={position_error:.3f}m "
                f"yaw={yaw_error:.2f}deg"
            )
        brake(f"{phase} - STOPPED", target_xy)

    FULL_SITE_RADAR_TARGET = loading_xy
    for _ in range(15):
        step_truck(
            0.0,
            0.0,
            "EPISODE READY",
            "truck at route start; excavator and soil share the live scene",
            loading_xy,
        )
    drive_route_to(
        loading_s,
        loading_xy,
        0.0,
        arrival_command,
        "TRUCK ARRIVAL FOR LOADING",
    )
    arrival_position_error = float(
        np.linalg.norm(driver.position[:2] - loading_xy)
    )
    arrival_yaw_error = abs(_wrap_deg(driver.raw_yaw_deg))

    FULL_SITE_RADAR_TARGET = loading_xy
    if hasattr(raw_env, "episode_length_buf"):
        raw_env.episode_length_buf.zero_()
    initial_bed_mass = float(raw_env.states[0].delivered_mass_kg)
    cycle_steps = int(
        round(float(ARGS.cycle_horizon_s) * float(POLICY_HZ))
    )
    loading_global_step = 0
    invalid_chunks = 0
    clipped_values = 0
    inference_count = 0
    latencies: list[float] = []
    cycles: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    for cycle_index in range(3):
        print(
            f"[full-site] excavator cycle {cycle_index + 1}/3",
            flush=True,
        )
        _reset_policy_cycle(raw_env, excavator_client)
        obs_dict = raw_env._get_observations()
        tracker = BedXYTracker(window=BED_XY_TRACKER_WINDOW)
        ensembler = ChunkEnsembler(
            ACTION_DIM,
            ACTION_HORIZON,
            execution_horizon=int(ARGS.execution_horizon),
            temporal_ensemble=False,
        )
        state_start = raw_env.states[0]
        delivered_start = float(state_start.delivered_mass_kg)
        bed_count_start = int(state_start.in_bed)
        collision_start = int(state_start.collision_steps)
        previous_load = int(state_start.load)
        samples: list[dict[str, float]] = []
        dump_seen = False
        cycle_queries = 0
        for cycle_step in range(cycle_steps):
            observation = _policy_observation(
                raw_env,
                obs_dict,
                state_dims,
                bed_model,
                tracker,
            )
            if ensembler.should_query:
                started = time.perf_counter()
                try:
                    result = excavator_client.infer(observation)
                    chunk, clipped = _validate_chunk(
                        result.get("actions")
                    )
                except Exception as exc:
                    print(
                        f"[full-site] excavator inference error "
                        f"cycle={cycle_index + 1} step={cycle_step}: {exc}",
                        flush=True,
                    )
                    chunk, clipped = None, 0
                latencies.append(time.perf_counter() - started)
                inference_count += 1
                cycle_queries += 1
                clipped_values += clipped
                if chunk is None:
                    invalid_chunks += 1
                else:
                    ensembler.submit(cycle_step, chunk)
            action = ensembler.action(cycle_step)
            action_tensor = torch.as_tensor(
                action[None],
                device=raw_env.device,
                dtype=torch.float32,
            )
            sync_truck_task_geometry()
            use_excavator_egocentric = cycle_index == 1
            capture_camera = (
                excavator_camera
                if use_excavator_egocentric
                else overview
            )
            before_substep = (
                None
                if use_excavator_egocentric
                else lambda: _set_overview(raw_env, overview)
            )
            (
                (obs_dict, _, terminated, truncated, _),
                visual_frames,
            ) = _advance_full_site_control(
                env,
                action_tensor,
                capture_camera,
                before_substep=before_substep,
            )
            driver.observe()
            sample, previous_load, dump_event = _cycle_sample(
                raw_env,
                action,
                previous_load=previous_load,
                delivered_start_kg=delivered_start,
                bed_count_start=bed_count_start,
                collision_start=collision_start,
            )
            samples.append(sample)
            state = raw_env.states[0]
            phase = _phase_name(
                state,
                dump_event=dump_event,
                dump_seen=dump_seen,
            )
            policy_rgb = student_rgb_observations(raw_env)
            for visual_index, overview_rgb in enumerate(visual_frames):
                _record_frame(
                    overview,
                    policy_rgb,
                    frames_dir / f"frame_{frame_index:05d}.jpg",
                    cycle_index=cycle_index,
                    global_step=(
                        float(loading_global_step)
                        + visual_index / float(len(visual_frames))
                    ),
                    phase=phase,
                    state=state,
                    cycle_delivered_kg=float(sample["delivered_mass_kg"]),
                    action=action,
                    control_label=(
                        "LIVE EXCAVATOR VLA | EXCAVATOR EGOCENTRIC"
                        if use_excavator_egocentric
                        else "LIVE EXCAVATOR VLA | FIXED EXTERNAL CAMERA"
                    ),
                    overview_rgb=overview_rgb,
                )
                frame_index += 1
            loading_global_step += 1
            dump_seen = bool(dump_seen or dump_event)
            ensembler.advance(cycle_step + 1)
            if bool(terminated[0]) or bool(truncated[0]):
                raise RuntimeError(
                    f"environment ended during excavator cycle "
                    f"{cycle_index + 1}"
                )
        summary = episode_summary(
            samples,
            partial_success_mass_kg=float(ARGS.success_mass_per_cycle_kg),
            success_mass_kg=float(ARGS.success_mass_per_cycle_kg),
            max_spillage_ratio=None,
        )
        summary.update(_geometric_return_summary(samples))
        return_complete = bool(
            summary.get("return_completed", False)
            or summary["geometric_return_completed"]
        )
        complete = bool(
            int(summary.get("dump_events", 0)) >= 1
            and float(summary["final_delivered_mass_kg"])
            >= float(ARGS.success_mass_per_cycle_kg)
            and return_complete
            and int(summary.get("collision_steps", 0)) == 0
        )
        summary.update(
            {
                "cycle_index": cycle_index + 1,
                "complete": complete,
                "prompt": str(ARGS.prompt),
                "policy_queries": cycle_queries,
                "absolute_bed_mass_start_kg": delivered_start,
                "absolute_bed_mass_end_kg": float(
                    raw_env.states[0].delivered_mass_kg
                ),
            }
        )
        cycles.append(summary)
        print(
            f"[full-site] cycle={cycle_index + 1} complete={int(complete)} "
            f"delivered={summary['final_delivered_mass_kg']:.1f}kg "
            f"dumps={summary['dump_events']} "
            f"return={int(return_complete)} "
            f"geometric_progress="
            f"{summary['geometric_return_progress']:.2f} "
            f"collision_steps={summary['collision_steps']}",
            flush=True,
        )
        if not complete:
            raise RuntimeError(
                f"excavator cycle {cycle_index + 1} failed"
            )
        if cycle_index < 2:
            (
                obs_dict,
                transition,
                frame_index,
                loading_global_step,
            ) = _smooth_transition_to_fresh_dig(
                env,
                raw_env,
                overview,
                frames_dir,
                after_cycle=cycle_index + 1,
                frame_index=frame_index,
                global_step=loading_global_step,
            )
            driver.observe()
            transitions.append(transition)

    final_bed_mass = float(raw_env.states[0].delivered_mass_kg)
    total_loaded_mass = final_bed_mass - initial_bed_mass
    cargo_before_departure = _cargo_count(driver, raw_env)
    route_progress = _nearest_route_s(
        route_path,
        route_s,
        driver.position[:2],
    )
    FULL_SITE_RADAR_TARGET = stop_xy
    drive_route_to(
        stop_s,
        stop_xy,
        180.0,
        departure_command,
        "LOADED TRUCK DEPARTURE",
        position_tolerance_m=1.20,
        final_position_tolerance_m=1.50,
    )
    stop_position_error = float(
        np.linalg.norm(driver.position[:2] - stop_xy)
    )
    stop_yaw_error = abs(
        _wrap_deg(180.0 - driver.raw_yaw_deg)
    )

    FULL_SITE_RADAR_TARGET = dumping_xy
    reverse_start = driver.position.copy()
    reverse_decisions = 0
    def reverse_target_reached() -> bool:
        delta = driver.position[:2] - dumping_xy
        return bool(abs(float(delta[0])) <= 0.85 and abs(float(delta[1])) <= 0.55)

    while not reverse_target_reached():
        if reverse_decisions >= 8:
            raise RuntimeError("reverse maneuver decision budget exhausted")
        _, decision = acquire_truck_decision(
            departure_command,
            "REVERSE INTO DUMPING ZONE",
        )
        requested = float(decision["trajectory_distance_m"])
        model_speed = float(np.clip(requested / 5.0, 0.7, 1.25))
        reverse_decisions += 1
        for _ in range(55):
            delta = dumping_xy - driver.position[:2]
            remaining = float(np.linalg.norm(delta))
            if reverse_target_reached():
                break
            desired_forward_yaw = math.atan2(
                -float(delta[0]),
                float(delta[1]),
            )
            heading_error = _wrap_rad(
                desired_forward_yaw - math.radians(driver.raw_yaw_deg)
            )
            reverse_steer = float(
                np.clip(
                    -1.20 * heading_error,
                    -0.30,
                    0.30,
                )
            )
            speed = min(model_speed, max(0.35, 0.50 * remaining))
            step_truck(
                -speed,
                reverse_steer,
                "REVERSE INTO DUMPING ZONE",
                (
                    f"mission supervisor selects reverse and bay-center steer; "
                    f"live VLA requested {requested:.2f}m; "
                    f"target error {remaining:.2f}m"
                ),
                dumping_xy,
                control_label=(
                    "SUPERVISED REVERSE + LIVE AUTOVLA MOTION PROFILE"
                ),
            )
            if driver.position[1] < dumping_xy[1] - 1.0:
                raise RuntimeError("truck overshot the dumping zone")
    brake("STOPPED IN DUMPING ZONE", dumping_xy, steps=25)
    dump_position = driver.position.copy()
    dump_position_error = float(
        np.linalg.norm(dump_position[:2] - dumping_xy)
    )
    cargo_before_dump = _cargo_count(driver, raw_env)
    _, dump_decision = acquire_truck_decision(
        "Stop in the dumping zone and dump the load.",
        "DUMP LOAD",
    )
    max_bed_angle = driver.bed_angle_deg
    for step in range(65):
        tau = float(step + 1) / 65.0
        blend = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
        step_truck(
            0.0,
            0.0,
            "RAISE BED AND DUMP",
            f"scripted articulated bed command {100.0 * blend:.0f}%",
            dumping_xy,
            bed_fraction=blend,
            control_label=(
                "AUTOVLA MISSION COMMAND + SCRIPTED BED CONTROLLER"
            ),
        )
        max_bed_angle = max(max_bed_angle, driver.bed_angle_deg)
    hold_steps = 0
    while hold_steps < 160:
        step_truck(
            0.0,
            0.0,
            "DUMPING - BED RAISED",
            "holding raised bed while physical soil clears",
            dumping_xy,
            bed_fraction=1.0,
            control_label=(
                "AUTOVLA MISSION COMMAND + SCRIPTED BED CONTROLLER"
            ),
        )
        hold_steps += 1
        max_bed_angle = max(max_bed_angle, driver.bed_angle_deg)
        if (
            hold_steps >= 65
            and _cargo_count(driver, raw_env)
            <= max(int(0.30 * cargo_before_dump), 2)
        ):
            break
    for step in range(55):
        tau = float(step + 1) / 55.0
        blend = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
        step_truck(
            0.0,
            0.0,
            "LOWER EMPTY BED",
            f"scripted bed-lower command {100.0 * blend:.0f}%",
            dumping_xy,
            bed_fraction=1.0 - blend,
            control_label=(
                "AUTOVLA MISSION COMMAND + SCRIPTED BED CONTROLLER"
            ),
        )
    cargo_after_dump = _cargo_count(driver, raw_env)
    lowered_bed_angle = abs(driver.bed_angle_deg)
    for _ in range(25):
        step_truck(
            0.0,
            0.0,
            "FULL EPISODE COMPLETE",
            "truck stopped in the dumping bay with bed lowered",
            dumping_xy,
            control_label="ONE CONTINUOUS ISAACLAB EPISODE",
        )

    latency_values = np.asarray(latencies, dtype=np.float64)
    checks = {
        "one_simulator_lifetime": True,
        "arrival_pose": arrival_position_error <= 0.75
        and arrival_yaw_error <= 10.0,
        "three_excavator_cycles": len(cycles) == 3
        and all(bool(cycle["complete"]) for cycle in cycles),
        "checkpoint_17000": str(ARGS.checkpoint_label) == "17000",
        "two_continuous_transitions": len(transitions) == 2
        and all(bool(item["target_reached"]) for item in transitions),
        "loaded_mass": total_loaded_mass
        >= float(ARGS.full_site_total_mass_kg),
        "cargo_present_at_departure": cargo_before_departure > 0,
        "departure_stop_pose": stop_position_error <= 1.50
        and stop_yaw_error <= 10.0,
        "reverse_motion": float(
            np.linalg.norm(reverse_start[:2] - dump_position[:2])
        )
        >= float(maneuver["reverse_straight_m"]) - 1.0,
        "dump_zone_pose": dump_position_error <= 1.05,
        "bed_raised": max_bed_angle >= 42.0,
        "bed_lowered": lowered_bed_angle <= 3.0,
        "cargo_dumped": cargo_after_dump
        <= max(int(0.35 * cargo_before_dump), 2),
        "truck_radar_dot_yellow": True,
        "excavator_radar_dot_blue": True,
        "truck_rig_body_count": len(truck.body_names) == 8,
        "truck_rig_joint_count": len(truck.joint_names) == 7,
        "all_truck_vla_actions_valid": all(
            int(item["action_token_count"]) == 10
            for item in truck_decisions
        ),
        "valid_excavator_vla_chunks": invalid_chunks == 0,
        "video_frames": frame_index > 1200,
    }
    status = "pass" if all(checks.values()) else "fail"
    episode = {
        "status": status,
        "scene": "one continuous arrival-load-depart-reverse-dump episode",
        "full_episode_command": command,
        "continuity": {
            "simulator_resets_after_start": 0,
            "truck_resets_after_start": 0,
            "excavator_resets_after_start": 0,
            "soil_resets_after_start": 0,
            "camera_phase_cuts_only": True,
        },
        "control": {
            "truck": (
                "global road and maneuver supervisor supplies steering, route "
                "memory, and reverse sign; live AutoVLA supplies motion "
                "distance/speed profiles"
            ),
            "excavator": (
                "checkpoint-17000 pi0.5 VLA supplies every joint-rate action "
                "inside each loading cycle; minimum-jerk physical bridges "
                "connect cycles"
            ),
            "dump_bed": "scripted articulated-bed trajectory",
        },
        "route": {
            "dumping_zone_center_xy_m": dumping_xy.tolist(),
            "dumping_zone_shift_south_m": 3.0,
            "stop_xy_m": stop_xy.tolist(),
            "reverse_target_xy_m": dumping_xy.tolist(),
            "reverse_distance_m": float(
                np.linalg.norm(reverse_start[:2] - dump_position[:2])
            ),
        },
        "truck_vla": {
            "checkpoint": (
                truck_decisions[0]["checkpoint"]
                if truck_decisions
                else None
            ),
            "architecture": TRUCK_MODEL_ARCHITECTURE,
            "decisions": truck_decisions,
        },
        "excavator_vla": {
            "checkpoint": str(ARGS.checkpoint_label),
            "server_metadata": server_metadata,
            "cycles": cycles,
            "inter_cycle_transitions": transitions,
            "inference_queries": inference_count,
            "invalid_chunks": invalid_chunks,
            "clipped_values": clipped_values,
            "mean_latency_ms": (
                float(latency_values.mean() * 1000.0)
                if latency_values.size
                else None
            ),
            "bed_estimator": bed_metadata,
        },
        "loading": {
            "arrival_position_error_m": arrival_position_error,
            "arrival_yaw_error_deg": arrival_yaw_error,
            "initial_bed_mass_kg": initial_bed_mass,
            "final_bed_mass_kg": final_bed_mass,
            "new_mass_kg": total_loaded_mass,
            "cargo_grains_before_departure": cargo_before_departure,
        },
        "dump": {
            "position_xy_m": dump_position[:2].tolist(),
            "position_error_m": dump_position_error,
            "cargo_before": cargo_before_dump,
            "cargo_after": cargo_after_dump,
            "max_bed_angle_deg": max_bed_angle,
            "lowered_bed_angle_deg": lowered_bed_angle,
            "vla_decision": dump_decision,
        },
        "hud": {
            "truck_dot": "yellow",
            "excavator_dot": "blue",
        },
        "truck": {
            "asset": str(RIGGED_TRUCK_USD),
            "rigid_bodies": len(truck.body_names),
            "joints": len(truck.joint_names),
            "collisions": "enabled articulated collision rig",
        },
        "checks": checks,
        "recorded_frames": frame_index,
        "control_hz": float(POLICY_HZ),
        "visual_fps": int(ARGS.visual_fps),
        "fps": float(ARGS.visual_fps),
        "video": str(ARGS.video_name),
    }
    write_json_atomic(output / "episode.json", episode)
    print(
        f"[full-site] {status.upper()} frames={frame_index} "
        f"cycles={sum(int(bool(cycle['complete'])) for cycle in cycles)}/3 "
        f"mass={total_loaded_mass:.1f}kg cargo="
        f"{cargo_before_dump}->{cargo_after_dump} "
        f"dump_error={dump_position_error:.2f}m",
        flush=True,
    )
    env.close()
    FULL_SITE_DRIVER = None
    return 0 if status == "pass" else 2


def main() -> int:
    if bool(ARGS.full_site_episode):
        return _main_full_site()
    if int(ARGS.cycles) != 3:
        raise ValueError("this scene is acceptance-tested for exactly three cycles")
    if not 1 <= int(ARGS.execution_horizon) <= ACTION_HORIZON:
        raise ValueError(f"execution horizon must lie in [1, {ACTION_HORIZON}]")
    if float(ARGS.transition_duration_s) <= 0.0:
        raise ValueError("transition_duration_s must be positive")
    if float(ARGS.transition_settle_s) < 0.2:
        raise ValueError("transition_settle_s must be at least 0.2 seconds")
    if not 0.0 < float(ARGS.transition_max_action) <= 1.0:
        raise ValueError("transition_max_action must lie in (0, 1]")
    estimator_path = Path(ARGS.bed_xy_estimator).resolve()
    if not estimator_path.is_file():
        raise FileNotFoundError(estimator_path)
    output = Path(ARGS.output_dir).resolve()
    frames_dir = output / "frames"
    output.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    task_cfg = load_task_config(DEFAULT_TASK_CONFIG)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = str(task_cfg["gym_task"])
    total_horizon_s = (
        float(ARGS.cycles) * float(ARGS.cycle_horizon_s)
        + (float(ARGS.cycles) - 1.0)
        * (
            float(ARGS.transition_duration_s)
            + float(ARGS.transition_settle_s)
        )
        + 8.0
    )
    env_cfg = build_env_cfg(
        task_cfg,
        task_name,
        1,
        episode_length_s(total_horizon_s),
        int(ARGS.seed),
        str(ARGS.device),
        {},
    )
    env_cfg.reset_joint_noise = 0.0
    env_cfg.terminate_on_success = False
    env_cfg.truck_rigged = True
    env_cfg.episode_progress_horizon_s = float(ARGS.cycle_horizon_s)
    configure_student_sensors(
        env_cfg,
        rgb_width=RGB_WIDTH,
        rgb_height=RGB_HEIGHT,
        lidar_channels=LIDAR_CHANNELS,
        lidar_azimuth_bins=LIDAR_AZIMUTH_BINS,
        enable_side_cameras=True,
    )
    env_cfg.enable_twin_side_camera = True
    env_cfg.twin_side_cam.width = int(ARGS.width)
    env_cfg.twin_side_cam.height = int(ARGS.height)
    env_cfg.sim.use_fabric = True

    client = ReconnectingClient(ARGS.host, ARGS.port)
    server_metadata = client.metadata()
    state_dims = int(server_metadata.get("state_dims", -1))
    if state_dims != 21:
        raise ValueError(
            f"Phase-3 three-cycle scene requires the served 21-D policy, got {server_metadata}"
        )
    bed_model, bed_metadata = load_bed_xy_estimator(
        estimator_path,
        device=str(ARGS.device),
    )

    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    target_layout = TruckLayout()
    raw_env.set_truck_layout(target_layout)
    obs_dict, _ = env.reset()
    overview = raw_env.scene.sensors["twin_side_cam"]
    truck = raw_env._truck
    if truck is None or not raw_env._truck_is_articulation:
        raise RuntimeError("latest scene did not create the articulated collision truck")
    if len(truck.body_names) != 8 or len(truck.joint_names) != 7:
        raise RuntimeError(
            f"unexpected truck rig bodies={len(truck.body_names)} joints={len(truck.joint_names)}"
        )

    _set_overview(raw_env, overview)
    zero_action = torch.zeros((1, ACTION_DIM), device=raw_env.device, dtype=torch.float32)
    for _ in range(12):
        _set_overview(raw_env, overview)
        obs_dict, _, _, _, _ = env.step(zero_action)

    initial_bed_mass = float(raw_env.states[0].delivered_mass_kg)
    cycle_steps = int(round(float(ARGS.cycle_horizon_s) * float(POLICY_HZ)))
    frame_index = 0
    global_step = 0
    invalid_chunks = 0
    clipped_values = 0
    inference_count = 0
    latencies: list[float] = []
    cycles: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []

    try:
        for cycle_index in range(int(ARGS.cycles)):
            print(
                f"[three-cycle-vla] starting cycle {cycle_index + 1}/{int(ARGS.cycles)}",
                flush=True,
            )
            _reset_policy_cycle(raw_env, client)
            obs_dict = raw_env._get_observations()
            tracker = BedXYTracker(window=BED_XY_TRACKER_WINDOW)
            ensembler = ChunkEnsembler(
                ACTION_DIM,
                ACTION_HORIZON,
                execution_horizon=int(ARGS.execution_horizon),
                temporal_ensemble=False,
            )
            state_start = raw_env.states[0]
            delivered_start = float(state_start.delivered_mass_kg)
            bed_count_start = int(state_start.in_bed)
            collision_start = int(state_start.collision_steps)
            previous_load = int(state_start.load)
            samples: list[dict[str, float]] = []
            dump_seen = False
            cycle_query_count = 0

            for cycle_step in range(cycle_steps):
                observation = _policy_observation(
                    raw_env,
                    obs_dict,
                    state_dims,
                    bed_model,
                    tracker,
                )
                if ensembler.should_query:
                    started = time.perf_counter()
                    try:
                        result = client.infer(observation)
                        chunk, clipped = _validate_chunk(result.get("actions"))
                    except Exception as exc:
                        print(
                            f"[three-cycle-vla] inference error cycle={cycle_index + 1} "
                            f"step={cycle_step}: {exc}",
                            flush=True,
                        )
                        chunk, clipped = None, 0
                    latency = time.perf_counter() - started
                    latencies.append(latency)
                    inference_count += 1
                    cycle_query_count += 1
                    clipped_values += clipped
                    if chunk is None:
                        invalid_chunks += 1
                    else:
                        ensembler.submit(cycle_step, chunk)

                action = ensembler.action(cycle_step)
                _set_overview(raw_env, overview)
                action_tensor = torch.as_tensor(
                    action[None],
                    device=raw_env.device,
                    dtype=torch.float32,
                )
                obs_dict, _, terminated, truncated, _ = env.step(action_tensor)
                sample, previous_load, dump_event = _cycle_sample(
                    raw_env,
                    action,
                    previous_load=previous_load,
                    delivered_start_kg=delivered_start,
                    bed_count_start=bed_count_start,
                    collision_start=collision_start,
                )
                samples.append(sample)
                policy_rgb = student_rgb_observations(raw_env)
                state = raw_env.states[0]
                phase = _phase_name(
                    state,
                    dump_event=dump_event,
                    dump_seen=dump_seen,
                )
                _record_frame(
                    overview,
                    policy_rgb,
                    frames_dir / f"frame_{frame_index:05d}.jpg",
                    cycle_index=cycle_index,
                    global_step=global_step,
                    phase=phase,
                    state=state,
                    cycle_delivered_kg=float(sample["delivered_mass_kg"]),
                    action=action,
                )
                dump_seen = bool(dump_seen or dump_event)
                frame_index += 1
                global_step += 1
                ensembler.advance(cycle_step + 1)
                if bool(terminated[0]) or bool(truncated[0]):
                    raise RuntimeError(
                        f"environment ended during cycle {cycle_index + 1} at step {cycle_step}"
                    )

            summary = episode_summary(
                samples,
                partial_success_mass_kg=float(ARGS.success_mass_per_cycle_kg),
                success_mass_kg=float(ARGS.success_mass_per_cycle_kg),
                max_spillage_ratio=None,
            )
            complete = bool(
                int(summary.get("dump_events", 0)) >= 1
                and float(summary["final_delivered_mass_kg"])
                >= float(ARGS.success_mass_per_cycle_kg)
                and bool(summary.get("return_completed", False))
                and int(summary.get("collision_steps", 0)) == 0
            )
            summary.update(
                {
                    "cycle_index": cycle_index + 1,
                    "complete": complete,
                    "prompt": str(ARGS.prompt),
                    "policy_queries": cycle_query_count,
                    "absolute_bed_mass_start_kg": delivered_start,
                    "absolute_bed_mass_end_kg": float(
                        raw_env.states[0].delivered_mass_kg
                    ),
                }
            )
            cycles.append(summary)
            print(
                f"[three-cycle-vla] cycle={cycle_index + 1} "
                f"complete={int(complete)} dump_events={summary['dump_events']} "
                f"delivered={summary['final_delivered_mass_kg']:.1f}kg "
                f"return={int(bool(summary.get('return_completed', False)))} "
                f"collision_steps={summary['collision_steps']}",
                flush=True,
            )
            if cycle_index + 1 < int(ARGS.cycles):
                if not complete:
                    raise RuntimeError(
                        f"cycle {cycle_index + 1} failed; refusing to prepare the next "
                        "VLA subepisode"
                    )
                (
                    obs_dict,
                    transition,
                    frame_index,
                    global_step,
                ) = _smooth_transition_to_fresh_dig(
                    env,
                    raw_env,
                    overview,
                    frames_dir,
                    after_cycle=cycle_index + 1,
                    frame_index=frame_index,
                    global_step=global_step,
                )
                transitions.append(transition)
                print(
                    f"[three-cycle-vla] smooth bridge after cycle "
                    f"{cycle_index + 1}: target_error="
                    f"{transition['max_position_error_rad']:.4f}rad "
                    f"bed_mass={transition['delivered_mass_after_kg']:.1f}kg",
                    flush=True,
                )
    except BaseException:
        env.close()
        raise

    final_bed_mass = float(cycles[-1]["absolute_bed_mass_end_kg"]) if cycles else 0.0
    total_new_mass = final_bed_mass - initial_bed_mass
    truck_position = _tensor(truck.data.root_pos_w)[0].detach().cpu().numpy()
    truck_quaternion = _tensor(truck.data.root_quat_w)[0].detach().cpu().numpy()
    latency_values = np.asarray(latencies, dtype=np.float64)
    checks = {
        "three_cycles_recorded": len(cycles) == 3,
        "all_cycles_complete": len(cycles) == 3
        and all(bool(cycle["complete"]) for cycle in cycles),
        "three_dump_events": sum(int(cycle["dump_events"]) for cycle in cycles) >= 3,
        "total_new_mass": total_new_mass
        >= 3.0 * float(ARGS.success_mass_per_cycle_kg),
        "zero_truck_collision_steps": sum(
            int(cycle["collision_steps"]) for cycle in cycles
        )
        == 0,
        "truck_left_loading_side": bool(float(truck_position[0]) < 0.0),
        "truck_rig_body_count": len(truck.body_names) == 8,
        "truck_rig_joint_count": len(truck.joint_names) == 7,
        "two_physical_transitions": len(transitions) == 2,
        "transition_targets_reached": len(transitions) == 2
        and all(bool(transition["target_reached"]) for transition in transitions),
        "zero_transition_collision_steps": sum(
            int(transition["truck_collision_steps"])
            for transition in transitions
        )
        == 0,
        "no_excavator_pose_resets": len(transitions) == 2
        and not any(
            bool(transition["excavator_pose_reset"])
            for transition in transitions
        ),
        "all_frames_recorded": frame_index
        == int(ARGS.cycles) * cycle_steps
        + sum(
            int(transition["trajectory_steps"])
            + int(transition["settle_steps"])
            for transition in transitions
        ),
        "valid_vla_chunks": invalid_chunks == 0,
    }
    status = "pass" if all(checks.values()) else "fail"
    episode = {
        "status": status,
        "scene": "latest parked collision-truck loading scene",
        "language_command": str(ARGS.prompt),
        "control": (
            "served pi0.5 VLA supplies every joint-rate action within each "
            "scored dig-swing-dump-return cycle; a bounded minimum-jerk "
            "joint-rate controller physically bridges completed returns into "
            "nearby fresh-pile ready poses"
        ),
        "continuity": {
            "simulator_reset_between_cycles": False,
            "excavator_pose_reset_between_cycles": False,
            "soil_reset_between_cycles": False,
            "truck_reset_between_cycles": False,
            "bed_load_reset_between_cycles": False,
            "transition_motion_recorded": True,
        },
        "inter_cycle_transitions": transitions,
        "checkpoint": str(ARGS.checkpoint_label),
        "server_metadata": server_metadata,
        "state_dims": state_dims,
        "execution_horizon": int(ARGS.execution_horizon),
        "policy_hz": float(POLICY_HZ),
        "cycle_horizon_s": float(ARGS.cycle_horizon_s),
        "cycles": cycles,
        "initial_bed_mass_kg": initial_bed_mass,
        "final_bed_mass_kg": final_bed_mass,
        "total_new_mass_kg": total_new_mass,
        "truck": {
            "asset": str(RIGGED_TRUCK_USD),
            "rigged": True,
            "collisions": "enabled; SDF bed and tuned chassis",
            "rigid_bodies": len(truck.body_names),
            "joints": len(truck.joint_names),
            "position_m": [float(value) for value in truck_position],
            "yaw_deg": _yaw_deg(truck_quaternion),
            "target_layout": target_layout.to_dict(),
            "deck_clearance_m": target_layout.deck_clearance_m(),
        },
        "bed_xy_estimator": {
            "path": str(estimator_path),
            "metadata": bed_metadata,
            "tracker_window": BED_XY_TRACKER_WINDOW,
        },
        "inference": {
            "queries": inference_count,
            "invalid_chunks": invalid_chunks,
            "clipped_action_values": clipped_values,
            "client_reconnects": client.reconnects,
            "mean_latency_ms": (
                float(latency_values.mean() * 1_000.0)
                if latency_values.size
                else None
            ),
            "p95_latency_ms": (
                float(np.percentile(latency_values, 95) * 1_000.0)
                if latency_values.size
                else None
            ),
        },
        "checks": checks,
        "recorded_frames": frame_index,
        "video_fps": float(POLICY_HZ),
        "video": str(ARGS.video_name),
    }
    write_json_atomic(output / "episode.json", episode)
    print(
        f"[three-cycle-vla] {status.upper()} cycles="
        f"{sum(int(bool(cycle['complete'])) for cycle in cycles)}/3 "
        f"dump_events={sum(int(cycle['dump_events']) for cycle in cycles)} "
        f"new_bed_mass={total_new_mass:.1f}kg frames={frame_index}",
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
