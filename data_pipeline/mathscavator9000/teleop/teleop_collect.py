"""Keyboard teleoperation recorder for the excavator dig task."""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
import weakref
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
    SUCCESS_METRIC_NAME,
    SUCCESS_METRIC_SCHEMA_VERSION,
)
from data_pipeline.mathscavator9000.dataset_paths import RAW_TELEOP_ROOT  # noqa: E402
from robots.mathscavator9000.ramp_layout import DEFAULT_RAMP_ELEVATION_RANGE_M  # noqa: E402

DEFAULT_OUTPUT_ROOT = RAW_TELEOP_ROOT


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record 60 Hz keyboard teleop references for the excavator task.")
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--output_root", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--max_duration_s", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--swing_rate", type=float, default=0.65)
    parser.add_argument("--joint_rate", type=float, default=0.55)
    parser.add_argument(
        "--no_control_smoothing",
        action="store_true",
        help="Disable the default acceleration limiting for swing, boom, and stick.",
    )
    parser.add_argument(
        "--swing_accel_rad_s2",
        type=float,
        default=1.5,
        help="Swing acceleration limit used by smoothed teleop controls.",
    )
    parser.add_argument(
        "--swing_decel_rad_s2",
        type=float,
        default=3.0,
        help="Swing release/reversal deceleration limit used by smoothed teleop controls.",
    )
    parser.add_argument(
        "--arm_accel_rad_s2",
        type=float,
        default=2.0,
        help="Boom and stick acceleration limit used by smoothed teleop controls.",
    )
    parser.add_argument(
        "--arm_decel_rad_s2",
        type=float,
        default=4.0,
        help="Boom and stick release/reversal deceleration limit used by smoothed teleop controls.",
    )
    parser.add_argument(
        "--enforce_hydraulic_limits",
        action="store_true",
        help="Enable the experimental MathWorks linkage pressure/flow envelope.",
    )
    parser.add_argument(
        "--no_pile",
        action="store_true",
        help="Open the scene with zero material grains; useful for inspection and control practice.",
    )
    parser.add_argument(
        "--test_stones",
        action="store_true",
        help="Use a lightweight 100-stone pile for fast control and camera tests.",
    )
    parser.add_argument(
        "--view",
        choices=("cab", "front"),
        default="cab",
        help="Select the active teleop viewport camera (default: cab).",
    )
    parser.add_argument(
        "--verify_cab_view",
        action="store_true",
        help="Open the cab view, verify RGB-D/LiDAR frames, then exit without recording.",
    )
    parser.add_argument(
        "--verify_controls",
        action="store_true",
        help="Exercise boom down/up and verify immediate reversal, then exit without recording.",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Teleoperate from a local browser with cab video and load gauges instead of the Kit keyboard.",
    )
    parser.add_argument("--browser_host", type=str, default="127.0.0.1")
    parser.add_argument("--browser_port", type=int, default=8765, help="Local HUD port; use 0 to select a free port.")
    parser.add_argument(
        "--browser_stream_hz",
        type=int,
        choices=(10, 20, 30, 60),
        default=20,
        help="Browser render/stream rate. Physics and reference recording remain at 60 Hz.",
    )
    parser.add_argument(
        "--browser_twin_views",
        action="store_true",
        help="Also render the overhead view in the browser. The external side camera is enabled by default.",
    )
    parser.add_argument(
        "--collection_episodes",
        type=int,
        default=1,
        help="Number of successful episodes to collect before stopping (default: one).",
    )
    parser.add_argument(
        "--randomize_scene",
        action="store_true",
        help="Randomize truck pose, ramp/deck elevation, and excavator reset joints between browser attempts.",
    )
    parser.add_argument("--truck_lateral_range_m", type=float, default=0.60)
    parser.add_argument("--truck_longitudinal_range_m", type=float, default=0.80)
    parser.add_argument("--truck_yaw_range_deg", type=float, default=7.0)
    parser.add_argument(
        "--ramp_elevation_range_m",
        type=float,
        default=DEFAULT_RAMP_ELEVATION_RANGE_M,
        help="Symmetric platform/ramp elevation range around nominal (default: +/-0.25 m).",
    )
    parser.add_argument("--reset_joint_noise_rad", type=float, default=0.04)
    parser.add_argument(
        "--min_success_delivered_mass_kg",
        type=float,
        default=MIN_SUCCESS_DELIVERED_MASS_KG,
        help="Minimum final mass retained in the bed for a successful recording (default: 500 kg).",
    )
    parser.add_argument(
        "--max_success_collision_steps",
        type=int,
        default=0,
        help="Maximum truck-contact frames allowed when --enable_collision_gate is set.",
    )
    parser.add_argument(
        "--enable_collision_gate",
        action="store_true",
        help="Opt in to collision warnings and collision-based episode rejection (disabled by default).",
    )
    parser.add_argument("--min_success_duration_s", type=float, default=5.0)
    parser.add_argument(
        "--max_success_spillage_ratio",
        type=float,
        default=0.20,
        help="Require measured spillage to be strictly below this ratio (default: 0.20).",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb  # noqa: E402
import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import omni  # noqa: E402
import torch  # noqa: E402

from data_pipeline.common.config_utils import load_task_config, validate_positive, write_json_atomic  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import action_from_joint_rate, build_env_cfg  # noqa: E402
from data_pipeline.mathscavator9000.teleop.browser_teleop import BrowserTeleop  # noqa: E402
from data_pipeline.mathscavator9000.teleop.teleop_input import (  # noqa: E402
    TeleopRateSmoother,
    keyboard_event_kind,
    keyboard_input_name,
)
from data_pipeline.mathscavator9000.teleop.teleop_quality import retention_metrics  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout, sample_truck_layout  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    JOINT_NAMES,
    OBS_DIM,
    OBS_NAMES,
    OBS_SCHEMA_VERSION,
    PLATFORM_ELEVATION,
    POD_CENTER,
    RAMP_CENTER,
    TRUCK_COLLISION_CLEARANCE_M,
    action_schema_version,
)
from robots.mathscavator9000.ramp_layout import sample_ramp_elevation, validate_ramp_elevation_range  # noqa: E402
from robots.mathscavator9000.sensors import (  # noqa: E402
    BROWSER_CAM_HEIGHT,
    BROWSER_CAM_WIDTH,
    TWIN_CAM_HEIGHT,
    TWIN_CAM_WIDTH,
    activate_cab_view,
    activate_front_view,
    browser_rgb,
    cab_sensor_observations,
    twin_side_rgb,
    twin_top_rgb,
)


def _sample_and_apply_scene(raw_env, rng: np.random.Generator) -> tuple[TruckLayout, float]:
    """Sample and install one teleop scene while leaving the truck z fixed."""

    layout = sample_truck_layout(
        rng,
        lateral_range_m=float(args_cli.truck_lateral_range_m),
        longitudinal_range_m=float(args_cli.truck_longitudinal_range_m),
        yaw_range_deg=float(args_cli.truck_yaw_range_deg),
    )
    ramp_elevation_m = sample_ramp_elevation(
        rng,
        range_m=float(args_cli.ramp_elevation_range_m),
    )
    raw_env.set_ramp_elevation(ramp_elevation_m)
    raw_env.set_truck_layout(layout)
    return layout, ramp_elevation_m


class KeyboardTeleop:
    """Small held-key state tracker around the Kit keyboard callback."""

    def __init__(self):
        self.pressed: set[str] = set()
        self.recording = False
        self.start_requested = False
        self.capture_finished = False
        self.reset_requested = False
        self.stop_requested = False
        self.phase = "dig"
        self._appwindow = omni.appwindow.get_default_app_window()
        if self._appwindow is None:
            raise RuntimeError("No Kit app window is available. Run teleop without --headless.")
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )

    def close(self) -> None:
        if getattr(self, "_sub", None) is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._sub)
            self._sub = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def rates(self, swing_rate: float, joint_rate: float) -> np.ndarray:
        scale = 1.0
        if self._has_any("LEFT_SHIFT", "RIGHT_SHIFT", "SHIFT"):
            scale *= 2.0
        if self._has_any("LEFT_CONTROL", "RIGHT_CONTROL", "CONTROL", "CTRL"):
            scale *= 0.25

        cmd = np.zeros(4, dtype=np.float32)
        cmd[0] += float(swing_rate) * (self._axis("A", "D"))
        cmd[1] += float(joint_rate) * (
            self._axis("W", "S") + self._axis("UP", "DOWN") + self._axis("UP_ARROW", "DOWN_ARROW")
        )
        cmd[2] += float(joint_rate) * self._axis("Q", "E")
        cmd[3] += float(joint_rate) * self._axis("F", "R")
        return cmd * scale

    def consume_reset(self) -> bool:
        value = self.reset_requested
        self.reset_requested = False
        return value

    def consume_start(self) -> bool:
        value = self.start_requested
        self.start_requested = False
        return value

    def consume_finished(self) -> bool:
        value = self.capture_finished
        self.capture_finished = False
        return value

    def _axis(self, positive: str, negative: str) -> float:
        return float(positive in self.pressed) - float(negative in self.pressed)

    def _has_any(self, *names: str) -> bool:
        return any(name in self.pressed for name in names)

    def _on_keyboard_event(self, event, *args, **kwargs):
        name = keyboard_input_name(event.input)
        event_kind = keyboard_event_kind(event.type)
        is_press = event.type == carb.input.KeyboardEventType.KEY_PRESS or event_kind == "press"
        is_release = event.type == carb.input.KeyboardEventType.KEY_RELEASE or event_kind == "release"
        if is_press:
            self.pressed.add(name)
            if name == "T":
                if not self.recording:
                    self.recording = True
                    self.start_requested = True
                    print("[teleop] recording=ON; resetting to a clean episode", flush=True)
                else:
                    self.recording = False
                    self.capture_finished = True
                    print("[teleop] recording=OFF; capture complete", flush=True)
            elif name == "X":
                self.recording = False
                self.capture_finished = False
                self.reset_requested = True
            elif name in {"ESCAPE", "ESC"}:
                self.stop_requested = True
            elif name in {"1", "NUMPAD_1"}:
                self.phase = "dig"
            elif name in {"2", "NUMPAD_2"}:
                self.phase = "carry"
            elif name in {"3", "NUMPAD_3"}:
                self.phase = "dump"
            elif name in {"4", "NUMPAD_4"}:
                self.phase = "return"
        elif is_release:
            self.pressed.discard(name)
        return True


def _make_env(task_cfg: dict, task_name: str):
    overrides = {
        "env.enforce_hydraulic_limits": bool(args_cli.enforce_hydraulic_limits),
        "env.reset_joint_noise": float(args_cli.reset_joint_noise_rad) if args_cli.randomize_scene else 0.0,
    }
    if args_cli.no_pile:
        overrides.update(
            {
                "env.dem_grid_nx": 0,
                "env.dem_grid_ny": 0,
                "env.dem_grid_layers": 0,
                "env.mound_grain_count": 0,
            }
        )
    elif args_cli.test_stones:
        overrides.update(
            {
                "env.dem_grid_nx": 0,
                "env.dem_grid_ny": 0,
                "env.dem_grid_layers": 0,
                "env.mound_grain_count": 100,
            }
        )
    env_cfg = build_env_cfg(
        task_cfg,
        task_name,
        num_envs=1,
        episode_length_s=float(args_cli.max_duration_s) + 2.0,
        seed=int(args_cli.seed),
        device=str(args_cli.device),
        extra_overrides=overrides,
    )
    env_cfg.decimation = 1
    browser_render_stride = 1
    if args_cli.browser:
        browser_render_stride = 60 // int(args_cli.browser_stream_hz)
    env_cfg.sim.render_interval = browser_render_stride
    env_cfg.action_filter_alpha = 0.0
    env_cfg.snap_target_to_actual_on_release = True
    # Teleop is intentionally game-like: use a much stiffer implicit position
    # hold so gravity cannot visibly sag an idle boom. The task/replay defaults
    # remain unchanged for policy training and evaluation.
    teleop_actuator = env_cfg.robot_cfg.actuators["all"]
    teleop_actuator.stiffness = 5.0e8
    teleop_actuator.damping = 5.0e7
    teleop_actuator.effort_limit_sim = 5.0e7
    # Browser mode already has a cab-mounted RGB renderer. The additional
    # policy RGB-D camera and 24-channel LiDAR are not used by this state-based
    # recorder and materially reduce interactivity on the 3,000-stone scene.
    env_cfg.enable_cab_sensors = not bool(args_cli.browser)
    env_cfg.enable_browser_camera = bool(args_cli.browser)
    env_cfg.enable_twin_cameras = False
    env_cfg.enable_twin_side_camera = bool(args_cli.browser)
    env_cfg.enable_twin_top_camera = bool(args_cli.browser and args_cli.browser_twin_views)
    if args_cli.browser:
        sensor_period = browser_render_stride * float(env_cfg.sim.dt)
        env_cfg.browser_cam.update_period = sensor_period
        env_cfg.twin_side_cam.update_period = sensor_period
        env_cfg.twin_top_cam.update_period = sensor_period
    return gym.make(task_name, cfg=env_cfg, render_mode=None)


def _row(
    frame: int,
    time_s: float,
    phase: str,
    raw_env,
    desired_rate: np.ndarray,
    raw_action: np.ndarray,
) -> dict[str, float | int | str]:
    joint_names = ("swing", "boom", "stick", "bucket")
    target = raw_env._cmd_target[0].detach().cpu().numpy()
    actual = raw_env._robot.data.joint_pos.torch[0, raw_env._joint_idx].detach().cpu().numpy()
    filtered_action = raw_env.actions[0].detach().cpu().numpy()
    reanchored = raw_env._action_reanchored[0].detach().cpu().numpy()
    target_clipped = raw_env._action_target_clipped[0].detach().cpu().numpy()
    applied_torque = raw_env._robot.data.applied_torque
    applied_torque = applied_torque.torch if hasattr(applied_torque, "torch") else applied_torque
    effort = applied_torque[0, raw_env._joint_idx].detach().cpu().numpy()
    s = raw_env.states[0]
    return {
        "frame": int(frame),
        "time_s": float(time_s),
        "phase": phase,
        **{
            f"desired_rate_{name}_rad_s": float(desired_rate[index])
            for index, name in enumerate(joint_names)
        },
        **{f"raw_action_{name}": float(raw_action[index]) for index, name in enumerate(joint_names)},
        **{
            f"filtered_action_{name}": float(filtered_action[index])
            for index, name in enumerate(joint_names)
        },
        **{f"reanchored_{name}": int(reanchored[index]) for index, name in enumerate(joint_names)},
        **{
            f"target_clipped_{name}": int(target_clipped[index])
            for index, name in enumerate(joint_names)
        },
        "target_swing": float(target[0]),
        "target_boom": float(target[1]),
        "target_stick": float(target[2]),
        "target_bucket": float(target[3]),
        "actual_swing": float(actual[0]),
        "actual_boom": float(actual[1]),
        "actual_stick": float(actual[2]),
        "actual_bucket": float(actual[3]),
        "error_swing": float(target[0] - actual[0]),
        "error_boom": float(target[1] - actual[1]),
        "error_stick": float(target[2] - actual[2]),
        "error_bucket": float(target[3] - actual[3]),
        "effort_swing_nm": float(effort[0]),
        "effort_boom_nm": float(effort[1]),
        "effort_stick_nm": float(effort[2]),
        "effort_bucket_nm": float(effort[3]),
        "bucket_x": float(s.bucket_pos[0]),
        "bucket_y": float(s.bucket_pos[1]),
        "bucket_z": float(s.bucket_pos[2]),
        "load": int(s.load),
        "bucket_mass_kg": float(s.bucket_mass_kg),
        "delivered_mass_kg": float(s.delivered_mass_kg),
        "bucket_reaction_force_n": float(s.bucket_reaction_force_n),
        "pressure_boom_proxy_bar": float(s.pressure_proxy_bar[0]),
        "pressure_stick_proxy_bar": float(s.pressure_proxy_bar[1]),
        "pressure_bucket_proxy_bar": float(s.pressure_proxy_bar[2]),
        "bed": int(s.in_bed),
        "high_heap": int(s.high_heap),
    }


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _reference_fields() -> list[str]:
    return [
        "frame",
        "time_s",
        "phase",
        *[f"desired_rate_{name}_rad_s" for name in ("swing", "boom", "stick", "bucket")],
        *[f"raw_action_{name}" for name in ("swing", "boom", "stick", "bucket")],
        *[f"filtered_action_{name}" for name in ("swing", "boom", "stick", "bucket")],
        *[f"reanchored_{name}" for name in ("swing", "boom", "stick", "bucket")],
        *[f"target_clipped_{name}" for name in ("swing", "boom", "stick", "bucket")],
        *[f"target_{name}" for name in ("swing", "boom", "stick", "bucket")],
        *[f"actual_{name}" for name in ("swing", "boom", "stick", "bucket")],
        *[f"error_{name}" for name in ("swing", "boom", "stick", "bucket")],
        *[f"effort_{name}_nm" for name in ("swing", "boom", "stick", "bucket")],
        "bucket_x",
        "bucket_y",
        "bucket_z",
        "load",
        "bucket_mass_kg",
        "delivered_mass_kg",
        "bucket_reaction_force_n",
        "pressure_boom_proxy_bar",
        "pressure_stick_proxy_bar",
        "pressure_bucket_proxy_bar",
        "bed",
        "high_heap",
    ]


def _trace_fields() -> list[str]:
    return _reference_fields() + [
        "reward",
        "collision_steps",
        "truck_collision",
        "truck_contact_force_n",
        "truck_clearance_m",
        "over_bed",
        "in_material",
        "bucket_low_z",
        "peak_load",
        "peak_bed",
    ]


def _assess_collection_capture(rows: list[dict], trace_rows: list[dict], dt: float) -> dict[str, object]:
    warnings: list[str] = []
    telemetry_keys = (
        "bucket_mass_kg",
        "delivered_mass_kg",
        "bucket_reaction_force_n",
        "pressure_boom_proxy_bar",
        "pressure_stick_proxy_bar",
        "pressure_bucket_proxy_bar",
        "error_swing",
        "error_boom",
        "error_stick",
        "error_bucket",
    )
    finite = bool(
        rows
        and np.all(
            np.isfinite(np.asarray([[float(row[key]) for key in telemetry_keys] for row in rows], dtype=np.float64))
        )
    )
    peak_bed = max((int(row["bed"]) for row in rows), default=0)
    collision_steps = max((int(row["collision_steps"]) for row in trace_rows), default=0)
    truck_collision_detected = bool(
        collision_steps > 0 or any(bool(int(row.get("truck_collision", 0))) for row in trace_rows)
    )
    minimum_truck_clearance_m = min(
        (float(row["truck_clearance_m"]) for row in trace_rows if "truck_clearance_m" in row),
        default=None,
    )
    duration_s = float(len(rows) * dt)
    retention = retention_metrics(rows)
    max_spillage = float(args_cli.max_success_spillage_ratio)
    if not finite:
        warnings.append("non-finite telemetry")
    min_delivered_mass_kg = float(args_cli.min_success_delivered_mass_kg)
    if float(retention["retained_bed_mass_kg"]) < min_delivered_mass_kg:
        warnings.append(
            f"retained bed mass {float(retention['retained_bed_mass_kg']):.1f} kg "
            f"< {min_delivered_mass_kg:.1f} kg"
        )
    if bool(args_cli.enable_collision_gate) and collision_steps > int(args_cli.max_success_collision_steps):
        warnings.append(
            f"truck collision: {collision_steps} steps > {int(args_cli.max_success_collision_steps)}"
        )
    if duration_s < float(args_cli.min_success_duration_s):
        warnings.append(f"duration {duration_s:.1f}s < {float(args_cli.min_success_duration_s):.1f}s")
    if float(retention["bucket_load_reference_kg"]) <= 1.0e-6:
        warnings.append("no measurable bucket load")
    elif float(retention["spillage_ratio"]) >= max_spillage:
        warnings.append(
            f"spillage {100.0 * float(retention['spillage_ratio']):.1f}% "
            f">= {100.0 * max_spillage:.1f}%"
        )
    return {
        "capture_ready_for_replay": not warnings,
        "quality_warnings": warnings,
        "frames": len(rows),
        "duration_s": duration_s,
        "finite_telemetry": finite,
        "peak_load_count": max((int(row["load"]) for row in rows), default=0),
        "peak_bed_count": peak_bed,
        "final_delivered_mass_kg": float(rows[-1]["delivered_mass_kg"]) if rows else 0.0,
        "min_success_delivered_mass_kg": min_delivered_mass_kg,
        "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
        "success_metric": SUCCESS_METRIC_NAME,
        "collision_steps": collision_steps,
        "truck_collision_detected": truck_collision_detected,
        "collision_gate_enabled": bool(args_cli.enable_collision_gate),
        "minimum_truck_clearance_m": minimum_truck_clearance_m,
        "collision_clearance_threshold_m": float(TRUCK_COLLISION_CLEARANCE_M),
        "max_collision_steps_allowed": int(args_cli.max_success_collision_steps),
        "collision_detector": "physx_contact_force_with_proximity_corroboration_v4",
        **retention,
    }


def _collection_hud_quality(quality: dict[str, object]) -> dict[str, object]:
    """Select JSON-safe quality values used to explain a rejected attempt."""

    result: dict[str, object] = {}
    for key in (
        "bucket_load_reference_kg",
        "retained_bed_mass_kg",
        "retention_ratio",
        "spillage_ratio",
        "peak_bed_count",
        "min_success_delivered_mass_kg",
        "success_metric_schema_version",
        "success_metric",
        "collision_steps",
        "truck_collision_detected",
        "collision_gate_enabled",
        "minimum_truck_clearance_m",
        "collision_clearance_threshold_m",
        "max_collision_steps_allowed",
        "collision_detector",
        "duration_s",
        "finite_telemetry",
        "load_reference_source",
    ):
        value = quality.get(key)
        if isinstance(value, (float, np.floating)):
            result[key] = float(value) if np.isfinite(value) else None
        elif isinstance(value, (bool, int, str)) or value is None:
            result[key] = value
    return result


def _acceptance_telemetry(
    metrics: dict[str, object],
    *,
    ready: bool,
    in_progress: bool = False,
) -> dict[str, object]:
    """Build the HUD fields for the same retention gate used at episode end."""

    def finite_or_none(key: str) -> float | None:
        value = metrics.get(key)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if np.isfinite(number) else None

    spillage_key = "in_progress_spillage_ratio" if in_progress else "spillage_ratio"
    spillage_ratio = finite_or_none(spillage_key) if ready else None
    return {
        "acceptance_spillage_ready": bool(ready),
        "acceptance_spillage_ratio": spillage_ratio,
        "acceptance_retention_ratio": None if spillage_ratio is None else 1.0 - spillage_ratio,
        "acceptance_bucket_reference_kg": finite_or_none("bucket_load_reference_kg"),
        "acceptance_retained_bed_mass_kg": finite_or_none("retained_bed_mass_kg"),
    }


def _collision_gate_telemetry(
    *,
    detected: bool,
    collision_steps: int,
    max_collision_steps: int,
    minimum_clearance_m: float | None,
) -> dict[str, object]:
    """Build sticky, attempt-scoped truck-collision HUD fields."""

    steps = max(int(collision_steps), 0)
    limit = max(int(max_collision_steps), 0)
    clearance = None
    if minimum_clearance_m is not None and np.isfinite(float(minimum_clearance_m)):
        clearance = float(minimum_clearance_m)
    return {
        "collision_gate_enabled": bool(args_cli.enable_collision_gate),
        "attempt_collision_detected": bool(detected),
        "attempt_collision_steps": steps,
        "attempt_collision_gate_limit_steps": limit,
        "attempt_collision_gate_failed": bool(args_cli.enable_collision_gate and steps > limit),
        "attempt_minimum_truck_clearance_m": clearance,
    }


def _write_collection_episode(
    episode_dir: Path,
    rows: list[dict],
    trace_rows: list[dict],
    quality: dict[str, object],
    *,
    task_name: str,
    dt: float,
    layout: TruckLayout,
    ramp_elevation_m: float,
    soil_grid: dict[str, object],
    control_smoothing: dict[str, object],
    action_contract: dict[str, object],
    attempt_index: int,
) -> None:
    episode_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(episode_dir / "reference.csv", rows, _reference_fields())
    _write_csv(episode_dir / "reward_trace.csv", trace_rows, _trace_fields())
    write_json_atomic(episode_dir / "quality_report.json", quality)
    first_pose = [float(rows[0][f"actual_{name}"]) for name in ("swing", "boom", "stick", "bucket")]
    write_json_atomic(
        episode_dir / "metadata.json",
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "script": "data_pipeline/mathscavator9000/teleop/teleop_collect.py",
            "task": task_name,
            "attempt_index": int(attempt_index),
            "joint_names": JOINT_NAMES,
            "initial_joint_pose_rad": first_pose,
            "observation_schema_version": OBS_SCHEMA_VERSION,
            "target_observation_dim": OBS_DIM,
            "target_observation_names": list(OBS_NAMES),
            "action_schema_version": int(action_contract["schema_version"]),
            "action_contract": action_contract,
            "dt": float(dt),
            "rows": len(rows),
            "duration_s": float(len(rows) * dt),
            "viewport": "browser_cab",
            "control_smoothing": control_smoothing,
            "scene_randomization": {
                **layout.to_dict(),
                "ramp_elevation_m": float(ramp_elevation_m),
                "pile_shape": "fixed",
                "pile_dynamics": "fixed",
                "ramp_pitch": "fixed",
                "ramp_visual_appearance": "fixed",
            },
            "soil_grid": soil_grid,
        },
    )


def main() -> None:
    validate_positive("--max_duration_s", float(args_cli.max_duration_s))
    validate_positive("--swing_rate", float(args_cli.swing_rate))
    validate_positive("--joint_rate", float(args_cli.joint_rate))
    validate_positive("--swing_accel_rad_s2", float(args_cli.swing_accel_rad_s2))
    validate_positive("--swing_decel_rad_s2", float(args_cli.swing_decel_rad_s2))
    validate_positive("--arm_accel_rad_s2", float(args_cli.arm_accel_rad_s2))
    validate_positive("--arm_decel_rad_s2", float(args_cli.arm_decel_rad_s2))
    validate_positive("--collection_episodes", float(args_cli.collection_episodes))
    validate_positive("--min_success_duration_s", float(args_cli.min_success_duration_s))
    validate_positive("--min_success_delivered_mass_kg", float(args_cli.min_success_delivered_mass_kg))
    validate_ramp_elevation_range(float(args_cli.ramp_elevation_range_m))
    if int(args_cli.max_success_collision_steps) < 0:
        raise ValueError("--max_success_collision_steps must be non-negative")
    if not 0.0 <= float(args_cli.max_success_spillage_ratio) <= 1.0:
        raise ValueError("--max_success_spillage_ratio must be between 0 and 1")
    if args_cli.no_pile and args_cli.test_stones:
        raise ValueError("--no_pile and --test_stones cannot be used together")
    if not 0 <= int(args_cli.browser_port) <= 65535:
        raise ValueError(f"--browser_port must be between 0 and 65535; got {args_cli.browser_port}")
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    collection_enabled = bool(args_cli.randomize_scene or int(args_cli.collection_episodes) > 1)
    if collection_enabled and not args_cli.browser:
        raise ValueError("multi-episode randomized collection requires --browser")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args_cli.output_dir) if args_cli.output_dir else Path(args_cli.output_root) / f"teleop_{timestamp}"
    env = _make_env(task_cfg, task_name)
    raw_env = env.unwrapped
    dt = float(raw_env.physics_dt)
    smoothing_enabled = not bool(args_cli.no_control_smoothing)
    control_smoothing: dict[str, object] = {
        "enabled": smoothing_enabled,
        "update_hz": float(1.0 / dt),
        "smoothed_axes": ["swing", "boom", "stick"],
        "bucket_passthrough": True,
        "swing_accel_rad_s2": float(args_cli.swing_accel_rad_s2),
        "swing_decel_rad_s2": float(args_cli.swing_decel_rad_s2),
        "arm_accel_rad_s2": float(args_cli.arm_accel_rad_s2),
        "arm_decel_rad_s2": float(args_cli.arm_decel_rad_s2),
    }
    rate_smoother = (
        TeleopRateSmoother(
            np.asarray(
                [
                    float(args_cli.swing_accel_rad_s2),
                    float(args_cli.arm_accel_rad_s2),
                    float(args_cli.arm_accel_rad_s2),
                    1.0,
                ],
                dtype=np.float32,
            ),
            np.asarray(
                [
                    float(args_cli.swing_decel_rad_s2),
                    float(args_cli.arm_decel_rad_s2),
                    float(args_cli.arm_decel_rad_s2),
                    1.0,
                ],
                dtype=np.float32,
            ),
            smoothed_axes=(0, 1, 2),
        )
        if smoothing_enabled
        else None
    )
    max_frames = int(float(args_cli.max_duration_s) / dt)
    recorded_frame = 0
    rows: list[dict] = []
    trace_rows: list[dict] = []
    soil_grid = {
        "dem_grid_nx": int(raw_env.cfg.dem_grid_nx),
        "dem_grid_ny": int(raw_env.cfg.dem_grid_ny),
        "dem_grid_layers": int(raw_env.cfg.dem_grid_layers),
        "shape": (
            "none"
            if raw_env.particles_per_env == 0
            else "heterogeneous_stone_mound"
            if not any(
                int(value) > 0
                for value in (raw_env.cfg.dem_grid_nx, raw_env.cfg.dem_grid_ny, raw_env.cfg.dem_grid_layers)
            )
            else "regular_grid"
        ),
        "grain_count": int(raw_env.particles_per_env),
        "stone_diameter_range_m": [
            float(raw_env.cfg.stone_min_diameter),
            float(raw_env.cfg.stone_max_diameter),
        ],
        "debug_grid_grain_diameter_m": float(raw_env.cfg.grain_diameter),
    }
    action_contract = {
        "mode": str(raw_env.cfg.action_mode),
        "schema_version": action_schema_version(str(raw_env.cfg.action_mode)),
        "max_joint_rate_rad_s": [float(value) for value in raw_env.cfg.max_joint_rate_rad_s],
        "filter_alpha": float(raw_env.cfg.action_filter_alpha),
        "legacy_action_scale_rad_per_substep": float(raw_env.cfg.action_scale),
    }
    pressure_proxy_max_bar = np.asarray(raw_env.cfg.pressure_proxy_max_bar, dtype=np.float64)
    if pressure_proxy_max_bar.shape != (3,):
        raise RuntimeError(f"Expected three cylinder pressure limits; got {pressure_proxy_max_bar}")
    rng = np.random.default_rng(int(args_cli.seed))
    current_layout = TruckLayout()
    current_ramp_elevation_m = float(raw_env.ramp_elevation())
    successful_episodes = 0
    failed_attempts = 0
    completed_attempts = 0
    last_result = "ready"
    last_attempt_outcome = "ready"
    last_rejection_reasons: list[str] = []
    last_attempt_quality: dict[str, object] = {}
    attempt_collision_detected = False
    attempt_collision_steps = 0
    attempt_minimum_truck_clearance_m: float | None = None
    if collection_enabled:
        out_dir.mkdir(parents=True, exist_ok=True)

    print("[teleop] controls: A/D swing, W/S or Up/Down boom, Q/E stick, F/R bucket, Shift fast, Ctrl fine", flush=True)
    print("[teleop] T starts/finishes one recording, X discards and resets, Esc stops, 1/2/3/4 set phase", flush=True)
    if args_cli.no_pile:
        print("[teleop] no-pile mode: zero material grains", flush=True)
    elif args_cli.test_stones:
        print("[teleop] fast-test mode: 100 material stones", flush=True)
    print(
        "[teleop] game controls: "
        f"hydraulic limits={'ON' if args_cli.enforce_hydraulic_limits else 'OFF'}, "
        f"rate smoothing={'ON' if smoothing_enabled else 'OFF'}, "
        "action filter=OFF, release-stop=ON, stiff position hold=ON",
        flush=True,
    )
    if smoothing_enabled:
        print(
            "[teleop] smoothing: "
            f"swing accel/decel={float(args_cli.swing_accel_rad_s2):.2f}/"
            f"{float(args_cli.swing_decel_rad_s2):.2f} rad/s^2, "
            f"boom+stick accel/decel={float(args_cli.arm_accel_rad_s2):.2f}/"
            f"{float(args_cli.arm_decel_rad_s2):.2f} rad/s^2, bucket=immediate",
            flush=True,
        )
    if args_cli.browser:
        print(
            f"[teleop] browser rendering: {int(args_cli.browser_stream_hz)} Hz, "
            f"side camera=ON, overhead camera={'ON' if args_cli.browser_twin_views else 'OFF'}, "
            "policy RGB-D/LiDAR=OFF",
            flush=True,
        )
    if collection_enabled:
        print(
            "[teleop] randomized collection: "
            f"target={int(args_cli.collection_episodes)} successful episodes; "
            f"truck=left/right, lateral=±{abs(float(args_cli.truck_lateral_range_m)):.2f} m, "
            f"longitudinal=±{abs(float(args_cli.truck_longitudinal_range_m)):.2f} m, "
            f"yaw=±{abs(float(args_cli.truck_yaw_range_deg)):.1f} deg; "
            f"ramp elevation=±{abs(float(args_cli.ramp_elevation_range_m)):.2f} m; "
            f"joint noise=±{abs(float(args_cli.reset_joint_noise_rad)):.3f} rad",
            flush=True,
        )
    controller: KeyboardTeleop | BrowserTeleop | None = None
    browser: BrowserTeleop | None = None

    try:
        obs_dict, _ = env.reset()
        del obs_dict
        if args_cli.browser:
            active_camera = "cab RGB browser stream"
        else:
            active_camera = activate_cab_view() if args_cli.view == "cab" else activate_front_view(raw_env)
        print(f"[teleop] active camera: {active_camera}", flush=True)
        action = torch.zeros((1, 4), device=raw_env.device)
        if args_cli.verify_cab_view:
            if args_cli.randomize_scene:
                current_layout, current_ramp_elevation_m = _sample_and_apply_scene(raw_env, rng)
            with torch.inference_mode():
                for _ in range(3):
                    obs_dict, _, _, _, _ = env.step(action)
                sensor_obs = {} if args_cli.browser else cab_sensor_observations(raw_env)
            if tuple(obs_dict["policy"].shape) != (1, OBS_DIM):
                raise RuntimeError(f"Unexpected policy observation shape: {tuple(obs_dict['policy'].shape)}")
            telemetry = raw_env.load_telemetry()
            telemetry_values = np.asarray(
                [
                    telemetry["bucket_mass_kg"],
                    telemetry["bucket_reaction_force_n"],
                    *telemetry["pressure_proxy_bar"],
                    *telemetry["imu_lin_acc_b"],
                    *telemetry["imu_ang_vel_b"],
                ],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(telemetry_values)):
                raise RuntimeError(f"Load/IMU telemetry contains non-finite values: {telemetry}")
            if args_cli.randomize_scene:
                root_pos = raw_env._truck.data.root_pos_w
                root_pos = root_pos.torch if hasattr(root_pos, "torch") else root_pos
                actual_truck = root_pos[0].detach().cpu().numpy() - raw_env.scene.env_origins[0].detach().cpu().numpy()
                if not np.allclose(actual_truck, current_layout.translation, atol=2.0e-3):
                    raise RuntimeError(
                        f"Randomized truck physics pose mismatch: actual={actual_truck}, "
                        f"expected={current_layout.translation}"
                    )
                deck_pos = raw_env._deck.data.root_pos_w
                deck_pos = deck_pos.torch if hasattr(deck_pos, "torch") else deck_pos
                actual_deck = deck_pos[0].detach().cpu().numpy() - raw_env.scene.env_origins[0].detach().cpu().numpy()
                expected_deck_z = float(POD_CENTER[2]) + current_ramp_elevation_m - float(PLATFORM_ELEVATION)
                if not np.isclose(actual_deck[2], expected_deck_z, atol=2.0e-3):
                    raise RuntimeError(
                        f"Randomized ramp physics pose mismatch: actual deck z={actual_deck[2]:.3f}, "
                        f"expected={expected_deck_z:.3f}"
                    )
                ramp_pos = raw_env._ramp.data.root_pos_w
                ramp_pos = ramp_pos.torch if hasattr(ramp_pos, "torch") else ramp_pos
                actual_ramp = ramp_pos[0].detach().cpu().numpy() - raw_env.scene.env_origins[0].detach().cpu().numpy()
                expected_ramp_z = float(RAMP_CENTER[2]) + current_ramp_elevation_m - float(PLATFORM_ELEVATION)
                if not np.isclose(actual_ramp[2], expected_ramp_z, atol=2.0e-3):
                    raise RuntimeError(
                        f"Randomized ramp physics pose mismatch: actual ramp z={actual_ramp[2]:.3f}, "
                        f"expected={expected_ramp_z:.3f}"
                    )
                actual_elevation_delta = float(
                    raw_env._robot.data.joint_pos.torch[0, raw_env._elevation_joint_id].detach().cpu()
                )
                expected_elevation_delta = current_ramp_elevation_m - float(PLATFORM_ELEVATION)
                if not np.isclose(actual_elevation_delta, expected_elevation_delta, atol=2.0e-3):
                    raise RuntimeError(
                        f"Randomized excavator elevation mismatch: actual delta={actual_elevation_delta:.3f}, "
                        f"expected={expected_elevation_delta:.3f}"
                    )
                print("[teleop] verifying randomized ramp reset persistence...", flush=True)
                with torch.inference_mode():
                    env.reset()
                    obs_dict, _, _, _, _ = env.step(action)
                deck_pos = raw_env._deck.data.root_pos_w
                deck_pos = deck_pos.torch if hasattr(deck_pos, "torch") else deck_pos
                reset_deck_z = float(
                    deck_pos[0, 2].detach().cpu() - raw_env.scene.env_origins[0, 2].detach().cpu()
                )
                if not np.isclose(reset_deck_z, expected_deck_z, atol=2.0e-3):
                    raise RuntimeError(
                        f"Randomized ramp elevation did not survive reset: "
                        f"actual deck z={reset_deck_z:.3f}, expected={expected_deck_z:.3f}"
                    )
            shapes = {name: list(value.shape) for name, value in sensor_obs.items()}
            if args_cli.browser:
                browser_shape = tuple(browser_rgb(raw_env).shape)
                expected_browser_shape = (1, BROWSER_CAM_HEIGHT, BROWSER_CAM_WIDTH, 3)
                if browser_shape != expected_browser_shape:
                    raise RuntimeError(
                        f"Unexpected browser camera shape: {browser_shape}; expected {expected_browser_shape}"
                    )
                shapes["browser_rgb"] = list(browser_shape)
                twin_side = twin_side_rgb(raw_env)
                expected_twin_shape = (1, TWIN_CAM_HEIGHT, TWIN_CAM_WIDTH, 3)
                if tuple(twin_side.shape) != expected_twin_shape:
                    raise RuntimeError(
                        f"Unexpected side camera shape: {tuple(twin_side.shape)}; expected {expected_twin_shape}"
                    )
                shapes["twin_side_rgb"] = list(twin_side.shape)
                side_span = float((twin_side.max() - twin_side.min()).detach().cpu())
                side_std = float(twin_side.float().std().detach().cpu())
                if side_span < 5.0 or side_std < 1.0:
                    raise RuntimeError(
                        f"External side camera is blank: pixel span={side_span:.2f}, std={side_std:.2f}"
                    )
                shapes["twin_side_rgb_stats"] = {"span": side_span, "std": side_std}
                if args_cli.browser_twin_views:
                    twin_top = twin_top_rgb(raw_env)
                    if tuple(twin_top.shape) != expected_twin_shape:
                        raise RuntimeError(
                            f"Unexpected overhead camera shape: {tuple(twin_top.shape)}; "
                            f"expected {expected_twin_shape}"
                        )
                    shapes["twin_top_rgb"] = list(twin_top.shape)
                    top_span = float((twin_top.max() - twin_top.min()).detach().cpu())
                    top_std = float(twin_top.float().std().detach().cpu())
                    if top_span < 5.0 or top_std < 1.0:
                        raise RuntimeError(
                            f"External overhead camera is blank: pixel span={top_span:.2f}, std={top_std:.2f}"
                        )
                    shapes["twin_top_rgb_stats"] = {"span": top_span, "std": top_std}
            print(
                f"[teleop] observation/load sensor verification PASS: policy={[1, OBS_DIM]} cab={shapes} "
                f"telemetry={telemetry}",
                flush=True,
            )
            return
        if args_cli.verify_controls:
            boom_initial = float(raw_env._robot.data.joint_pos.torch[0, raw_env._joint_idx[1]].cpu())

            def hold_boom(rate: float, frames: int) -> tuple[float, float]:
                desired_rate = np.zeros(4, dtype=np.float32)
                desired_rate[1] = float(rate)
                raw_action = action_from_joint_rate(desired_rate, raw_env)
                action.zero_()
                action[0, 1] = float(raw_action[1])
                for _ in range(frames):
                    env.step(action)
                target = float(raw_env._cmd_target[0, 1].detach().cpu())
                actual = float(raw_env._robot.data.joint_pos.torch[0, raw_env._joint_idx[1]].detach().cpu())
                return target, actual

            down_target, boom_down = hold_boom(-float(args_cli.joint_rate), 45)
            reverse_target, reverse_actual = hold_boom(float(args_cli.joint_rate), 1)
            up_target, boom_up = hold_boom(float(args_cli.joint_rate), 44)
            action.zero_()
            before_release = float(raw_env._robot.data.joint_pos.torch[0, raw_env._joint_idx[1]].detach().cpu())
            env.step(action)
            release_target = float(raw_env._cmd_target[0, 1].detach().cpu())
            for _ in range(30):
                env.step(action)
            held_target = float(raw_env._cmd_target[0, 1].detach().cpu())
            held_actual = float(raw_env._robot.data.joint_pos.torch[0, raw_env._joint_idx[1]].detach().cpu())
            print(
                "[teleop] boom verification measurements: "
                f"initial={boom_initial:.6f}, down={boom_down:.6f}, "
                f"reverse-target={reverse_target:.6f}, reverse-actual={reverse_actual:.6f}, "
                f"up-target={up_target:.6f}, up-actual={boom_up:.6f}, "
                f"release-target={release_target:.6f}, held-target={held_target:.6f}, held-actual={held_actual:.6f}",
                flush=True,
            )
            if boom_down >= boom_initial - 0.10:
                raise RuntimeError(f"Boom-down verification failed: initial={boom_initial:.3f}, down={boom_down:.3f}")
            if reverse_target <= down_target or up_target <= reverse_target or boom_up <= boom_down + 0.10:
                raise RuntimeError(
                    "Boom-up verification failed: "
                    f"down_target={down_target:.3f}, reverse={reverse_target:.3f}/{reverse_actual:.3f}, "
                    f"up={up_target:.3f}/{boom_up:.3f}"
                )
            if abs(release_target - before_release) > 1.0e-4:
                raise RuntimeError(
                    "Boom release-stop verification failed: "
                    f"actual before release={before_release:.6f}, release target={release_target:.6f}"
                )
            if abs(held_target - release_target) > 1.0e-5 or abs(held_actual - release_target) > 0.01:
                raise RuntimeError(
                    "Boom idle-hold verification failed: "
                    f"release target={release_target:.6f}, held target={held_target:.6f}, held actual={held_actual:.6f}"
                )
            print(
                "[teleop] boom control verification PASS: "
                f"initial={boom_initial:.3f}, S-down={boom_down:.3f}, "
                f"first-W-target={reverse_target:.3f}, W-up={boom_up:.3f}, "
                f"release-target={release_target:.3f}, held-actual={held_actual:.3f}",
                flush=True,
            )
            return
        if args_cli.browser:
            browser = BrowserTeleop(
                str(args_cli.browser_host),
                int(args_cli.browser_port),
                side_view_enabled=True,
                top_view_enabled=bool(args_cli.browser_twin_views),
            )
            browser.update_telemetry(
                {
                    "collection_enabled": collection_enabled,
                    "collection_successes": successful_episodes,
                    "collection_target": int(args_cli.collection_episodes),
                    "collection_attempts": completed_attempts,
                    "collection_failures": failed_attempts,
                    "collection_last_result": last_result,
                    "collection_last_outcome": last_attempt_outcome,
                    "collection_rejection_reasons": last_rejection_reasons,
                    "collection_last_quality": last_attempt_quality,
                    **_acceptance_telemetry({}, ready=False),
                    **_collision_gate_telemetry(
                        detected=False,
                        collision_steps=0,
                        max_collision_steps=int(args_cli.max_success_collision_steps),
                        minimum_clearance_m=None,
                    ),
                }
            )
            controller = browser
            print(f"[teleop] browser HUD: {browser.url}", flush=True)
            print("[teleop] pressure gauges are estimated actuator-load proxies, not raw chamber pressure", flush=True)
        else:
            controller = KeyboardTeleop()
        stream_frame = 0
        browser_stream_stride = 60 // int(args_cli.browser_stream_hz) if args_cli.browser else 1
        with torch.inference_mode():
            while (
                simulation_app.is_running()
                and not controller.stop_requested
            ):
                if controller.consume_finished():
                    if not collection_enabled:
                        break
                    completed_attempts += 1
                    quality = _assess_collection_capture(rows, trace_rows, dt)
                    attempt_collision_detected = bool(quality["truck_collision_detected"])
                    attempt_collision_steps = int(quality["collision_steps"])
                    attempt_minimum_truck_clearance_m = quality.get("minimum_truck_clearance_m")
                    if bool(quality["capture_ready_for_replay"]):
                        successful_episodes += 1
                        episode_dir = out_dir / f"episode_{successful_episodes:04d}"
                        _write_collection_episode(
                            episode_dir,
                            rows,
                            trace_rows,
                            quality,
                            task_name=task_name,
                            dt=dt,
                            layout=current_layout,
                            ramp_elevation_m=current_ramp_elevation_m,
                            soil_grid=soil_grid,
                            control_smoothing=control_smoothing,
                            action_contract=action_contract,
                            attempt_index=completed_attempts,
                        )
                        last_result = f"saved episode {successful_episodes:04d}"
                        last_attempt_outcome = "saved"
                        last_rejection_reasons = []
                        last_attempt_quality = _collection_hud_quality(quality)
                        print(
                            f"[teleop] SUCCESS [{successful_episodes}/{int(args_cli.collection_episodes)}] "
                            f"attempt={completed_attempts} -> {episode_dir}",
                            flush=True,
                        )
                    else:
                        failed_attempts += 1
                        last_rejection_reasons = [str(item) for item in quality["quality_warnings"]]
                        last_result = "rejected: " + "; ".join(last_rejection_reasons)
                        last_attempt_outcome = "rejected"
                        last_attempt_quality = _collection_hud_quality(quality)
                        print(f"[teleop] REJECTED attempt={completed_attempts}: {last_result}", flush=True)
                    if browser is not None:
                        browser.update_telemetry(
                            {
                                "collection_successes": successful_episodes,
                                "collection_attempts": completed_attempts,
                                "collection_failures": failed_attempts,
                                "collection_last_result": last_result,
                                "collection_last_outcome": last_attempt_outcome,
                                "collection_rejection_reasons": last_rejection_reasons,
                                "collection_last_quality": last_attempt_quality,
                                **_acceptance_telemetry(last_attempt_quality, ready=True),
                                **_collision_gate_telemetry(
                                    detected=attempt_collision_detected,
                                    collision_steps=attempt_collision_steps,
                                    max_collision_steps=int(args_cli.max_success_collision_steps),
                                    minimum_clearance_m=attempt_minimum_truck_clearance_m,
                                ),
                            }
                        )
                    write_json_atomic(
                        out_dir / "collection_progress.json",
                        {
                            "updated_at": datetime.now().isoformat(timespec="seconds"),
                            "target_successes": int(args_cli.collection_episodes),
                            "successful_episodes": successful_episodes,
                            "failed_attempts": failed_attempts,
                            "completed_attempts": completed_attempts,
                            "last_result": last_result,
                            "last_outcome": last_attempt_outcome,
                            "last_rejection_reasons": last_rejection_reasons,
                            "last_quality": last_attempt_quality,
                            "current_scene": {
                                **current_layout.to_dict(),
                                "ramp_elevation_m": float(current_ramp_elevation_m),
                            },
                            "complete": successful_episodes >= int(args_cli.collection_episodes),
                        },
                    )
                    rows.clear()
                    trace_rows.clear()
                    recorded_frame = 0
                    action.zero_()
                    if rate_smoother is not None:
                        rate_smoother.reset()
                    if successful_episodes >= int(args_cli.collection_episodes):
                        break
                    env.reset()
                    continue
                if controller.consume_start():
                    env.reset()
                    attempt_collision_detected = False
                    attempt_collision_steps = 0
                    attempt_minimum_truck_clearance_m = None
                    if collection_enabled:
                        current_layout, current_ramp_elevation_m = _sample_and_apply_scene(raw_env, rng)
                        last_result = (
                            f"attempt {completed_attempts + 1}: {current_layout.side}, "
                            f"x-offset {current_layout.lateral_offset_m:+.2f} m, "
                            f"y-offset {current_layout.longitudinal_offset_m:+.2f} m, "
                            f"yaw {current_layout.yaw_deg:+.1f}°, "
                            f"ramp {current_ramp_elevation_m:.2f} m"
                        )
                        print(f"[teleop] {last_result}", flush=True)
                        if browser is not None:
                            browser.update_telemetry(
                                {
                                    **_acceptance_telemetry({}, ready=False),
                                    **_collision_gate_telemetry(
                                        detected=False,
                                        collision_steps=0,
                                        max_collision_steps=int(args_cli.max_success_collision_steps),
                                        minimum_clearance_m=None,
                                    ),
                                }
                            )
                    recorded_frame = 0
                    rows.clear()
                    trace_rows.clear()
                    action.zero_()
                    if rate_smoother is not None:
                        rate_smoother.reset()
                if controller.consume_reset():
                    env.reset()
                    attempt_collision_detected = False
                    attempt_collision_steps = 0
                    attempt_minimum_truck_clearance_m = None
                    if collection_enabled:
                        current_layout, current_ramp_elevation_m = _sample_and_apply_scene(raw_env, rng)
                        last_result = (
                            "attempt discarded; new randomized scene ready "
                            f"(ramp {current_ramp_elevation_m:.2f} m)"
                        )
                        if browser is not None:
                            browser.update_telemetry(
                                {
                                    **_acceptance_telemetry({}, ready=False),
                                    **_collision_gate_telemetry(
                                        detected=False,
                                        collision_steps=0,
                                        max_collision_steps=int(args_cli.max_success_collision_steps),
                                        minimum_clearance_m=None,
                                    ),
                                }
                            )
                    recorded_frame = 0
                    rows.clear()
                    trace_rows.clear()
                    controller.recording = False
                    controller.capture_finished = False
                    action.zero_()
                    if rate_smoother is not None:
                        rate_smoother.reset()
                    print("[teleop] attempt discarded; reset complete; recording OFF", flush=True)
                    continue

                rate = controller.rates(float(args_cli.swing_rate), float(args_cli.joint_rate))
                if rate_smoother is not None:
                    rate = rate_smoother.update(rate, dt)
                action_np = action_from_joint_rate(rate, raw_env)
                action[:] = torch.as_tensor(action_np[None, :], device=raw_env.device, dtype=torch.float32)
                _, rew, _, _, _ = env.step(action)
                state = raw_env.states[0]
                if controller.recording:
                    previous_collision_detected = attempt_collision_detected
                    attempt_collision_steps = max(attempt_collision_steps, int(state.collision_steps))
                    attempt_collision_detected = bool(
                        attempt_collision_detected or state.truck_collision or attempt_collision_steps > 0
                    )
                    clearance_m = float(state.truck_signed_distance_m)
                    if np.isfinite(clearance_m):
                        attempt_minimum_truck_clearance_m = (
                            clearance_m
                            if attempt_minimum_truck_clearance_m is None
                            else min(attempt_minimum_truck_clearance_m, clearance_m)
                        )
                    if (
                        bool(args_cli.enable_collision_gate)
                        and attempt_collision_detected
                        and not previous_collision_detected
                    ):
                        gate_limit = int(args_cli.max_success_collision_steps)
                        gate_status = (
                            "attempt will be rejected"
                            if attempt_collision_steps > gate_limit
                            else f"{attempt_collision_steps}/{gate_limit} allowed collision steps used"
                        )
                        print(
                            f"[teleop] WARNING: truck collision detected; {gate_status}",
                            flush=True,
                        )

                if browser is not None and stream_frame % browser_stream_stride == browser_stream_stride - 1:
                    frame_rgb = browser_rgb(raw_env)[0].detach().cpu().numpy()
                    ok, encoded = cv2.imencode(
                        ".jpg",
                        cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90],
                    )
                    twin_side = twin_side_rgb(raw_env)[0].detach().cpu().numpy()
                    side_ok, side_encoded = cv2.imencode(
                        ".jpg",
                        cv2.cvtColor(twin_side, cv2.COLOR_RGB2BGR),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90],
                    )
                    top_encoded = None
                    views_ok = bool(side_ok)
                    if args_cli.browser_twin_views:
                        twin_top = twin_top_rgb(raw_env)[0].detach().cpu().numpy()
                        top_ok, top_encoded = cv2.imencode(
                            ".jpg",
                            cv2.cvtColor(twin_top, cv2.COLOR_RGB2BGR),
                            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
                        )
                        views_ok = bool(views_ok and top_ok)
                    if ok and views_ok:
                        telemetry = raw_env.load_telemetry()
                        telemetry["side_view_enabled"] = True
                        telemetry["top_view_enabled"] = bool(args_cli.browser_twin_views)
                        telemetry["hydraulic_limits_enabled"] = bool(args_cli.enforce_hydraulic_limits)
                        telemetry["collection_enabled"] = collection_enabled
                        telemetry["collection_successes"] = successful_episodes
                        telemetry["collection_target"] = int(args_cli.collection_episodes)
                        telemetry["collection_attempts"] = completed_attempts
                        telemetry["collection_failures"] = failed_attempts
                        telemetry["collection_last_result"] = last_result
                        telemetry["collection_last_outcome"] = last_attempt_outcome
                        telemetry["collection_rejection_reasons"] = last_rejection_reasons
                        telemetry["collection_last_quality"] = last_attempt_quality
                        telemetry.update(
                            _collision_gate_telemetry(
                                detected=attempt_collision_detected,
                                collision_steps=attempt_collision_steps,
                                max_collision_steps=int(args_cli.max_success_collision_steps),
                                minimum_clearance_m=attempt_minimum_truck_clearance_m,
                            )
                        )
                        if controller.recording:
                            live_acceptance = retention_metrics(rows)
                            # Live spillage begins only after DIG. Material
                            # still in the bucket remains accounted for during
                            # CARRY/DUMP; the final quality gate separately
                            # requires it to have reached the bed.
                            acceptance_ready = bool(
                                controller.phase in {"carry", "dump", "return"}
                                and float(live_acceptance["bucket_load_reference_kg"]) > 1.0e-6
                            )
                        else:
                            # The latest attempt already has its own rejection
                            # panel. Do not reuse it as the next cycle's live
                            # gauge while STANDBY/DIG is waiting to begin.
                            live_acceptance = {}
                            acceptance_ready = False
                        telemetry.update(
                            _acceptance_telemetry(
                                live_acceptance,
                                ready=acceptance_ready,
                                in_progress=bool(controller.recording),
                            )
                        )
                        browser.publish(
                            encoded.tobytes(),
                            telemetry,
                            side_encoded.tobytes(),
                            top_encoded.tobytes() if top_encoded is not None else None,
                        )
                stream_frame += 1

                if controller.recording:
                    base = _row(
                        recorded_frame,
                        recorded_frame * dt,
                        controller.phase,
                        raw_env,
                        rate,
                        action_np,
                    )
                    rows.append(base)
                    s = raw_env.states[0]
                    trace = {
                        **base,
                        "reward": float(rew[0].detach().cpu().item()),
                        "collision_steps": int(s.collision_steps),
                        "truck_collision": int(bool(s.truck_collision)),
                        "truck_contact_force_n": float(s.truck_contact_force_n),
                        "truck_clearance_m": float(s.truck_signed_distance_m),
                        "over_bed": int(bool(s.over_bed)),
                        "in_material": int(bool(s.in_material)),
                        "bucket_low_z": float(s.bucket_low[2]),
                        "peak_load": int(s.peak_load),
                        "peak_bed": int(s.peak_bed),
                    }
                    trace_rows.append(trace)
                    recorded_frame += 1
                    if recorded_frame >= max_frames:
                        controller.recording = False
                        controller.capture_finished = True
                        print("[teleop] maximum recording duration reached; validating attempt", flush=True)
    finally:
        if controller is not None:
            controller.close()
        env.close()

    if collection_enabled:
        print(
            f"[teleop] collection stopped: {successful_episodes}/{int(args_cli.collection_episodes)} "
            f"successful, {failed_attempts} rejected -> {out_dir}",
            flush=True,
        )
        return

    if not rows:
        print("[teleop] no frames recorded; no output was created", flush=True)
        return

    ref_fields = [
        "frame",
        "time_s",
        "phase",
        "target_swing",
        "target_boom",
        "target_stick",
        "target_bucket",
        "actual_swing",
        "actual_boom",
        "actual_stick",
        "actual_bucket",
        "error_swing",
        "error_boom",
        "error_stick",
        "error_bucket",
        "effort_swing_nm",
        "effort_boom_nm",
        "effort_stick_nm",
        "effort_bucket_nm",
        "bucket_x",
        "bucket_y",
        "bucket_z",
        "load",
        "bucket_mass_kg",
        "delivered_mass_kg",
        "bucket_reaction_force_n",
        "pressure_boom_proxy_bar",
        "pressure_stick_proxy_bar",
        "pressure_bucket_proxy_bar",
        "bed",
        "high_heap",
    ]
    trace_fields = ref_fields + [
        "reward",
        "collision_steps",
        "truck_collision",
        "truck_clearance_m",
        "over_bed",
        "in_material",
        "bucket_low_z",
        "peak_load",
        "peak_bed",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "reference.csv", rows, ref_fields)
    _write_csv(out_dir / "reward_trace.csv", trace_rows, trace_fields)
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": "data_pipeline/mathscavator9000/teleop/teleop_collect.py",
        "task": task_name,
        "joint_names": JOINT_NAMES,
        "observation_schema_version": OBS_SCHEMA_VERSION,
        "target_observation_dim": OBS_DIM,
        "target_observation_names": list(OBS_NAMES),
        "action_schema_version": int(action_contract["schema_version"]),
        "action_contract": action_contract,
        "dt": dt,
        "rows": len(rows),
        "trace_rows": len(trace_rows),
        "duration_s": float(max(len(rows) - 1, 0) * dt),
        "viewport": "browser_cab" if args_cli.browser else str(args_cli.view),
        "control_smoothing": control_smoothing,
        "scene_randomization": {
            **current_layout.to_dict(),
            "ramp_elevation_m": float(current_ramp_elevation_m),
            "pile_shape": "fixed",
            "pile_dynamics": "fixed",
            "ramp_pitch": "fixed",
            "ramp_visual_appearance": "fixed",
        },
        "controls": {
            "swing": "A/D",
            "boom": "W/S or Up/Down",
            "stick": "Q/E",
            "bucket": "F/R",
            "record": "T starts and finishes one contiguous capture",
            "reset": "X discards the current attempt and resets",
            "stop": "Esc",
            "phase": "1/2/3/4",
        },
        "soil_grid": soil_grid,
    }
    write_json_atomic(out_dir / "metadata.json", metadata)
    error_keys = [f"error_{joint}" for joint in ("swing", "boom", "stick", "bucket")]
    errors = np.asarray([[float(row[key]) for key in error_keys] for row in rows], dtype=np.float64)
    telemetry_keys = [
        "bucket_mass_kg",
        "delivered_mass_kg",
        "bucket_reaction_force_n",
        "pressure_boom_proxy_bar",
        "pressure_stick_proxy_bar",
        "pressure_bucket_proxy_bar",
        *error_keys,
    ]
    finite = bool(
        np.all(np.isfinite(np.asarray([[float(row[key]) for key in telemetry_keys] for row in rows], dtype=np.float64)))
    )
    peak_bed = max(int(row["bed"]) for row in rows)
    collision_steps = max(int(row["collision_steps"]) for row in trace_rows)
    truck_collision_detected = bool(
        collision_steps > 0 or any(bool(int(row.get("truck_collision", 0))) for row in trace_rows)
    )
    minimum_truck_clearance_m = min(float(row["truck_clearance_m"]) for row in trace_rows)
    warnings = []
    if not finite:
        warnings.append("capture contains NaN or infinite telemetry")
    final_delivered_mass_kg = float(rows[-1]["delivered_mass_kg"])
    if final_delivered_mass_kg < float(args_cli.min_success_delivered_mass_kg):
        warnings.append(
            f"retained bed mass {final_delivered_mass_kg:.1f} kg "
            f"< {float(args_cli.min_success_delivered_mass_kg):.1f} kg"
        )
    if bool(args_cli.enable_collision_gate) and collision_steps > int(args_cli.max_success_collision_steps):
        warnings.append(
            f"truck collision: {collision_steps} steps > {int(args_cli.max_success_collision_steps)}"
        )
    if len(rows) * dt < 5.0:
        warnings.append("recording is shorter than five seconds")
    quality = {
        "capture_ready_for_replay": bool(not warnings),
        "quality_warnings": warnings,
        "frames": len(rows),
        "duration_s": float(len(rows) * dt),
        "finite_telemetry": finite,
        "peak_load_count": max(int(row["load"]) for row in rows),
        "peak_bucket_mass_kg": max(float(row["bucket_mass_kg"]) for row in rows),
        "peak_bed_count": peak_bed,
        "final_delivered_mass_kg": final_delivered_mass_kg,
        "min_success_delivered_mass_kg": float(args_cli.min_success_delivered_mass_kg),
        "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
        "success_metric": SUCCESS_METRIC_NAME,
        "collision_steps": collision_steps,
        "truck_collision_detected": truck_collision_detected,
        "collision_gate_enabled": bool(args_cli.enable_collision_gate),
        "minimum_truck_clearance_m": minimum_truck_clearance_m,
        "collision_clearance_threshold_m": float(TRUCK_COLLISION_CLEARANCE_M),
        "max_collision_steps_allowed": int(args_cli.max_success_collision_steps),
        "collision_detector": "physx_contact_force_with_proximity_corroboration_v4",
        "target_tracking_error_rad": {
            joint: {
                "median": float(np.median(np.abs(errors[:, index]))),
                "p95": float(np.percentile(np.abs(errors[:, index]), 95)),
                "max": float(np.max(np.abs(errors[:, index]))),
            }
            for index, joint in enumerate(("swing", "boom", "stick", "bucket"))
        },
        "pressure_saturation_fraction": {
            joint: float(
                np.mean(
                    np.asarray([float(row[f"pressure_{joint}_proxy_bar"]) for row in rows])
                    >= 0.99 * pressure_proxy_max_bar[index]
                )
            )
            for index, joint in enumerate(("boom", "stick", "bucket"))
        },
    }
    write_json_atomic(out_dir / "quality_report.json", quality)
    print(f"[teleop] wrote {len(rows)} recorded frames -> {out_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
