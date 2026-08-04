"""Experimental Isaac Lab Mimic generation bridge for the DirectRL excavator.

This script uses Isaac Lab Mimic's real DataGenInfoPool, object-relative
subtask transformation, waypoint stitching, and DataGenerator.  A lightweight
adapter exposes the bucket pivot as an end effector and converts Mimic target
positions to swing/boom/stick actions through damped least-squares Jacobian IK.
Bucket curl is carried in Mimic's gripper-action channel.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
sys.path.insert(0, str(ROOT))

# Import h5py before Kit. Kit ships another HDF5 DLL and the first one loaded
# wins on Windows.
import h5py  # noqa: E402, F401
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
    SUCCESS_METRIC_NAME,
    SUCCESS_METRIC_SCHEMA_VERSION,
)
from data_pipeline.mathscavator9000.dataset_paths import WORK_PRIVILEGED_STATE_ROOT  # noqa: E402

DEFAULT_INPUT = WORK_PRIVILEGED_STATE_ROOT / "excavator_mimic_source.hdf5"
DEFAULT_RESULT = WORK_PRIVILEGED_STATE_ROOT / "isaac_mimic_smoke_result.json"
from data_pipeline.mathscavator9000.mimic.mimic_completion import (  # noqa: E402
    RETURN_PHASE_CODE,
    infer_return_phase_completion,
    return_phase_completed,
    return_phase_performed,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one or more Isaac Lab Mimic excavator trials.")
    parser.add_argument("--task_config", type=str, default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT))
    parser.add_argument("--result", type=str, default=str(DEFAULT_RESULT))
    parser.add_argument("--num_trials", type=int, default=1, help="Maximum number of generation attempts.")
    parser.add_argument(
        "--num_successes",
        type=int,
        default=0,
        help="Stop after this many accepted episodes; zero runs every requested trial.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional BC-ready HDF5 containing accepted generated episodes.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default="",
        help=(
            "Seed the output with accepted episodes from this BC-ready HDF5. "
            "When --enable_collision_gate is set, collision-marked seed episodes are filtered out."
        ),
    )
    parser.add_argument(
        "--infer_legacy_return_completion",
        action="store_true",
        help=(
            "When a resume episode predates explicit return metadata, infer its "
            "RETURN duration from recorded physical trajectory arrays. The inferred "
            "decision and step count are written into the new output metadata."
        ),
    )
    parser.add_argument(
        "--restore_legacy_geometry_collisions",
        action="store_true",
        help=(
            "Reclassify legacy geometry-envelope flags in --resume_from as proximity only: "
            "preserve their count in metadata, clear obs[26], and undo the old reward penalty."
        ),
    )
    parser.add_argument("--valid_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--test_stones", action="store_true", help="Use 100 stones for a fast integration test.")
    parser.add_argument(
        "--enable_collision_gate",
        action="store_true",
        help="Reject generated episodes with detected truck collision steps.",
    )
    parser.add_argument(
        "--collision_free_sources_only",
        action="store_true",
        help="Use only source demonstrations whose teleop quality report has zero collision steps.",
    )
    parser.add_argument(
        "--truck_layout",
        choices=("default", "left", "right", "random"),
        default="default",
        help="Truck layout used for generated trials.",
    )
    parser.add_argument(
        "--target_left_successes",
        type=int,
        default=0,
        help="Accepted left-truck quota. Set together with --target_right_successes.",
    )
    parser.add_argument(
        "--target_right_successes",
        type=int,
        default=0,
        help="Accepted right-truck quota. Set together with --target_left_successes.",
    )
    parser.add_argument(
        "--ramp_elevation_range_m",
        type=float,
        default=0.25,
        help="Symmetric per-attempt ramp/platform elevation range around nominal (default: +/-0.25 m).",
    )
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=10,
        help="Atomically refresh the output HDF5 after this many newly accepted episodes; zero disables.",
    )
    parser.add_argument("--interpolation_steps", type=int, default=5)
    parser.add_argument("--action_noise", type=float, default=0.0)
    parser.add_argument(
        "--min_success_delivered_mass_kg",
        type=float,
        default=MIN_SUCCESS_DELIVERED_MASS_KG,
        help="Minimum retained bed mass for subtask completion and success (default: 500 kg).",
    )
    parser.add_argument(
        "--source_demo_key",
        type=str,
        default="",
        help="Optional exported source demo key (for example demo_1) for deterministic diagnostics.",
    )
    parser.add_argument(
        "--action_repeat",
        type=int,
        default=1,
        help="Minimum 10 Hz control steps used at each Mimic Cartesian waypoint.",
    )
    parser.add_argument(
        "--max_action_repeat",
        type=int,
        default=1,
        help="Maximum settling steps per waypoint; keep at one for compact BC episodes.",
    )
    parser.add_argument(
        "--settle_tolerance_m",
        type=float,
        default=0.25,
        help="Advance to the next Mimic waypoint after reaching this position error.",
    )
    parser.add_argument(
        "--max_episode_s",
        type=float,
        default=25.0,
        help="Hard cap on recorded 10 Hz environment motion per generated episode.",
    )
    parser.add_argument(
        "--min_return_s",
        type=float,
        default=1.0,
        help=(
            "Minimum physically executed RETURN motion required before an episode "
            "can be successful (default: 1.0 s)."
        ),
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import DataGenConfig, MimicEnvCfg, SubTaskConfig  # noqa: E402
from isaaclab_mimic.datagen.data_generator import DataGenerator  # noqa: E402
from isaaclab_mimic.datagen.datagen_info_pool import DataGenInfoPool  # noqa: E402

from data_pipeline.common.config_utils import load_task_config, write_json_atomic  # noqa: E402
from data_pipeline.common.rollout_log import RolloutRecorder  # noqa: E402
from data_pipeline.mathscavator9000.mimic.isaac_mimic_source import EEF_NAME  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import (  # noqa: E402
    action_delta_per_control_step,
    make_replay_env,
    solve_action,
)
from data_pipeline.mathscavator9000.transforms.dataset_io import DemoRecord, DemoWriter  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout, sample_truck_layout  # noqa: E402
from robots.mathscavator9000.constants import (  # noqa: E402
    JOINT_LOWER,
    JOINT_UPPER,
    OBS_NAMES,
    OBS_SCHEMA_VERSION,
    PIT_CENTER,
    PLATFORM_ELEVATION,
    action_schema_version,
)
from robots.mathscavator9000.ramp_layout import (  # noqa: E402
    sample_ramp_elevation,
    validate_ramp_elevation_range,
)


def _tensor(value):
    return value.torch if hasattr(value, "torch") else value


def _make_subtask(
    object_ref: str,
    term_signal: str | None,
    *,
    interpolation_steps: int,
    action_noise: float,
) -> SubTaskConfig:
    cfg = SubTaskConfig()
    cfg.object_ref = object_ref
    cfg.subtask_term_signal = term_signal
    cfg.selection_strategy = "random"
    cfg.first_subtask_start_offset_range = (0, 0)
    cfg.subtask_term_offset_range = (0, 0)
    cfg.num_interpolation_steps = int(interpolation_steps)
    cfg.num_fixed_steps = 0
    cfg.action_noise = float(action_noise)
    return cfg


def make_mimic_cfg(interpolation_steps: int, action_noise: float, seed: int) -> MimicEnvCfg:
    cfg = MimicEnvCfg()
    datagen = DataGenConfig()
    datagen.name = "excavator"
    datagen.seed = int(seed)
    datagen.generation_num_trials = 1
    datagen.generation_guarantee = False
    datagen.generation_select_src_per_subtask = False
    datagen.generation_select_src_per_arm = False
    datagen.generation_transform_first_robot_pose = False
    datagen.use_skillgen = False
    cfg.datagen_config = datagen
    cfg.subtask_configs = {
        EEF_NAME: [
            _make_subtask(
                "pile",
                "dig_done",
                interpolation_steps=interpolation_steps,
                action_noise=action_noise,
            ),
            _make_subtask(
                "truck",
                "dump_done",
                interpolation_steps=interpolation_steps,
                action_noise=action_noise,
            ),
            _make_subtask(
                "pile",
                None,
                interpolation_steps=interpolation_steps,
                action_noise=action_noise,
            ),
        ]
    }
    cfg.task_constraint_configs = []
    return cfg


def _source_demo_keys_for_side(input_path: Path, side: str | None) -> list[str] | None:
    """Select source demos whose recorded truck is on the generated side."""

    if side is None:
        return None
    expected_negative = side == "left"
    selected: list[str] = []
    with h5py.File(input_path, "r") as hdf5_file:
        for demo_name, demo in hdf5_file["data"].items():
            truck_x = float(demo["obs/datagen_info/object_pose/truck"][0, 0, 3])
            if (truck_x < 0.0) == expected_negative:
                selected.append(str(demo_name))
    if not selected:
        raise RuntimeError(f"No Isaac Mimic source demonstrations are available for truck side {side!r}")
    return sorted(selected)


def _collision_free_source_keys(input_path: Path, demo_keys: list[str]) -> list[str]:
    """Keep source demos whose adjacent teleop quality report records no collision."""

    selected: list[str] = []
    with h5py.File(input_path, "r") as hdf5_file:
        for demo_key in demo_keys:
            demo = hdf5_file["data"][demo_key]
            source = Path(str(_decode_hdf5_attr(demo.attrs.get("source", ""))))
            quality_path = source.with_name("quality_report.json")
            if not quality_path.is_file():
                continue
            with quality_path.open("r", encoding="utf-8") as stream:
                quality = json.load(stream)
            if int(quality.get("collision_steps", -1)) == 0:
                selected.append(demo_key)
    if not selected:
        raise RuntimeError("No collision-free source demonstrations matched the requested source pool")
    return selected


class _RecorderStub:
    """The generator requires recorder lifecycle hooks even for a smoke run."""

    def reset(self, env_ids=None) -> None:
        del env_ids

    def set_success_to_episodes(self, env_ids, success) -> None:
        del env_ids, success

    def export_episodes(self, env_ids=None) -> None:
        del env_ids


class ExcavatorMimicBridge:
    """Duck-typed Isaac Lab Mimic environment backed by ExcavatorDigEnv."""

    def __init__(
        self,
        gym_env,
        mimic_cfg: MimicEnvCfg,
        *,
        seed: int,
        truck_layout_mode: str,
        ramp_elevation_range_m: float,
        action_repeat: int,
        max_action_repeat: int,
        settle_tolerance_m: float,
        min_success_delivered_mass_kg: float,
        enable_collision_gate: bool,
        max_episode_steps: int,
        min_return_steps: int,
    ):
        self.gym_env = gym_env
        self.raw_env = gym_env.unwrapped
        self.cfg = mimic_cfg
        self.device = self.raw_env.device
        self.num_envs = int(self.raw_env.num_envs)
        self.scene = self.raw_env.scene
        self.sim = self.raw_env.sim
        self.action_space = self.gym_env.action_space
        self.recorder_manager = _RecorderStub()
        self._rng = np.random.default_rng(int(seed))
        self._truck_layout_mode = str(truck_layout_mode)
        self._forced_truck_side: str | None = None
        self._ramp_elevation_range_m = validate_ramp_elevation_range(ramp_elevation_range_m)
        self._action_repeat = int(action_repeat)
        self._max_action_repeat = int(max_action_repeat)
        self._settle_tolerance_m = float(settle_tolerance_m)
        self._min_success_delivered_mass_kg = float(min_success_delivered_mass_kg)
        self._enable_collision_gate = bool(enable_collision_gate)
        self._max_episode_steps = int(max_episode_steps)
        self._min_return_steps = int(min_return_steps)
        if self._min_return_steps <= 0:
            raise ValueError("min_return_steps must be positive")
        self.current_layout = TruckLayout()
        self.current_ramp_elevation_m = float(self.raw_env.ramp_elevation())
        self._peak_bucket_mass = np.zeros(self.num_envs, dtype=np.float32)
        self._carry_bucket_mass = np.zeros(self.num_envs, dtype=np.float32)
        self._baseline_bed_mass = np.zeros(self.num_envs, dtype=np.float32)
        self._actions: list[list[float]] = []
        self._target_positions: list[list[float]] = []
        self._target_errors_m: list[float] = []
        self._bucket_positions: list[list[float]] = []
        self._bucket_masses_kg: list[float] = []
        self._truck_contact_forces_n: list[float] = []
        self._bed_counts: list[int] = []
        self._over_bed: list[bool] = []
        self._joint_positions: list[list[float]] = []
        self._last_target_pose: torch.Tensor | None = None
        self._last_gripper_action: torch.Tensor | None = None
        self._phase_code = 0
        self._current_phase_code = 0
        self._return_steps_executed = 0
        self._rollout_recorder: RolloutRecorder | None = None
        self._last_step_result = None
        self._collision_aborted = False

    def _sample_layout(self) -> TruckLayout:
        if self._truck_layout_mode == "random":
            sides = (
                (self._forced_truck_side,)
                if self._forced_truck_side in {"left", "right"}
                else ("left", "right")
            )
            return sample_truck_layout(self._rng, sides=sides)
        if self._truck_layout_mode == "right":
            return TruckLayout(side="right")
        return TruckLayout(side="left")

    def force_next_truck_side(self, side: str | None) -> None:
        if side is not None and side not in {"left", "right"}:
            raise ValueError(f"truck side must be left, right, or None; got {side!r}")
        self._forced_truck_side = side

    def reset(self, env_ids=None):
        if env_ids is not None:
            ids = [int(value) for value in torch.as_tensor(env_ids).detach().cpu().tolist()]
            if ids != list(range(self.num_envs)):
                self.raw_env._reset_idx(torch.as_tensor(ids, device=self.device, dtype=torch.long))
            else:
                self.gym_env.reset()
        else:
            self.gym_env.reset()
        self.current_ramp_elevation_m = sample_ramp_elevation(
            self._rng,
            range_m=self._ramp_elevation_range_m,
        )
        self.raw_env.set_ramp_elevation(self.current_ramp_elevation_m)
        self.current_layout = self._sample_layout()
        self.raw_env.set_truck_layout(self.current_layout)
        self._peak_bucket_mass[:] = 0.0
        self._carry_bucket_mass[:] = 0.0
        self._baseline_bed_mass[:] = [float(state.delivered_mass_kg) for state in self.raw_env.states]
        self._actions.clear()
        self._target_positions.clear()
        self._target_errors_m.clear()
        self._bucket_positions.clear()
        self._bucket_masses_kg.clear()
        self._truck_contact_forces_n.clear()
        self._bed_counts.clear()
        self._over_bed.clear()
        self._joint_positions.clear()
        self._last_target_pose = None
        self._last_gripper_action = None
        self._phase_code = 0
        self._current_phase_code = 0
        self._return_steps_executed = 0
        self._rollout_recorder = RolloutRecorder(self.raw_env._get_observations())
        self._last_step_result = None
        self._collision_aborted = False

    def step(self, actions: torch.Tensor):
        if self._collision_aborted or len(self._actions) >= self._max_episode_steps:
            if self._last_step_result is None:
                raise RuntimeError("Mimic episode cap reached before the first environment step")
            return self._last_step_result
        actions = actions.to(device=self.device, dtype=torch.float32)
        result = None
        for repeat_index in range(self._max_action_repeat):
            if len(self._actions) >= self._max_episode_steps:
                break
            if repeat_index > 0:
                if self._last_target_pose is None or self._last_gripper_action is None:
                    raise RuntimeError("Mimic action repeat has no pending end-effector target")
                repeated = self.target_eef_pose_to_action(
                    {EEF_NAME: self._last_target_pose},
                    {EEF_NAME: self._last_gripper_action},
                    action_noise_dict=None,
                    env_id=0,
                )
                actions = repeated.unsqueeze(0)
            result = self.gym_env.step(actions)
            self._last_step_result = result
            self._actions.append(actions[0].detach().cpu().tolist())
            if self._current_phase_code >= RETURN_PHASE_CODE:
                self._return_steps_executed += 1
            if self._rollout_recorder is None:
                raise RuntimeError("Mimic rollout recorder was not initialized by reset")
            observations, rewards, _, _, _ = result
            self._rollout_recorder.append(observations, rewards, actions, self.raw_env)
            for env_id, state in enumerate(self.raw_env.states):
                self._peak_bucket_mass[env_id] = max(
                    float(self._peak_bucket_mass[env_id]),
                    float(state.bucket_mass_kg),
                )
                if self._phase_code == 1:
                    # Contact reporting can trail the first CARRY command by a
                    # few physics steps. Track the carried payload throughout
                    # CARRY, then freeze it as soon as DUMP begins.
                    self._carry_bucket_mass[env_id] = max(
                        float(self._carry_bucket_mass[env_id]),
                        float(state.bucket_mass_kg),
                    )
            state = self.raw_env.states[0]
            self._bucket_positions.append([float(value) for value in state.bucket_pos])
            self._bucket_masses_kg.append(float(state.bucket_mass_kg))
            self._truck_contact_forces_n.append(float(state.truck_contact_force_n))
            self._bed_counts.append(int(state.in_bed))
            self._over_bed.append(bool(state.over_bed))
            joint_pos = _tensor(self.raw_env._robot.data.joint_pos)[0, self.raw_env._joint_idx]
            self._joint_positions.append(joint_pos.detach().cpu().tolist())
            if self._enable_collision_gate and any(
                int(item.collision_steps) > 0 for item in self.raw_env.states
            ):
                # A gated trial can never recover after its first collision.
                # Stop advancing physics while allowing DataGenerator to drain
                # its remaining waypoint calls against the cached step result.
                self._collision_aborted = True
                break
            current_position = self.get_robot_eef_pose(EEF_NAME, env_ids=[0])[0, :3, 3]
            target_error = float(torch.linalg.norm(self._last_target_pose[:3, 3] - current_position))
            if repeat_index + 1 >= self._action_repeat and target_error <= self._settle_tolerance_m:
                break
        if result is None:
            if self._last_step_result is None:
                raise RuntimeError("Mimic step produced no environment result")
            return self._last_step_result
        return result

    def get_robot_eef_pose(self, eef_name: str, env_ids=None) -> torch.Tensor:
        if eef_name != EEF_NAME:
            raise KeyError(f"Unknown excavator end effector: {eef_name}")
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        body_pos_w = _tensor(self.raw_env._robot.data.body_link_pos_w)[ids, self.raw_env._bucket_id, :]
        local_pos = body_pos_w - self.scene.env_origins[ids]
        poses = torch.eye(4, device=self.device, dtype=torch.float32).repeat(ids.numel(), 1, 1)
        poses[:, :3, 3] = local_pos
        return poses

    def get_object_poses(self, env_ids=None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        count = int(ids.numel())
        pile = torch.eye(4, device=self.device, dtype=torch.float32).repeat(count, 1, 1)
        pile[:, :3, 3] = torch.as_tensor(PIT_CENTER, device=self.device, dtype=torch.float32)
        truck = torch.eye(4, device=self.device, dtype=torch.float32).repeat(count, 1, 1)
        truck[:, :3, 3] = torch.as_tensor(
            self.current_layout.dump_point,
            device=self.device,
            dtype=torch.float32,
        )
        yaw = float(self.current_layout.yaw_rad)
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        truck[:, 0, 0] = c
        truck[:, 0, 1] = -s
        truck[:, 1, 0] = s
        truck[:, 1, 1] = c
        return {"pile": pile, "truck": truck}

    def actions_to_gripper_actions(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        if actions.shape[-1] != 8:
            raise ValueError(
                "Excavator Mimic source actions must contain four normalized joint posture values "
                "three source-position values, and one phase code; "
                f"got shape {tuple(actions.shape)}"
            )
        return {EEF_NAME: actions}

    def _linear_bucket_jacobian(self, env_id: int) -> torch.Tensor:
        jacobians = _tensor(self.raw_env._robot.data.body_link_jacobian_w)
        # Fixed-base PhysX Jacobians omit the root body. Floating-base
        # Jacobians include it.
        body_index = int(self.raw_env._bucket_id)
        if int(jacobians.shape[1]) == int(self.raw_env._robot.num_bodies) - 1:
            body_index -= 1
        base_dofs = int(getattr(self.raw_env._robot, "num_base_dofs", 0))
        columns = torch.as_tensor(
            [base_dofs + int(joint_id) for joint_id in self.raw_env._joint_ids[:3]],
            device=self.device,
            dtype=torch.long,
        )
        return jacobians[int(env_id), body_index, :3, :][:, columns]

    def target_eef_pose_to_action(
        self,
        target_eef_pose_dict: dict,
        gripper_action_dict: dict,
        action_noise_dict: dict | None = None,
        env_id: int = 0,
    ) -> torch.Tensor:
        target_pose = target_eef_pose_dict[EEF_NAME]
        self._last_target_pose = target_pose.detach().clone()
        self._last_gripper_action = torch.as_tensor(
            gripper_action_dict[EEF_NAME],
            device=self.device,
            dtype=torch.float32,
        ).detach().clone()
        target_position = target_pose[:3, 3]
        current_position = self.get_robot_eef_pose(EEF_NAME, env_ids=[env_id])[0, :3, 3]
        error = target_position - current_position
        self._target_positions.append(target_position.detach().cpu().tolist())
        self._target_errors_m.append(float(torch.linalg.norm(error).detach().cpu()))

        jacobian = self._linear_bucket_jacobian(env_id)
        damping = 0.08
        identity = torch.eye(3, device=self.device, dtype=torch.float32)
        payload = self._last_gripper_action.flatten()
        if payload.numel() != 8:
            raise ValueError(f"Expected eight-value excavator Mimic posture payload; got {payload.numel()}")
        normalized_posture = torch.clamp(payload[:4], -1.0, 1.0)
        joint_lower = torch.as_tensor(JOINT_LOWER, device=self.device, dtype=torch.float32)
        joint_upper = torch.as_tensor(JOINT_UPPER, device=self.device, dtype=torch.float32)
        expert_posture = joint_lower + 0.5 * (normalized_posture + 1.0) * (joint_upper - joint_lower)
        source_position = payload[4:7]
        phase_code = int(round(float(payload[7].detach().cpu())))
        if phase_code >= 1 and self._phase_code < 1:
            # Start the acceptance window at DIG->CARRY. The step loop keeps
            # this reference current during CARRY to absorb delayed contact
            # reporting, then freezes it when DUMP begins.
            self._carry_bucket_mass[env_id] = float(self.raw_env.states[env_id].bucket_mass_kg)
        self._phase_code = max(self._phase_code, phase_code)
        self._current_phase_code = phase_code
        object_frame_displacement = target_position - source_position
        posture_correction = jacobian.T @ torch.linalg.solve(
            jacobian @ jacobian.T + (damping**2) * identity,
            object_frame_displacement,
        )
        posture_correction = torch.clamp(posture_correction, -0.20, 0.20)
        posture_goal = expert_posture.clone()
        posture_goal[:3] += posture_correction

        actual = _tensor(self.raw_env._robot.data.joint_pos)[env_id, self.raw_env._joint_idx]
        joint_delta = posture_goal[:3] - actual[:3]
        # Stay within both the configured command-rate envelope and the
        # anti-windup tracking window. This does not assume an unverified USD
        # articulation velocity limit.
        step_limit = 0.9 * torch.minimum(
            action_delta_per_control_step(self.raw_env),
            self.raw_env._max_target_error,
        )
        joint_delta = torch.clamp(joint_delta, min=-step_limit[:3], max=step_limit[:3])
        desired_target = self.raw_env._cmd_target[env_id].clone()
        desired_target[:3] = actual[:3] + joint_delta
        desired_target[3] = posture_goal[3]
        raw_action = solve_action(desired_target.unsqueeze(0), self.raw_env)[0]
        if action_noise_dict is not None:
            noise = float(action_noise_dict.get(EEF_NAME, 0.0))
            if noise > 0.0:
                raw_action[:3] += noise * torch.randn_like(raw_action[:3])
        return torch.clamp(raw_action, -1.0, 1.0)

    def action_to_target_eef_pose(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        poses = self.get_robot_eef_pose(EEF_NAME)
        jacobians = torch.stack([self._linear_bucket_jacobian(i) for i in range(self.num_envs)], dim=0)
        filtered_delta = action[:, :3] * action_delta_per_control_step(self.raw_env)[:3]
        poses[:, :3, 3] += torch.bmm(jacobians, filtered_delta.unsqueeze(-1)).squeeze(-1)
        return {EEF_NAME: poses}

    def get_subtask_term_signals(self, env_ids=None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            ids = range(self.num_envs)
        else:
            ids = [int(value) for value in torch.as_tensor(env_ids).detach().cpu().tolist()]
        dig_done = []
        dump_done = []
        for env_id in ids:
            state = self.raw_env.states[env_id]
            dig_done.append(
                bool(
                    float(state.bucket_mass_kg) >= self._min_success_delivered_mass_kg
                    and state.bucket_pos[2] >= 1.5
                )
            )
            retained = max(float(state.delivered_mass_kg) - float(self._baseline_bed_mass[env_id]), 0.0)
            dump_done.append(bool(retained >= self._min_success_delivered_mass_kg))
        return {
            "dig_done": torch.as_tensor(dig_done, device=self.device, dtype=torch.bool),
            "dump_done": torch.as_tensor(dump_done, device=self.device, dtype=torch.bool),
        }

    def success_tensor(self) -> torch.Tensor:
        return_performed = return_phase_performed(
            self._phase_code,
            self._return_steps_executed,
            self._min_return_steps,
        )
        success = []
        for env_id, state in enumerate(self.raw_env.states):
            retained = max(float(state.delivered_mass_kg) - float(self._baseline_bed_mass[env_id]), 0.0)
            reference = float(self._carry_bucket_mass[env_id])
            success.append(
                retained >= self._min_success_delivered_mass_kg
                and retained >= 0.80 * reference
                and return_performed
                and (not self._enable_collision_gate or int(state.collision_steps) == 0)
            )
        return torch.as_tensor(success, device=self.device, dtype=torch.bool)

    def build_demo_record(self, *, trial_id: int, metrics: dict[str, Any]) -> DemoRecord:
        """Build one BC-ready privileged-state record from the executed rollout."""

        if self._rollout_recorder is None:
            raise RuntimeError("Mimic rollout recorder was not initialized")
        rollout = self._rollout_recorder.stack()
        meta: dict[str, Any] = {
            "source": "isaac_lab_mimic",
            "generation_trial": int(trial_id),
            "success": 1,
            "observation_schema_version": OBS_SCHEMA_VERSION,
            "action_schema_version": action_schema_version(str(self.raw_env.cfg.action_mode)),
            "action_mode": str(self.raw_env.cfg.action_mode),
            "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
            "success_metric": SUCCESS_METRIC_NAME,
            "collision_gate_enabled": self._enable_collision_gate,
            "collision_detector": "physx_contact_force_with_proximity_corroboration_v4",
            "return_phase_required": True,
            "return_phase_code_reached": int(self._phase_code),
            "return_steps_executed": int(self._return_steps_executed),
            "min_return_steps": int(self._min_return_steps),
            "return_phase_performed": return_phase_performed(
                self._phase_code,
                self._return_steps_executed,
                self._min_return_steps,
            ),
            "ramp_elevation_m": self.current_ramp_elevation_m,
            **self.current_layout.to_dict(),
            **metrics,
        }
        return DemoRecord(
            obs=rollout.observations[:, 0],
            actions=rollout.actions[:, 0],
            joint_target=rollout.joint_targets[:, 0],
            joint_pos=rollout.joint_positions[:, 0],
            bucket_pos=rollout.bucket_positions[:, 0],
            load=rollout.loads[:, 0],
            in_bed=rollout.in_bed[:, 0],
            rewards=rollout.rewards[:, 0],
            bucket_mass_kg=rollout.bucket_masses_kg[:, 0],
            delivered_mass_kg=rollout.delivered_masses_kg[:, 0],
            bucket_reaction_force_n=rollout.bucket_reaction_forces_n[:, 0],
            pressure_proxy_bar=rollout.pressure_proxies_bar[:, 0],
            imu_lin_acc_b=rollout.imu_lin_acc_b[:, 0],
            imu_ang_vel_b=rollout.imu_ang_vel_b[:, 0],
            joint_effort_nm=rollout.joint_efforts_nm[:, 0],
            meta=meta,
        )

    def metrics(self) -> dict[str, Any]:
        state = self.raw_env.states[0]
        peak_mass = float(self._peak_bucket_mass[0])
        reference = float(self._carry_bucket_mass[0])
        retained = max(float(state.delivered_mass_kg) - float(self._baseline_bed_mass[0]), 0.0)
        target_positions = np.asarray(self._target_positions, dtype=np.float32)
        bucket_positions = np.asarray(self._bucket_positions, dtype=np.float32)
        target_errors = np.asarray(self._target_errors_m, dtype=np.float32)
        dump_point = np.asarray(self.current_layout.dump_point, dtype=np.float32)
        dump_distances = (
            np.linalg.norm(bucket_positions - dump_point[None, :], axis=1)
            if bucket_positions.size
            else np.zeros(0, dtype=np.float32)
        )
        over_bed = np.asarray(self._over_bed, dtype=np.bool_)
        masses = np.asarray(self._bucket_masses_kg, dtype=np.float32)
        actions = np.asarray(self._actions, dtype=np.float32)
        joint_positions = np.asarray(self._joint_positions, dtype=np.float32)
        episode_capped = len(self._actions) >= self._max_episode_steps
        return {
            "truck_layout": self.current_layout.to_dict(),
            "ramp_elevation_m": self.current_ramp_elevation_m,
            "ramp_elevation_delta_m": self.current_ramp_elevation_m - float(PLATFORM_ELEVATION),
            "actions_executed": len(self._actions),
            "peak_bucket_mass_kg": peak_mass,
            "carry_bucket_mass_reference_kg": reference,
            "retained_bed_mass_kg": retained,
            "min_success_delivered_mass_kg": self._min_success_delivered_mass_kg,
            "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
            "success_metric": SUCCESS_METRIC_NAME,
            "retention_ratio": retained / reference if reference > 1.0e-6 else 0.0,
            "spillage_ratio": max(1.0 - retained / reference, 0.0) if reference > 1.0e-6 else 1.0,
            "peak_load_count": int(state.peak_load),
            "peak_bed_count": int(state.peak_bed),
            "collision_steps": int(state.collision_steps),
            "collision_aborted": self._collision_aborted,
            "collision_detector": "physx_contact_force_with_proximity_corroboration_v4",
            "return_phase_required": True,
            "return_phase_code_reached": int(self._phase_code),
            "return_steps_executed": int(self._return_steps_executed),
            "min_return_steps": int(self._min_return_steps),
            "return_phase_performed": return_phase_performed(
                self._phase_code,
                self._return_steps_executed,
                self._min_return_steps,
            ),
            "return_phase_completed": return_phase_completed(
                self._phase_code,
                self._return_steps_executed,
                self._min_return_steps,
                episode_capped=episode_capped,
            ),
            "max_truck_contact_force_n": (
                max(self._truck_contact_forces_n) if self._truck_contact_forces_n else 0.0
            ),
            "duration_s": len(self._actions) * float(self.raw_env.step_dt),
            "episode_capped": episode_capped,
            "over_bed_steps": int(np.count_nonzero(over_bed)),
            "loaded_over_bed_steps": int(np.count_nonzero(over_bed & (masses > 10.0))),
            "max_bucket_mass_over_bed_kg": (
                float(np.max(masses[over_bed])) if np.any(over_bed) else 0.0
            ),
            "closest_dump_point_distance_m": (
                float(np.min(dump_distances)) if dump_distances.size else None
            ),
            "mean_eef_tracking_error_m": float(np.mean(target_errors)) if target_errors.size else None,
            "max_eef_tracking_error_m": float(np.max(target_errors)) if target_errors.size else None,
            "target_position_min_m": (
                [float(value) for value in np.min(target_positions, axis=0)]
                if target_positions.size
                else None
            ),
            "target_position_max_m": (
                [float(value) for value in np.max(target_positions, axis=0)]
                if target_positions.size
                else None
            ),
            "bucket_position_min_m": (
                [float(value) for value in np.min(bucket_positions, axis=0)]
                if bucket_positions.size
                else None
            ),
            "bucket_position_max_m": (
                [float(value) for value in np.max(bucket_positions, axis=0)]
                if bucket_positions.size
                else None
            ),
            "final_bucket_position_m": (
                [float(value) for value in bucket_positions[-1]]
                if bucket_positions.size
                else None
            ),
            "max_abs_action": (
                [float(value) for value in np.max(np.abs(actions), axis=0)]
                if actions.size
                else None
            ),
            "joint_position_min_rad": (
                [float(value) for value in np.min(joint_positions, axis=0)]
                if joint_positions.size
                else None
            ),
            "joint_position_max_rad": (
                [float(value) for value in np.max(joint_positions, axis=0)]
                if joint_positions.size
                else None
            ),
        }


async def _run_trial(
    generator: DataGenerator,
    bridge: ExcavatorMimicBridge,
    success_term,
) -> dict:
    reset_queue: asyncio.Queue = asyncio.Queue()
    action_queue: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(
        generator.generate(
            env_id=0,
            success_term=success_term,
            env_reset_queue=reset_queue,
            env_action_queue=action_queue,
            export_demo=False,
        )
    )
    while not task.done():
        progressed = False
        while not reset_queue.empty():
            env_id = int(reset_queue.get_nowait())
            bridge.reset(env_ids=torch.tensor([env_id], device=bridge.device))
            reset_queue.task_done()
            progressed = True
        while not action_queue.empty():
            _, action = action_queue.get_nowait()
            bridge.step(action.unsqueeze(0) if action.ndim == 1 else action)
            action_queue.task_done()
            progressed = True
        await asyncio.sleep(0 if progressed else 0.001)
    return await task


def _decode_hdf5_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _load_seed_records(
    dataset_path: Path,
    *,
    require_collision_free: bool,
    restore_legacy_geometry_collisions: bool,
    require_completed_return: bool,
    infer_legacy_return_completion: bool,
    min_return_steps: int,
) -> tuple[list[DemoRecord], int, int]:
    """Load accepted BC records, optionally dropping every collision-marked demo."""

    records: list[DemoRecord] = []
    rejected_collision = 0
    rejected_return = 0
    with h5py.File(dataset_path, "r") as hdf5_file:
        data = hdf5_file.get("data")
        if data is None:
            raise ValueError(f"Resume dataset has no /data group: {dataset_path}")
        schema = int(data.attrs.get("observation_schema_version", -1))
        if schema != int(OBS_SCHEMA_VERSION):
            raise ValueError(
                f"Resume dataset observation schema v{schema} does not match v{OBS_SCHEMA_VERSION}"
            )
        names = sorted(
            (name for name in data.keys() if name.startswith("demo_")),
            key=lambda name: int(name.split("_", 1)[1]),
        )
        for name in names:
            group = data[name]
            obs = np.asarray(group["obs/flat"], dtype=np.float32)
            next_obs = np.asarray(group["next_obs/flat"], dtype=np.float32)
            collision_steps = int(group.attrs.get("collision_steps", 0))
            collision_frames = max(
                int(np.count_nonzero(obs[:, 26] > 0.5)),
                int(np.count_nonzero(next_obs[:, 26] > 0.5)),
            )
            if (
                require_collision_free
                and not restore_legacy_geometry_collisions
                and (collision_steps > 0 or collision_frames > 0)
            ):
                rejected_collision += 1
                continue
            inferred_return_meta: dict[str, Any] = {}
            if require_completed_return:
                if "return_phase_completed" in group.attrs:
                    completed_return = bool(group.attrs["return_phase_completed"])
                elif infer_legacy_return_completion:
                    joint_pos = np.asarray(group["joint_pos"], dtype=np.float32)
                    return_steps, completed_return = infer_return_phase_completion(
                        np.asarray(group["load"]),
                        np.asarray(group["in_bed"]),
                        np.asarray(group["bucket_mass_kg"], dtype=np.float32),
                        joint_pos[:, 0],
                        joint_pos[:, 3],
                        int(min_return_steps),
                        episode_capped=bool(group.attrs.get("episode_capped", False)),
                    )
                    inferred_return_meta = {
                        "return_phase_required": True,
                        "return_phase_code_reached": (
                            RETURN_PHASE_CODE if return_steps > 0 else RETURN_PHASE_CODE - 1
                        ),
                        "return_steps_executed": int(return_steps),
                        "min_return_steps": int(min_return_steps),
                        "return_phase_performed": bool(
                            return_steps >= int(min_return_steps)
                        ),
                        "return_phase_completed": bool(completed_return),
                        "return_completion_inferred_from_trajectory": True,
                    }
                else:
                    completed_return = False
                if not completed_return:
                    rejected_return += 1
                    continue
            if obs.shape[0] == 0 or next_obs.shape != obs.shape:
                raise ValueError(
                    f"{dataset_path}:{name} has incompatible obs/next_obs shapes "
                    f"{obs.shape} and {next_obs.shape}"
                )
            full_obs = np.concatenate((obs, next_obs[-1:]), axis=0)
            meta = {
                str(key): _decode_hdf5_attr(value)
                for key, value in group.attrs.items()
            }
            meta.update(inferred_return_meta)
            rewards = np.asarray(group["rewards"], dtype=np.float32) if "rewards" in group else None
            if restore_legacy_geometry_collisions:
                # Legacy obs[26] combined actual contact with a conservative
                # geometry envelope. Audited source traces reported 0 N actual
                # truck-contact force; retain obs[49] as proximity and move the
                # obsolete collision count to provenance metadata.
                if rewards is not None:
                    rewards = rewards + 0.1 * (next_obs[:, 26] > 0.5).astype(np.float32)
                obs[:, 26] = 0.0
                next_obs[:, 26] = 0.0
                meta["legacy_geometry_collision_steps"] = collision_steps
                meta["legacy_geometry_collision_frames"] = collision_frames
                meta["collision_steps"] = 0
                meta["physical_collision_steps"] = 0
                meta["collision_reclassified"] = True
                meta["collision_detector"] = "physx_contact_force_with_proximity_corroboration_v4"
                full_obs = np.concatenate((obs, next_obs[-1:]), axis=0)

            def optional(key: str) -> np.ndarray | None:
                return np.asarray(group[key]) if key in group else None

            records.append(
                DemoRecord(
                    obs=full_obs,
                    actions=np.asarray(group["actions"], dtype=np.float32),
                    joint_target=np.asarray(group["joint_target"], dtype=np.float32),
                    joint_pos=np.asarray(group["joint_pos"], dtype=np.float32),
                    bucket_pos=np.asarray(group["bucket_pos"], dtype=np.float32),
                    load=np.asarray(group["load"]),
                    in_bed=np.asarray(group["in_bed"]),
                    rewards=rewards,
                    bucket_mass_kg=optional("bucket_mass_kg"),
                    delivered_mass_kg=optional("delivered_mass_kg"),
                    bucket_reaction_force_n=optional("bucket_reaction_force_n"),
                    pressure_proxy_bar=optional("pressure_proxy_bar"),
                    imu_lin_acc_b=optional("imu_lin_acc_b"),
                    imu_ang_vel_b=optional("imu_ang_vel_b"),
                    joint_effort_nm=optional("joint_effort_nm"),
                    meta=meta,
                )
            )
    return records, rejected_collision, rejected_return


def _validation_episode_ids(
    records: list[DemoRecord],
    *,
    valid_frac: float,
    seed: int,
) -> set[int]:
    """Build a deterministic, side-stratified validation split."""

    if valid_frac <= 0.0 or len(records) <= 1:
        return set()
    rng = np.random.default_rng(int(seed))
    valid_ids: set[int] = set()
    for side in ("left", "right", "other"):
        ids = np.asarray(
            [
                episode_id
                for episode_id, record in enumerate(records)
                if (
                    str(record.meta.get("truck_side", "other"))
                    if str(record.meta.get("truck_side", "other")) in {"left", "right"}
                    else "other"
                )
                == side
            ],
            dtype=np.int64,
        )
        if ids.size <= 1:
            continue
        rng.shuffle(ids)
        num_valid = min(
            max(1, int(round(ids.size * float(valid_frac)))),
            int(ids.size) - 1,
        )
        valid_ids.update(int(value) for value in ids[:num_valid])
    return valid_ids


def _write_accepted_records(
    output_path: Path,
    records: list[DemoRecord],
    *,
    task_name: str,
    bridge: ExcavatorMimicBridge,
    input_path: Path,
    valid_frac: float,
    seed: int,
    min_success_delivered_mass_kg: float,
    ramp_elevation_range_m: float,
) -> None:
    valid_ids = _validation_episode_ids(records, valid_frac=valid_frac, seed=seed)
    dataset_contract = {
        "observation_schema_version": OBS_SCHEMA_VERSION,
        "observation_names": list(OBS_NAMES),
        "action_schema_version": action_schema_version(str(bridge.raw_env.cfg.action_mode)),
        "action_mode": str(bridge.raw_env.cfg.action_mode),
        "max_joint_rate_rad_s": [
            float(value) for value in bridge.raw_env.cfg.max_joint_rate_rad_s
        ],
        "action_filter_alpha": float(bridge.raw_env.cfg.action_filter_alpha),
        "success_metric_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
        "success_metric": SUCCESS_METRIC_NAME,
        "min_success_delivered_mass_kg": float(min_success_delivered_mass_kg),
        "collision_gate_enabled": bool(bridge._enable_collision_gate),
        "generator": "isaac_lab_mimic",
        "source_dataset": str(input_path),
        "ramp_elevation_range_m": float(ramp_elevation_range_m),
        "return_phase_required": True,
        "min_return_steps": int(bridge._min_return_steps),
    }
    with DemoWriter(output_path, env_name=task_name, env_kwargs=dataset_contract) as writer:
        for episode_id, record in enumerate(records):
            writer.add_demo(
                record,
                filters=["successful", "valid" if episode_id in valid_ids else "train"],
            )


def main() -> None:
    if int(args_cli.num_trials) <= 0:
        raise ValueError("--num_trials must be positive")
    if int(args_cli.num_successes) < 0:
        raise ValueError("--num_successes must be non-negative")
    target_left = int(args_cli.target_left_successes)
    target_right = int(args_cli.target_right_successes)
    if target_left < 0 or target_right < 0:
        raise ValueError("accepted truck-side quotas must be non-negative")
    quota_total = target_left + target_right
    if quota_total > 0:
        if str(args_cli.truck_layout) != "random":
            raise ValueError("truck-side quotas require --truck_layout random")
        if int(args_cli.num_successes) not in {0, quota_total}:
            raise ValueError(
                "--num_successes must be zero or equal "
                f"--target_left_successes + --target_right_successes ({quota_total})"
            )
        requested_successes = quota_total
    else:
        requested_successes = int(args_cli.num_successes)
    if requested_successes > int(args_cli.num_trials):
        raise ValueError("requested successful episodes cannot exceed --num_trials")
    if not 0.0 <= float(args_cli.valid_frac) < 1.0:
        raise ValueError("--valid_frac must be in [0, 1)")
    if int(args_cli.checkpoint_every) < 0:
        raise ValueError("--checkpoint_every must be non-negative")
    validate_ramp_elevation_range(float(args_cli.ramp_elevation_range_m))
    if int(args_cli.interpolation_steps) < 0:
        raise ValueError("--interpolation_steps must be non-negative")
    if float(args_cli.action_noise) < 0.0:
        raise ValueError("--action_noise must be non-negative")
    if int(args_cli.action_repeat) <= 0:
        raise ValueError("--action_repeat must be positive")
    if int(args_cli.max_action_repeat) < int(args_cli.action_repeat):
        raise ValueError("--max_action_repeat must be greater than or equal to --action_repeat")
    if float(args_cli.settle_tolerance_m) <= 0.0:
        raise ValueError("--settle_tolerance_m must be positive")
    if float(args_cli.max_episode_s) <= 0.0:
        raise ValueError("--max_episode_s must be positive")
    if float(args_cli.min_return_s) <= 0.0:
        raise ValueError("--min_return_s must be positive")
    if float(args_cli.min_success_delivered_mass_kg) <= 0.0:
        raise ValueError("--min_success_delivered_mass_kg must be positive")
    np.random.seed(int(args_cli.seed))
    torch.manual_seed(int(args_cli.seed))

    input_path = Path(args_cli.input)
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Isaac Mimic source dataset not found: {input_path}. "
            "Run data_pipeline/mathscavator9000/mimic/export_teleop_to_isaac_mimic.py first."
        )
    output_path = Path(args_cli.output) if str(args_cli.output).strip() else None
    resume_path = Path(args_cli.resume_from) if str(args_cli.resume_from).strip() else None
    if resume_path is not None:
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume dataset not found: {resume_path}")
        if output_path is None:
            raise ValueError("--resume_from requires --output")
        if resume_path.resolve() == output_path.resolve():
            raise ValueError("--resume_from and --output must be different files")
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    extra_overrides = {"mound_grain_count": 100} if bool(args_cli.test_stones) else None
    gym_env = make_replay_env(
        task_cfg,
        task_name,
        num_envs=1,
        episode_length_s=max(45.0, 45.0 * int(args_cli.max_action_repeat)),
        seed=int(args_cli.seed),
        device=str(args_cli.device),
        extra_overrides=extra_overrides,
    )
    bridge = ExcavatorMimicBridge(
        gym_env,
        make_mimic_cfg(
            interpolation_steps=int(args_cli.interpolation_steps),
            action_noise=float(args_cli.action_noise),
            seed=int(args_cli.seed),
        ),
        seed=int(args_cli.seed),
        truck_layout_mode=str(args_cli.truck_layout),
        ramp_elevation_range_m=float(args_cli.ramp_elevation_range_m),
        action_repeat=int(args_cli.action_repeat),
        max_action_repeat=int(args_cli.max_action_repeat),
        settle_tolerance_m=float(args_cli.settle_tolerance_m),
        min_success_delivered_mass_kg=float(args_cli.min_success_delivered_mass_kg),
        enable_collision_gate=bool(args_cli.enable_collision_gate),
        max_episode_steps=max(1, int(round(float(args_cli.max_episode_s) / float(gym_env.unwrapped.step_dt)))),
        min_return_steps=max(
            1,
            int(math.ceil(float(args_cli.min_return_s) / float(gym_env.unwrapped.step_dt))),
        ),
    )
    try:
        requested_source = str(args_cli.source_demo_key).strip()
        generators: dict[str, DataGenerator] = {}
        source_demo_keys: list[str] | dict[str, list[str]] | None
        if quota_total > 0:
            if requested_source and target_left > 0 and target_right > 0:
                raise ValueError(
                    "--source_demo_key cannot provide both sides of a balanced production run"
                )
            source_side = "balanced"
            source_demo_keys = {}
            source_demo_count = 0
            for side, target in (("left", target_left), ("right", target_right)):
                if target <= 0:
                    continue
                side_keys = _source_demo_keys_for_side(input_path, side) or []
                if requested_source:
                    if requested_source not in side_keys:
                        raise ValueError(
                            f"--source_demo_key {requested_source!r} does not belong to truck side {side!r}; "
                            f"available: {side_keys}"
                        )
                    side_keys = [requested_source]
                if bool(args_cli.collision_free_sources_only):
                    side_keys = _collision_free_source_keys(input_path, side_keys)
                side_pool = DataGenInfoPool(bridge, bridge.cfg, bridge.device)
                side_pool.load_from_dataset_file(str(input_path), select_demo_keys=side_keys)
                source_demo_keys[side] = side_keys
                source_demo_count += int(side_pool.num_datagen_infos)
                generators[side] = DataGenerator(
                    env=bridge,
                    src_demo_datagen_info_pool=side_pool,
                )
                print(
                    f"[isaac-mimic] loaded source demos={side_pool.num_datagen_infos} "
                    f"side={side} keys={side_keys}",
                    flush=True,
                )
        else:
            source_side = None if str(args_cli.truck_layout) == "random" else (
                "right" if str(args_cli.truck_layout) == "right" else "left"
            )
            selected_keys = _source_demo_keys_for_side(input_path, source_side)
            if requested_source:
                if selected_keys is not None and requested_source not in selected_keys:
                    raise ValueError(
                        f"--source_demo_key {requested_source!r} does not belong to truck side {source_side!r}; "
                        f"available: {selected_keys}"
                    )
                selected_keys = [requested_source]
            if bool(args_cli.collision_free_sources_only):
                if selected_keys is None:
                    with h5py.File(input_path, "r") as hdf5_file:
                        selected_keys = sorted(str(key) for key in hdf5_file["data"].keys())
                selected_keys = _collision_free_source_keys(input_path, selected_keys)
            pool = DataGenInfoPool(bridge, bridge.cfg, bridge.device)
            pool.load_from_dataset_file(str(input_path), select_demo_keys=selected_keys)
            source_demo_keys = selected_keys
            source_demo_count = int(pool.num_datagen_infos)
            generators["default"] = DataGenerator(env=bridge, src_demo_datagen_info_pool=pool)
            print(
                f"[isaac-mimic] loaded source demos={pool.num_datagen_infos} "
                f"side={source_side or 'mixed'} keys={selected_keys or 'all'}",
                flush=True,
            )
        success_term = SimpleNamespace(func=lambda env: env.success_tensor(), params={})
        trials = []
        accepted_records: list[DemoRecord] = []
        accepted_by_side = {"left": 0, "right": 0}
        seed_rejected_collisions = 0
        seed_rejected_returns = 0
        if resume_path is not None:
            (
                accepted_records,
                seed_rejected_collisions,
                seed_rejected_returns,
            ) = _load_seed_records(
                resume_path,
                require_collision_free=bool(args_cli.enable_collision_gate),
                restore_legacy_geometry_collisions=bool(
                    args_cli.restore_legacy_geometry_collisions
                ),
                require_completed_return=True,
                infer_legacy_return_completion=bool(
                    args_cli.infer_legacy_return_completion
                ),
                min_return_steps=int(bridge._min_return_steps),
            )
            for record in accepted_records:
                side = str(record.meta.get("truck_side", ""))
                if side not in accepted_by_side:
                    raise ValueError(
                        f"Resume episode has unsupported truck side {side!r}: {resume_path}"
                    )
                accepted_by_side[side] += 1
            if quota_total > 0 and (
                accepted_by_side["left"] > target_left
                or accepted_by_side["right"] > target_right
            ):
                raise ValueError(
                    "Resume dataset already exceeds a requested side quota: "
                    f"left={accepted_by_side['left']}/{target_left}, "
                    f"right={accepted_by_side['right']}/{target_right}"
                )
            print(
                f"[isaac-mimic] resume kept={len(accepted_records)} "
                f"left={accepted_by_side['left']} right={accepted_by_side['right']} "
                f"filtered_collisions={seed_rejected_collisions} "
                f"filtered_incomplete_returns={seed_rejected_returns} source={resume_path}",
                flush=True,
            )
            if output_path is not None and accepted_records:
                _write_accepted_records(
                    output_path,
                    accepted_records,
                    task_name=task_name,
                    bridge=bridge,
                    input_path=input_path,
                    valid_frac=float(args_cli.valid_frac),
                    seed=int(args_cli.seed),
                    min_success_delivered_mass_kg=float(args_cli.min_success_delivered_mass_kg),
                    ramp_elevation_range_m=float(args_cli.ramp_elevation_range_m),
                )
        result_path = Path(args_cli.result)
        progress_path = result_path.with_name(f"{result_path.stem}.progress.json")
        for trial_id in range(int(args_cli.num_trials)):
            forced_side: str | None = None
            if quota_total > 0:
                left_remaining = target_left - accepted_by_side["left"]
                right_remaining = target_right - accepted_by_side["right"]
                if left_remaining > 0 and right_remaining > 0:
                    forced_side = (
                        "left"
                        if accepted_by_side["left"] <= accepted_by_side["right"]
                        else "right"
                    )
                elif left_remaining > 0:
                    forced_side = "left"
                elif right_remaining > 0:
                    forced_side = "right"
                else:
                    break
            bridge.force_next_truck_side(forced_side)
            generator = generators[forced_side] if forced_side is not None else generators["default"]
            result = asyncio.run(_run_trial(generator, bridge, success_term))
            metrics = bridge.metrics()
            trial_side = str(bridge.current_layout.side)
            generator_success = bool(result["success"])
            completed_success = generator_success and bool(metrics["return_phase_completed"])
            accepted = completed_success
            if quota_total > 0:
                side_target = target_left if trial_side == "left" else target_right
                accepted = accepted and accepted_by_side[trial_side] < side_target
            entry = {
                "trial": trial_id + 1,
                "success": completed_success,
                "generator_success": generator_success,
                "accepted": accepted,
                **metrics,
            }
            trials.append(entry)
            if accepted:
                accepted_records.append(bridge.build_demo_record(trial_id=trial_id + 1, metrics=metrics))
                accepted_by_side[trial_side] += 1
                checkpoint_every = int(args_cli.checkpoint_every)
                if (
                    output_path is not None
                    and checkpoint_every > 0
                    and len(accepted_records) % checkpoint_every == 0
                ):
                    _write_accepted_records(
                        output_path,
                        accepted_records,
                        task_name=task_name,
                        bridge=bridge,
                        input_path=input_path,
                        valid_frac=float(args_cli.valid_frac),
                        seed=int(args_cli.seed),
                        min_success_delivered_mass_kg=float(args_cli.min_success_delivered_mass_kg),
                        ramp_elevation_range_m=float(args_cli.ramp_elevation_range_m),
                    )
            print(f"[isaac-mimic] trial={trial_id + 1} {json.dumps(entry, sort_keys=True)}", flush=True)
            write_json_atomic(
                progress_path,
                {
                    "status": "running",
                    "output": str(output_path) if output_path is not None else None,
                    "requested_successes": requested_successes,
                    "target_left_successes": target_left,
                    "target_right_successes": target_right,
                    "seed_episodes": len(accepted_records) - int(
                        sum(bool(item["accepted"]) for item in trials)
                    ),
                    "seed_rejected_collisions": seed_rejected_collisions,
                    "seed_rejected_incomplete_returns": seed_rejected_returns,
                    "accepted_episodes": len(accepted_records),
                    "accepted_left": accepted_by_side["left"],
                    "accepted_right": accepted_by_side["right"],
                    "attempted_trials": len(trials),
                    "last_trial": entry,
                },
            )
            if requested_successes > 0 and len(accepted_records) >= requested_successes:
                break

        if output_path is not None and accepted_records:
            _write_accepted_records(
                output_path,
                accepted_records,
                task_name=task_name,
                bridge=bridge,
                input_path=input_path,
                valid_frac=float(args_cli.valid_frac),
                seed=int(args_cli.seed),
                min_success_delivered_mass_kg=float(args_cli.min_success_delivered_mass_kg),
                ramp_elevation_range_m=float(args_cli.ramp_elevation_range_m),
            )

        summary = {
            "input": str(input_path),
            "output": str(output_path) if output_path is not None else None,
            "source_demos": source_demo_count,
            "source_side": source_side or "mixed",
            "source_demo_keys": source_demo_keys or "all",
            "resume_from": str(resume_path) if resume_path is not None else None,
            "seed_episodes": len(accepted_records) - int(
                sum(bool(entry["accepted"]) for entry in trials)
            ),
            "seed_rejected_collisions": seed_rejected_collisions,
            "seed_rejected_incomplete_returns": seed_rejected_returns,
            "restore_legacy_geometry_collisions": bool(
                args_cli.restore_legacy_geometry_collisions
            ),
            "infer_legacy_return_completion": bool(
                args_cli.infer_legacy_return_completion
            ),
            "stones": 100 if bool(args_cli.test_stones) else 3000,
            "action_repeat": int(args_cli.action_repeat),
            "max_action_repeat": int(args_cli.max_action_repeat),
            "settle_tolerance_m": float(args_cli.settle_tolerance_m),
            "max_episode_s": float(args_cli.max_episode_s),
            "return_phase_required": True,
            "min_return_s": float(args_cli.min_return_s),
            "min_return_steps": int(bridge._min_return_steps),
            "collision_gate_enabled": bool(args_cli.enable_collision_gate),
            "collision_free_sources_only": bool(args_cli.collision_free_sources_only),
            "ramp_elevation_range_m": float(args_cli.ramp_elevation_range_m),
            "requested_successes": requested_successes,
            "target_left_successes": target_left,
            "target_right_successes": target_right,
            "accepted_left": accepted_by_side["left"],
            "accepted_right": accepted_by_side["right"],
            "checkpoint_every": int(args_cli.checkpoint_every),
            "progress": str(progress_path),
            "attempted_trials": len(trials),
            "official_components": [
                "isaaclab_mimic.datagen.DataGenInfoPool",
                "isaaclab_mimic.datagen.DataGenerator",
                "isaaclab_mimic.datagen.WaypointTrajectory",
            ],
            "successful_trials": int(sum(bool(entry["success"]) for entry in trials)),
            "exported_episodes": len(accepted_records) if output_path is not None else 0,
            "trials": trials,
        }
        write_json_atomic(args_cli.result, summary)
        write_json_atomic(
            progress_path,
            {
                "status": (
                    "complete"
                    if requested_successes == 0 or len(accepted_records) >= requested_successes
                    else "incomplete"
                ),
                "result": str(args_cli.result),
                "output": str(output_path) if output_path is not None else None,
                "requested_successes": requested_successes,
                "seed_rejected_collisions": seed_rejected_collisions,
                "seed_rejected_incomplete_returns": seed_rejected_returns,
                "accepted_episodes": len(accepted_records),
                "accepted_left": accepted_by_side["left"],
                "accepted_right": accepted_by_side["right"],
                "attempted_trials": len(trials),
            },
        )
        print(f"[isaac-mimic] result -> {args_cli.result}", flush=True)
        if requested_successes > 0 and len(accepted_records) < requested_successes:
            raise RuntimeError(
                f"Generated only {len(accepted_records)}/{requested_successes} requested successful episodes "
                f"after {len(trials)} attempts"
            )
    finally:
        gym_env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # Isaac Kit shutdown can suppress the interpreter traceback on Windows.
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        simulation_app.close()
