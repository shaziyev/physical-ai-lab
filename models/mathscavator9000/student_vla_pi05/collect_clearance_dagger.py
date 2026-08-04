"""Collect clean or targeted teacher-corrected excavator DAgger episodes.

The existing VLA is only the behavior policy used to visit recovery states.
Every training label in the output comes from privileged teacher 1600.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OPENPI_ROOT = Path(os.environ.get("OPENPI_ROOT", ROOT.parent / "openpi")).expanduser().resolve()
OPENPI_CLIENT = (
    OPENPI_ROOT
    / "packages"
    / "openpi-client"
    / "src"
)
sys.path.insert(0, str(OPENPI_CLIENT))

import h5py  # noqa: E402, F401
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
    TARGET_SUCCESS_DELIVERED_MASS_KG,
)
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    DEFAULT_TASK_CONFIG,
    DEFAULT_TEACHER_CHECKPOINT,
    LIDAR_AZIMUTH_BINS,
    LIDAR_CHANNELS,
    POLICY_HZ,
    RGB_HEIGHT,
    RGB_WIDTH,
    STUDENT_OBS_SCHEMA_VERSION,
    episode_length_s,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_config", default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", default="")
    parser.add_argument(
        "--teacher_checkpoint",
        default=str(DEFAULT_TEACHER_CHECKPOINT),
    )
    parser.add_argument("--student_host", default="127.0.0.1")
    parser.add_argument("--student_port", type=int, default=8000)
    parser.add_argument(
        "--student_checkpoint_label",
        default="17500",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--clean_demos", type=int, default=70)
    parser.add_argument("--dagger_demos", type=int, default=30)
    parser.add_argument(
        "--allow_nonproduction_mix",
        action="store_true",
        help="Permit a smaller clean/DAgger mix for smoke testing only.",
    )
    parser.add_argument("--max_attempts", type=int, default=300)
    parser.add_argument("--horizon_s", type=float, default=25.0)
    parser.add_argument("--valid_fraction", type=float, default=0.1)
    parser.add_argument(
        "--partial_success_mass_kg",
        type=float,
        default=MIN_SUCCESS_DELIVERED_MASS_KG,
    )
    parser.add_argument(
        "--success_mass_kg",
        type=float,
        default=TARGET_SUCCESS_DELIVERED_MASS_KG,
    )
    parser.add_argument("--student_execution_horizon", type=int, default=8)
    parser.add_argument("--dagger_min_student_steps", type=int, default=80)
    parser.add_argument("--dagger_fallback_step", type=int, default=140)
    parser.add_argument(
        "--dagger_disagreement_threshold",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--dagger_disagreement_hold_steps",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--dagger_clearance_trigger_m",
        type=float,
        default=2.52,
    )
    parser.add_argument(
        "--max_spillage_ratio",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--bed_xy_estimator",
        default="",
        help="Enable deployable bed X/Y estimation with this checkpoint.",
    )
    parser.add_argument(
        "--bed_centering_mode",
        action="store_true",
        help="Collect targeted, perturbed bed-centering DAgger recoveries.",
    )
    parser.add_argument(
        "--bed_centering_perturb_start",
        type=int,
        default=108,
    )
    parser.add_argument(
        "--bed_centering_perturb_steps",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--bed_centering_swing_bias",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--height_return_mode",
        action="store_true",
        help=(
            "Collect the isolated high-clearance, return-stall, and mixed "
            "DAgger recovery curriculum."
        ),
    )
    parser.add_argument(
        "--height_perturb_start",
        type=int,
        default=108,
    )
    parser.add_argument(
        "--height_perturb_steps",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--height_boom_bias",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--mixed_swing_bias",
        type=float,
        default=0.15,
    )
    parser.add_argument(
        "--return_stall_steps",
        type=int,
        default=12,
    )
    parser.add_argument(
        "--return_trigger_mass_kg",
        type=float,
        default=700.0,
    )
    parser.add_argument(
        "--return_trigger_bucket_mass_kg",
        type=float,
        default=150.0,
    )
    parser.add_argument("--seed", type=int, default=2701)
    parser.add_argument("--env_override", action="append", default=[])
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402
from robomimic.utils import file_utils as FileUtils  # noqa: E402

from data_pipeline.common.config_utils import load_task_config, parse_overrides  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import build_env_cfg  # noqa: E402
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    sensor_contract,
    sha256_file,
    student_proprio_from_teacher_obs,
)
from models.mathscavator9000.student_bc_transformer.dataset_io import (  # noqa: E402
    EpisodeBuffer,
    StudentDatasetWriter,
)
from models.mathscavator9000.student_bc_transformer.policy_utils import (  # noqa: E402
    capture_torch_rng_state,
    checkpoint_canonical_side,
    checkpoint_config,
    checkpoint_context,
    restore_torch_rng_state,
)
from models.mathscavator9000.student_bc_transformer.randomization import (  # noqa: E402
    apply_teacher_scene,
    geometry_randomization_contract,
    sample_teacher_scene,
    scene_sample_metadata,
)
from models.mathscavator9000.student_bc_transformer.sensors import (  # noqa: E402
    configure_student_sensors,
    student_sensor_observations,
)
from models.mathscavator9000.student_vla_pi05.bed_xy_estimator import (  # noqa: E402
    BED_XY_FEATURE_NAMES,
    BED_XY_SCALE_M,
    BED_XY_STATE_DIM,
    BED_XY_TRACKER_WINDOW,
    BedXYTracker,
    append_bed_xy_state,
    bed_center_from_layout,
    bucket_xy_from_fk,
    estimate_bed_xy,
    load_estimator,
)
from models.mathscavator9000.student_vla_pi05.clearance_contracts import (  # noqa: E402
    SOURCE_CONTRACT_VERSION,
    STATE_DIM,
)
from models.mathscavator9000.student_vla_pi05.clearance_estimator import (  # noqa: E402
    CLEARANCE_SCALE_M,
    append_clearance_state,
    estimate_clearance,
)
from models.mathscavator9000.teacher_bc_transformer.eval_metrics import episode_summary  # noqa: E402
from robots.mathscavator9000.constants import BED_RIM_Z  # noqa: E402
from robots.mathscavator9000.sensors import load_mount  # noqa: E402
from robots.mathscavator9000.side_canonicalization import (  # noqa: E402
    canonicalization_metadata,
    canonicalize_observations,
    physicalize_actions,
)

PROMPT = "load one scoop of soil into the haul truck"
MODE_CLEAN = "clean_teacher"
MODE_DAGGER = "dagger_recovery"
FOCUS_HIGH_CLEARANCE = "high_clearance"
FOCUS_RETURN_STALL = "return_stall"
FOCUS_MIXED = "height_xy_mixed"
TARGETED_FOCUSES = (
    FOCUS_HIGH_CLEARANCE,
    FOCUS_RETURN_STALL,
    FOCUS_MIXED,
)


class ReconnectingClient:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = int(port)
        self.reconnects = 0
        self._connect()

    def _connect(self) -> None:
        self.client = websocket_client_policy.WebsocketClientPolicy(
            host=self.host,
            port=self.port,
        )

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        try:
            return self.client.infer(observation)
        except Exception:
            self.reconnects += 1
            self._connect()
            return self.client.infer(observation)

    def reset(self) -> None:
        try:
            self.client.reset()
        except Exception:
            pass

    def metadata(self) -> dict[str, Any]:
        return dict(self.client.get_server_metadata())


def _obs_np(obs_dict: dict) -> np.ndarray:
    return obs_dict["policy"][0].detach().cpu().numpy().astype(np.float32)


def _metrics(
    raw_env,
    action: np.ndarray,
    previous_load: int,
) -> tuple[dict[str, float], int]:
    state = raw_env.states[0]
    dump_event = int(
        int(state.load) < int(previous_load) and bool(state.over_bed)
    )
    return (
        {
            "load": float(state.load),
            "in_bed": float(state.in_bed),
            "delivered_mass_kg": float(state.delivered_mass_kg),
            "bucket_mass_kg": float(state.bucket_mass_kg),
            "bucket_z": float(state.bucket_pos[2]),
            "clearance": float(state.bucket_low[2] - BED_RIM_Z),
            "collision_steps": float(state.collision_steps),
            "dump_event": float(dump_event),
            "action_swing": float(action[0]),
            "action_boom": float(action[1]),
            "action_stick": float(action[2]),
            "action_bucket": float(action[3]),
            "joint_vel_boom": float(state.joint_vel[1]),
            "joint_pos_swing": float(state.joint_pos[0]),
            "joint_pos_bucket": float(state.joint_pos[3]),
        },
        int(state.load),
    )


def _target_mode(
    accepted_by_mode_side: dict[str, dict[str, int]],
    side: str,
    clean_target: int,
    dagger_target: int,
) -> str:
    """Use a repeating 7-clean/3-DAgger schedule independently per side."""

    clean_total = sum(accepted_by_mode_side[MODE_CLEAN].values())
    if (clean_target, dagger_target) != (70, 30):
        return MODE_CLEAN if clean_total < clean_target else MODE_DAGGER
    clean = accepted_by_mode_side[MODE_CLEAN][side]
    dagger = accepted_by_mode_side[MODE_DAGGER][side]
    position = (clean + dagger) % 10
    if position < 7 and clean < 35:
        return MODE_CLEAN
    if dagger < 15:
        return MODE_DAGGER
    return MODE_CLEAN


def _allocate_focuses(
    total: int,
    weights: dict[str, float],
) -> dict[str, int]:
    """Allocate an exact small integer quota by largest remainder."""

    if int(total) < 0:
        raise ValueError("focus total cannot be negative")
    raw = {
        focus: float(total) * float(weight)
        for focus, weight in weights.items()
    }
    result = {
        focus: int(np.floor(value))
        for focus, value in raw.items()
    }
    remaining = int(total) - sum(result.values())
    order = sorted(
        weights,
        key=lambda focus: (
            raw[focus] - result[focus],
            weights[focus],
        ),
        reverse=True,
    )
    for focus in order[:remaining]:
        result[focus] += 1
    return result


def _height_return_focus_targets(
    dagger_demos: int,
) -> dict[str, dict[str, int]]:
    """Return balanced-side quotas for the targeted recovery curriculum."""

    side_totals = {
        "left": int(dagger_demos) // 2 + int(int(dagger_demos) % 2),
        "right": int(dagger_demos) // 2,
    }
    return {
        "left": _allocate_focuses(
            side_totals["left"],
            {
                FOCUS_HIGH_CLEARANCE: 0.60,
                FOCUS_RETURN_STALL: 0.20,
                FOCUS_MIXED: 0.20,
            },
        ),
        "right": _allocate_focuses(
            side_totals["right"],
            {
                FOCUS_HIGH_CLEARANCE: 0.60,
                FOCUS_RETURN_STALL: 0.40,
                FOCUS_MIXED: 0.0,
            },
        ),
    }


def _target_recovery_focus(
    accepted: dict[str, dict[str, int]],
    attempted: dict[str, dict[str, int]],
    targets: dict[str, dict[str, int]],
    side: str,
) -> str:
    candidates = [
        focus
        for focus in TARGETED_FOCUSES
        if accepted[side][focus] < targets[side][focus]
    ]
    if candidates:
        return min(
            candidates,
            key=lambda focus: (
                attempted[side][focus]
                / max(targets[side][focus], 1),
                TARGETED_FOCUSES.index(focus),
            ),
        )
    raise RuntimeError(f"all targeted recovery quotas are full for {side}")


def _student_observation(
    sensors: dict[str, torch.Tensor],
    physical_obs: np.ndarray,
    estimated_clearance: float,
    estimated_bed_error_xy: np.ndarray,
    state_dims: int,
) -> dict[str, Any]:
    state = student_proprio_from_teacher_obs(physical_obs)
    if int(state_dims) in (19, 21):
        state = append_clearance_state(state, estimated_clearance)
    if int(state_dims) == 21:
        state = append_bed_xy_state(
            state,
            np.asarray(estimated_bed_error_xy, np.float32),
        )
    elif int(state_dims) not in (18, 19):
        raise ValueError(f"unsupported behavior state_dims={state_dims}")
    return {
        "observation/image": np.ascontiguousarray(
            sensors["rgb"][0].detach().cpu().numpy()
        ),
        "observation/image_left": np.ascontiguousarray(
            sensors["rgb_left"][0].detach().cpu().numpy()
        ),
        "observation/image_right": np.ascontiguousarray(
            sensors["rgb_right"][0].detach().cpu().numpy()
        ),
        "observation/state": state,
        "prompt": PROMPT,
    }


def main() -> None:
    production_mix = (
        args_cli.clean_demos == 70 and args_cli.dagger_demos == 30
    )
    if not production_mix and not args_cli.allow_nonproduction_mix:
        raise ValueError("production contract requires 70 clean and 30 DAgger")
    target_demos = int(args_cli.clean_demos + args_cli.dagger_demos)
    if (
        args_cli.clean_demos < 0
        or args_cli.dagger_demos < 0
        or target_demos < 1
    ):
        raise ValueError(
            "clean and DAgger targets must be non-negative and their sum "
            "must be positive"
        )
    if args_cli.student_execution_horizon < 1:
        raise ValueError("--student_execution_horizon must be positive")
    if args_cli.max_spillage_ratio is not None and not (
        0.0 <= float(args_cli.max_spillage_ratio) <= 1.0
    ):
        raise ValueError("--max_spillage_ratio must lie in [0, 1]")
    if args_cli.bed_centering_mode and not args_cli.bed_xy_estimator:
        raise ValueError(
            "--bed_centering_mode requires --bed_xy_estimator"
        )
    if args_cli.height_return_mode and not args_cli.bed_xy_estimator:
        raise ValueError(
            "--height_return_mode requires --bed_xy_estimator"
        )
    if args_cli.bed_centering_mode and args_cli.height_return_mode:
        raise ValueError(
            "--bed_centering_mode and --height_return_mode are exclusive"
        )
    if args_cli.bed_centering_mode and args_cli.clean_demos != 0:
        raise ValueError("bed-centering collection must be DAgger-only")
    if args_cli.height_return_mode and args_cli.clean_demos != 0:
        raise ValueError("height/return collection must be DAgger-only")
    if args_cli.height_return_mode and (
        args_cli.height_perturb_steps < 1
        or args_cli.return_stall_steps < 1
        or args_cli.return_trigger_mass_kg <= 0.0
        or args_cli.return_trigger_bucket_mass_kg < 0.0
    ):
        raise ValueError("invalid height/return curriculum parameters")
    if args_cli.max_attempts < 100:
        raise ValueError("--max_attempts must be at least 100")
    if Path(args_cli.output).exists():
        raise FileExistsError(f"output already exists: {args_cli.output}")

    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = args_cli.task.strip() or str(task_cfg["gym_task"])
    env_cfg = build_env_cfg(
        task_cfg,
        task_name,
        1,
        episode_length_s(args_cli.horizon_s),
        int(args_cli.seed),
        str(args_cli.device),
        parse_overrides(args_cli.env_override),
    )
    env_cfg.reset_joint_noise = 0.0
    configure_student_sensors(
        env_cfg,
        rgb_width=RGB_WIDTH,
        rgb_height=RGB_HEIGHT,
        lidar_channels=LIDAR_CHANNELS,
        lidar_azimuth_bins=LIDAR_AZIMUTH_BINS,
    )
    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    zero_action = torch.zeros((1, 4), device=raw_env.device)
    env.reset()
    with torch.inference_mode():
        env.step(zero_action)
        env.step(zero_action)

    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.seed)
    scene_rng = np.random.default_rng(args_cli.seed)
    teacher_path = Path(args_cli.teacher_checkpoint).resolve()
    teacher, checkpoint = FileUtils.policy_from_checkpoint(
        ckpt_path=str(teacher_path),
        device=torch.device(args_cli.device),
        verbose=False,
    )
    is_transformer, context = checkpoint_context(checkpoint)
    if not is_transformer:
        raise ValueError("teacher checkpoint is not a transformer")
    canonical_side = checkpoint_canonical_side(checkpoint)
    teacher_rng = capture_torch_rng_state()
    checkpoint_cfg = checkpoint_config(checkpoint)

    student = ReconnectingClient(
        args_cli.student_host,
        args_cli.student_port,
    )
    student_metadata = student.metadata()
    behavior_state_dims = int(student_metadata.get("state_dims", -1))
    if behavior_state_dims not in (18, 19, 21):
        raise ValueError(
            "DAgger behavior policy must use an 18-D, 19-D, or 21-D state; "
            f"metadata={student_metadata}"
        )
    bed_model = None
    bed_model_metadata: dict[str, Any] | None = None
    if args_cli.bed_xy_estimator:
        bed_model, bed_model_metadata = load_estimator(
            args_cli.bed_xy_estimator,
            device=args_cli.device,
        )
    if behavior_state_dims == 21 and bed_model is None:
        raise ValueError(
            "21-D behavior policy requires --bed_xy_estimator"
        )

    clearance_contract = {
        "version": SOURCE_CONTRACT_VERSION,
        "state_dim": STATE_DIM,
        "base_proprio_dim": 18,
        "feature_name": (
            "estimated_bucket_low_clearance_above_bed_rim_div_4m"
        ),
        "feature_scale_m": CLEARANCE_SCALE_M,
        "estimator": (
            "articulation FK plus cab-LiDAR dominant ground plane plus "
            "calibrated truck-rim height"
        ),
        "privileged_clearance_input": False,
    }
    root_metadata = {
        "env_args": {
            "env_name": task_name,
            "type": 1,
            "env_kwargs": {
                "student_observation_schema_version": (
                    STUDENT_OBS_SCHEMA_VERSION
                ),
                "clearance_vla_state_dim": STATE_DIM,
                "sensor_contract": sensor_contract(),
            },
        },
        "action_mode": str(raw_env.cfg.action_mode),
        "action_contract": (
            "privileged_teacher_correction_label_with_clean_or_mixed_execution"
        ),
        "array_coordinate_frame": "physical_machine",
        "student_observation_coordinate_frame": "physical_machine",
        "student_action_coordinate_frame": "physical_machine",
        "teacher_obs_coordinate_frame": "canonical_left",
        "teacher_side_canonicalization": canonicalization_metadata(
            canonical_side
        ),
        "teacher_checkpoint": str(teacher_path),
        "teacher_checkpoint_sha256": sha256_file(teacher_path),
        "teacher_context_length": int(context),
        "teacher_training_dataset": str(
            checkpoint_cfg.get("train", {}).get("data", "")
        ),
        "student_behavior_checkpoint_label": str(
            args_cli.student_checkpoint_label
        ),
        "student_behavior_server_metadata": student_metadata,
        "student_behavior_usage": "DAgger state visitation only",
        "new_model_initialization": (
            "separate_finetune_from_bedxy_checkpoint_7500"
            if args_cli.height_return_mode
            else (
                "separate_finetune_from_clearance_checkpoint_15000"
                if args_cli.bed_centering_mode
                else "pi05_base_not_behavior_checkpoint"
            )
        ),
        "sensor_contract": sensor_contract(),
        "side_camera_mounts": load_mount()["side_cameras"],
        "geometry_randomization": geometry_randomization_contract(),
        "visual_domain_randomization": {
            "collection": "none_clean_render",
            "training": "openpi_standard_resize",
            "cosmos": False,
        },
        "clearance_vla_contract": clearance_contract,
        "bed_xy_vla_contract": (
            {
                "version": 1,
                "state_dim": BED_XY_STATE_DIM,
                "base_state_dim": STATE_DIM,
                "feature_names": list(BED_XY_FEATURE_NAMES),
                "feature_scale_m": BED_XY_SCALE_M,
                "estimator_checkpoint": str(
                    Path(args_cli.bed_xy_estimator).resolve()
                ),
                "estimator_metadata": bed_model_metadata,
                "privileged_runtime_input": False,
            }
            if bed_model is not None
            else None
        ),
        "dataset_mix": {
            MODE_CLEAN: int(args_cli.clean_demos),
            MODE_DAGGER: int(args_cli.dagger_demos),
        },
        "production_mix": production_mix,
        "dagger_intervention": {
            "min_student_steps": int(args_cli.dagger_min_student_steps),
            "fallback_step": int(args_cli.dagger_fallback_step),
            "disagreement_linf": float(
                args_cli.dagger_disagreement_threshold
            ),
            "disagreement_hold_steps": int(
                args_cli.dagger_disagreement_hold_steps
            ),
            "clearance_trigger_m": float(
                args_cli.dagger_clearance_trigger_m
            ),
            "teacher_controls_after_trigger": True,
            "bed_centering_mode": bool(args_cli.bed_centering_mode),
            "bed_centering_perturb_start": int(
                args_cli.bed_centering_perturb_start
            ),
            "bed_centering_perturb_steps": int(
                args_cli.bed_centering_perturb_steps
            ),
            "bed_centering_swing_bias": float(
                args_cli.bed_centering_swing_bias
            ),
            "height_return_mode": bool(args_cli.height_return_mode),
            "height_perturb_start": int(
                args_cli.height_perturb_start
            ),
            "height_perturb_steps": int(
                args_cli.height_perturb_steps
            ),
            "height_boom_bias": float(args_cli.height_boom_bias),
            "mixed_swing_bias": float(args_cli.mixed_swing_bias),
            "return_stall_steps": int(args_cli.return_stall_steps),
            "return_trigger_mass_kg": float(
                args_cli.return_trigger_mass_kg
            ),
            "return_trigger_bucket_mass_kg": float(
                args_cli.return_trigger_bucket_mass_kg
            ),
        },
    }

    focus_targets = (
        _height_return_focus_targets(int(args_cli.dagger_demos))
        if args_cli.height_return_mode
        else {
            side: {focus: 0 for focus in TARGETED_FOCUSES}
            for side in ("left", "right")
        }
    )
    root_metadata["height_return_focus_targets"] = focus_targets
    accepted_by_mode_side = {
        MODE_CLEAN: {"left": 0, "right": 0},
        MODE_DAGGER: {"left": 0, "right": 0},
    }
    accepted_by_focus_side = {
        side: {focus: 0 for focus in TARGETED_FOCUSES}
        for side in ("left", "right")
    }
    attempted_by_focus_side = {
        side: {focus: 0 for focus in TARGETED_FOCUSES}
        for side in ("left", "right")
    }
    accepted = 0
    attempts = 0
    horizon_steps = int(round(args_cli.horizon_s * POLICY_HZ))
    print(
        f"[vla-collect] target={target_demos} "
        f"mix={args_cli.clean_demos}-clean/"
        f"{args_cli.dagger_demos}-DAgger "
        "labels=teacher1600 new_model_init="
        + (
            "bedxy_ckpt7500_finetune"
            if args_cli.height_return_mode
            else (
                "clearance_ckpt15000_finetune"
                if args_cli.bed_centering_mode
                else "pi05_base"
            )
        ),
        flush=True,
    )

    try:
        with StudentDatasetWriter(
            args_cli.output,
            root_metadata=root_metadata,
            valid_fraction=args_cli.valid_fraction,
        ) as writer, torch.inference_mode():
            while accepted < target_demos and attempts < args_cli.max_attempts:
                env.reset()
                scene = sample_teacher_scene(scene_rng, attempts)
                side = scene.truck_side
                mode = _target_mode(
                    accepted_by_mode_side,
                    side,
                    int(args_cli.clean_demos),
                    int(args_cli.dagger_demos),
                )
                if (
                    mode == MODE_DAGGER
                    and args_cli.height_return_mode
                    and sum(accepted_by_focus_side[side].values())
                    >= sum(focus_targets[side].values())
                ):
                    print(
                        f"[vla-collect] attempt={attempts:04d} "
                        f"side={side} skip=focus_side_quota_full",
                        flush=True,
                    )
                    attempts += 1
                    continue
                recovery_focus = (
                    _target_recovery_focus(
                        accepted_by_focus_side,
                        attempted_by_focus_side,
                        focus_targets,
                        side,
                    )
                    if mode == MODE_DAGGER
                    and args_cli.height_return_mode
                    else (
                        "bed_centering"
                        if mode == MODE_DAGGER
                        and args_cli.bed_centering_mode
                        else "general"
                    )
                )
                if (
                    mode == MODE_DAGGER
                    and args_cli.height_return_mode
                ):
                    attempted_by_focus_side[side][recovery_focus] += 1
                apply_teacher_scene(raw_env, scene)
                obs_dict, _ = env.reset()
                if str(raw_env.truck_layout(0).side) != side:
                    raise RuntimeError("truck-side application mismatch")
                restore_torch_rng_state(teacher_rng)
                teacher.start_episode()
                student.reset()
                physical_obs = _obs_np(obs_dict)
                canonical_obs = canonicalize_observations(
                    physical_obs,
                    side,
                    canonical_side,
                )
                history = deque(
                    (canonical_obs.copy() for _ in range(context)),
                    maxlen=context,
                )
                buffer = EpisodeBuffer()
                clearances: list[float] = []
                clearance_confidences: list[float] = []
                interventions: list[int] = []
                student_teacher_linf: list[float] = []
                estimated_bed_error_xy: list[np.ndarray] = []
                raw_bed_center_xy: list[np.ndarray] = []
                tracked_bed_center_xy: list[np.ndarray] = []
                truth_bed_error_xy: list[np.ndarray] = []
                bed_centering_perturbations: list[float] = []
                height_boom_perturbations: list[float] = []
                return_stall_masks: list[int] = []
                metric_samples: list[dict[str, float]] = []
                previous_load = int(raw_env.states[0].load)
                student_chunk = np.zeros((1, 4), np.float32)
                chunk_cursor = 1
                intervened = False
                intervention_reason = ""
                intervention_step = -1
                disagreement_run = 0
                bed_tracker = BedXYTracker(window=BED_XY_TRACKER_WINDOW)
                return_stall_started = False
                return_stall_count = 0

                for step in range(horizon_steps):
                    canonical_action = np.asarray(
                        teacher(
                            {
                                "flat": np.stack(
                                    history,
                                    axis=0,
                                ).astype(np.float32)
                            }
                        ),
                        np.float32,
                    ).reshape(-1)
                    teacher_rng = capture_torch_rng_state()
                    teacher_action = physicalize_actions(
                        np.clip(canonical_action, -1.0, 1.0)[None],
                        side,
                        canonical_side,
                    )[0]

                    sensors = student_sensor_observations(raw_env)
                    clearance = estimate_clearance(raw_env)
                    estimated_clearance = float(clearance.clearance_m[0])
                    confidence = float(clearance.ground_confidence[0])
                    if not np.isfinite(estimated_clearance):
                        raise RuntimeError("clearance estimator returned NaN")
                    base_proprio = student_proprio_from_teacher_obs(
                        physical_obs
                    )
                    bed_error = np.zeros(2, np.float32)
                    bed_truth = np.zeros(2, np.float32)
                    if bed_model is not None:
                        bucket_xy = bucket_xy_from_fk(raw_env)
                        bed = estimate_bed_xy(
                            bed_model,
                            sensors["scan"],
                            base_proprio,
                            sensors["rgb"],
                            sensors["rgb_left"],
                            sensors["rgb_right"],
                            bucket_xy,
                        )
                        tracked_center = bed_tracker.update(
                            bed.bed_center_xy_m[0]
                        )
                        bed_error = tracked_center - bucket_xy[0]
                        bed_truth = (
                            bed_center_from_layout(
                                raw_env.truck_layout(0)
                            )
                            - bucket_xy[0]
                        ).astype(np.float32)
                        if not np.isfinite(bed_error).all():
                            raise RuntimeError(
                                "bed X/Y estimator returned NaN"
                            )

                    student_action = teacher_action.copy()
                    if mode == MODE_DAGGER and not intervened:
                        if chunk_cursor >= len(student_chunk):
                            result = student.infer(
                                _student_observation(
                                    sensors,
                                    physical_obs,
                                    estimated_clearance,
                                    bed_error,
                                    behavior_state_dims,
                                )
                            )
                            student_chunk = np.asarray(
                                result.get("actions"),
                                np.float32,
                            )
                            if (
                                student_chunk.ndim != 2
                                or student_chunk.shape[1] < 4
                                or not np.isfinite(student_chunk).all()
                            ):
                                intervened = True
                                intervention_reason = "invalid_student_chunk"
                                intervention_step = step
                                student_chunk = np.zeros((1, 4), np.float32)
                            student_chunk = np.clip(
                                student_chunk[
                                    : args_cli.student_execution_horizon,
                                    :4,
                                ],
                                -1.0,
                                1.0,
                            )
                            chunk_cursor = 0
                        if not intervened:
                            student_action = student_chunk[
                                chunk_cursor
                            ].copy()
                            chunk_cursor += 1
                    perturbation = 0.0
                    boom_perturbation = 0.0
                    return_stall = 0
                    if (
                        mode == MODE_DAGGER
                        and args_cli.bed_centering_mode
                        and not intervened
                        and args_cli.bed_centering_perturb_start
                        <= step
                        < (
                            args_cli.bed_centering_perturb_start
                            + args_cli.bed_centering_perturb_steps
                        )
                    ):
                        direction = (
                            1.0
                            if (attempts + int(side == "right")) % 2 == 0
                            else -1.0
                        )
                        perturbation = (
                            direction
                            * float(args_cli.bed_centering_swing_bias)
                        )
                        student_action[0] = np.clip(
                            student_action[0] + perturbation,
                            -1.0,
                            1.0,
                        )
                    if (
                        mode == MODE_DAGGER
                        and args_cli.height_return_mode
                        and recovery_focus
                        in (FOCUS_HIGH_CLEARANCE, FOCUS_MIXED)
                        and not intervened
                        and args_cli.height_perturb_start
                        <= step
                        < (
                            args_cli.height_perturb_start
                            + args_cli.height_perturb_steps
                        )
                    ):
                        boom_perturbation = float(
                            args_cli.height_boom_bias
                        )
                        student_action[1] = np.clip(
                            student_action[1] + boom_perturbation,
                            -1.0,
                            1.0,
                        )
                        if recovery_focus == FOCUS_MIXED:
                            direction = (
                                1.0
                                if (
                                    attempts
                                    + int(side == "right")
                                )
                                % 2
                                == 0
                                else -1.0
                            )
                            perturbation = (
                                direction
                                * float(args_cli.mixed_swing_bias)
                            )
                            student_action[0] = np.clip(
                                student_action[0] + perturbation,
                                -1.0,
                                1.0,
                            )
                    state_before_action = raw_env.states[0]
                    if (
                        mode == MODE_DAGGER
                        and args_cli.height_return_mode
                        and recovery_focus == FOCUS_RETURN_STALL
                        and not intervened
                    ):
                        if (
                            not return_stall_started
                            and float(
                                state_before_action.delivered_mass_kg
                            )
                            >= float(args_cli.return_trigger_mass_kg)
                            and float(
                                state_before_action.bucket_mass_kg
                            )
                            <= float(
                                args_cli.return_trigger_bucket_mass_kg
                            )
                        ):
                            return_stall_started = True
                        if (
                            return_stall_started
                            and return_stall_count
                            < int(args_cli.return_stall_steps)
                        ):
                            student_action[0] = 0.0
                            return_stall = 1
                            return_stall_count += 1

                    disagreement = float(
                        np.max(np.abs(student_action - teacher_action))
                    )
                    if (
                        mode == MODE_DAGGER
                        and not intervened
                        and step >= args_cli.dagger_min_student_steps
                    ):
                        disagreement_run = (
                            disagreement_run + 1
                            if disagreement
                            >= args_cli.dagger_disagreement_threshold
                            else 0
                        )
                        reason = ""
                        if (
                            args_cli.height_return_mode
                            and recovery_focus
                            in (FOCUS_HIGH_CLEARANCE, FOCUS_MIXED)
                            and step
                            >= (
                                args_cli.height_perturb_start
                                + args_cli.height_perturb_steps
                            )
                        ):
                            reason = (
                                f"{recovery_focus}_perturbation_recovery"
                            )
                        elif (
                            args_cli.height_return_mode
                            and recovery_focus == FOCUS_RETURN_STALL
                            and return_stall_started
                            and return_stall_count
                            >= int(args_cli.return_stall_steps)
                            and not return_stall
                        ):
                            reason = "return_stall_recovery"
                        elif (
                            args_cli.bed_centering_mode
                            and step
                            >= (
                                args_cli.bed_centering_perturb_start
                                + args_cli.bed_centering_perturb_steps
                            )
                        ):
                            reason = "bed_centering_perturbation_recovery"
                        elif (
                            not args_cli.bed_centering_mode
                            and not args_cli.height_return_mode
                            and
                            estimated_clearance
                            >= args_cli.dagger_clearance_trigger_m
                            and float(student_action[1])
                            > float(teacher_action[1]) + 0.02
                        ):
                            reason = "high_clearance_boom_disagreement"
                        elif (
                            not args_cli.bed_centering_mode
                            and not args_cli.height_return_mode
                            and disagreement_run
                            >= args_cli.dagger_disagreement_hold_steps
                        ):
                            reason = "sustained_action_disagreement"
                        elif (
                            not args_cli.bed_centering_mode
                            and not args_cli.height_return_mode
                            and int(raw_env.states[0].collision_steps) > 0
                        ):
                            reason = "collision_guard"
                        elif (
                            not args_cli.bed_centering_mode
                            and not args_cli.height_return_mode
                            and step >= args_cli.dagger_fallback_step
                        ):
                            reason = "scheduled_recovery"
                        if reason:
                            intervened = True
                            intervention_reason = reason
                            intervention_step = step

                    executed_action = (
                        teacher_action.copy()
                        if mode == MODE_CLEAN or intervened
                        else student_action.copy()
                    )
                    state = raw_env.states[0]
                    buffer.append(
                        proprio=student_proprio_from_teacher_obs(physical_obs),
                        rgb=sensors["rgb"][0].detach().cpu().numpy(),
                        rgb_left=sensors["rgb_left"][0].detach().cpu().numpy(),
                        rgb_right=sensors["rgb_right"][0].detach().cpu().numpy(),
                        depth=sensors["depth"][0].detach().cpu().numpy(),
                        scan=sensors["scan"][0].detach().cpu().numpy(),
                        teacher_obs=canonical_obs,
                        action=teacher_action,
                        action_executed=executed_action,
                        delivered_mass_kg=float(state.delivered_mass_kg),
                        bucket_mass_kg=float(state.bucket_mass_kg),
                        collision_steps=int(state.collision_steps),
                    )
                    clearances.append(estimated_clearance)
                    clearance_confidences.append(confidence)
                    estimated_bed_error_xy.append(bed_error.copy())
                    raw_bed_center_xy.append(
                        (
                            bed.bed_center_xy_m[0]
                            if bed_model is not None
                            else np.zeros(2, np.float32)
                        ).copy()
                    )
                    tracked_bed_center_xy.append(
                        (
                            tracked_center
                            if bed_model is not None
                            else np.zeros(2, np.float32)
                        ).copy()
                    )
                    truth_bed_error_xy.append(bed_truth.copy())
                    bed_centering_perturbations.append(perturbation)
                    height_boom_perturbations.append(
                        boom_perturbation
                    )
                    return_stall_masks.append(return_stall)
                    interventions.append(
                        int(mode == MODE_DAGGER and intervened)
                    )
                    student_teacher_linf.append(disagreement)

                    obs_dict, _, terminated, truncated, _ = env.step(
                        torch.as_tensor(
                            executed_action[None],
                            device=raw_env.device,
                            dtype=torch.float32,
                        )
                    )
                    restore_torch_rng_state(teacher_rng)
                    sample, previous_load = _metrics(
                        raw_env,
                        executed_action,
                        previous_load,
                    )
                    metric_samples.append(sample)
                    physical_obs = _obs_np(obs_dict)
                    canonical_obs = canonicalize_observations(
                        physical_obs,
                        side,
                        canonical_side,
                    )
                    history.append(canonical_obs.copy())
                    if bool(terminated[0]) or bool(truncated[0]):
                        break

                summary = episode_summary(
                    metric_samples,
                    partial_success_mass_kg=args_cli.partial_success_mass_kg,
                    success_mass_kg=args_cli.success_mass_kg,
                    max_spillage_ratio=args_cli.max_spillage_ratio,
                )
                if production_mix:
                    mode_side_quota = (
                        35 if mode == MODE_CLEAN else 15
                    )
                    quota_available = (
                        accepted_by_mode_side[mode][side] < mode_side_quota
                    )
                else:
                    mode_target = (
                        args_cli.clean_demos
                        if mode == MODE_CLEAN
                        else args_cli.dagger_demos
                    )
                    side_target = mode_target // 2 + int(
                        side == "left" and mode_target % 2
                    )
                    quota_available = (
                        accepted_by_mode_side[mode][side] < side_target
                    )
                if (
                    mode == MODE_DAGGER
                    and args_cli.height_return_mode
                ):
                    quota_available = (
                        quota_available
                        and accepted_by_focus_side[side][recovery_focus]
                        < focus_targets[side][recovery_focus]
                    )
                quality = bool(summary.get("cycle_success", False))
                if mode == MODE_DAGGER:
                    quality = quality and intervened
                keep = quality and quota_available
                print(
                    f"[vla-collect] attempt={attempts:04d} mode={mode} "
                    f"side={side} keep={int(keep)} "
                    f"cycle={int(summary.get('cycle_success', False))} "
                    f"intervene={intervention_step} "
                    f"reason={intervention_reason or '-'} "
                    f"focus={recovery_focus} "
                    f"mass={summary['final_delivered_mass_kg']:.0f}kg "
                    "spill="
                    f"{100.0 * float(summary['spillage_ratio']):.1f}% "
                    f"return={int(summary.get('return_completed', False))} "
                    "dump_clearance="
                    f"{float(summary.get('mean_clearance') or 0.0):.2f}m "
                    f"accepted={accepted}/{target_demos}",
                    flush=True,
                )
                if keep:
                    name = writer.add_episode(
                        buffer,
                        episode_metadata={
                            "attempt_index": attempts,
                            "collection_mode": mode,
                            "dagger_intervention_step": intervention_step,
                            "dagger_intervention_reason": (
                                intervention_reason or "not_applicable"
                            ),
                            "recovery_focus": recovery_focus,
                            "student_teacher_max_linf": float(
                                max(student_teacher_linf)
                            ),
                            **scene_sample_metadata(scene),
                            "metrics": summary,
                        },
                    )
                    group = writer.data[name]
                    group.create_dataset(
                        "estimated_clearance_m",
                        data=np.asarray(clearances, np.float32),
                    )
                    group.create_dataset(
                        "clearance_ground_confidence",
                        data=np.asarray(clearance_confidences, np.float32),
                    )
                    group.create_dataset(
                        "dagger_intervention",
                        data=np.asarray(interventions, np.uint8),
                    )
                    group.create_dataset(
                        "student_teacher_linf",
                        data=np.asarray(student_teacher_linf, np.float32),
                    )
                    if bed_model is not None:
                        group.create_dataset(
                            "estimated_bed_error_xy_m",
                            data=np.asarray(
                                estimated_bed_error_xy,
                                np.float32,
                            ),
                        )
                        group.create_dataset(
                            "truth_bed_error_xy_m",
                            data=np.asarray(
                                truth_bed_error_xy,
                                np.float32,
                            ),
                        )
                        group.create_dataset(
                            "raw_bed_center_xy_m",
                            data=np.asarray(
                                raw_bed_center_xy,
                                np.float32,
                            ),
                        )
                        group.create_dataset(
                            "tracked_bed_center_xy_m",
                            data=np.asarray(
                                tracked_bed_center_xy,
                                np.float32,
                            ),
                        )
                        group.create_dataset(
                            "bed_centering_swing_perturbation",
                            data=np.asarray(
                                bed_centering_perturbations,
                                np.float32,
                            ),
                        )
                        group.create_dataset(
                            "height_boom_perturbation",
                            data=np.asarray(
                                height_boom_perturbations,
                                np.float32,
                            ),
                        )
                        group.create_dataset(
                            "return_stall_mask",
                            data=np.asarray(
                                return_stall_masks,
                                np.uint8,
                            ),
                        )
                    writer.file.flush()
                    accepted_by_mode_side[mode][side] += 1
                    if (
                        mode == MODE_DAGGER
                        and args_cli.height_return_mode
                    ):
                        accepted_by_focus_side[side][
                            recovery_focus
                        ] += 1
                    accepted += 1
                attempts += 1

            if accepted < target_demos:
                raise RuntimeError(
                    f"collected {accepted}/{target_demos} "
                    f"after {attempts} attempts"
                )
    finally:
        env.close()

    print(
        f"[vla-collect] published={accepted} "
        f"counts={json.dumps(accepted_by_mode_side, sort_keys=True)} "
        "focus_counts="
        f"{json.dumps(accepted_by_focus_side, sort_keys=True)} "
        f"client_reconnects={student.reconnects} "
        f"output={Path(args_cli.output).resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
