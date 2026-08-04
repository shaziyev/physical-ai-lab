"""Closed-loop evaluation of a served three-camera pi0.5 excavator policy."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OPENPI_CLIENT))

import h5py  # noqa: E402, F401  (preload the Isaac-compatible HDF5 DLL)
from isaaclab.app import AppLauncher  # noqa: E402

from data_pipeline.mathscavator9000.contracts.success_metrics import (  # noqa: E402
    MIN_SUCCESS_DELIVERED_MASS_KG,
    TARGET_SUCCESS_DELIVERED_MASS_KG,
)
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    DEFAULT_TASK_CONFIG,
    POLICY_HZ,
    episode_length_s,
)

DEFAULT_PROMPT = "load one scoop of soil into the haul truck"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_config", default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--task", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--checkpoint_label", required=True)
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--horizon_s", type=float, default=25.0)
    parser.add_argument("--execution_horizon", type=int, default=8)
    parser.add_argument(
        "--temporal_ensemble",
        action="store_true",
        help=(
            "Query every --query_every steps and blend every prediction still "
            "covering the current step, instead of executing "
            "--execution_horizon actions of one chunk open loop."
        ),
    )
    parser.add_argument(
        "--query_every",
        type=int,
        default=2,
        help="Steps between queries when --temporal_ensemble is set.",
    )
    parser.add_argument(
        "--ensemble_decay",
        type=float,
        default=0.15,
        help=(
            "Exponential weight decay per step of chunk age. 0 averages all "
            "active predictions equally; larger values favour the newest."
        ),
    )
    parser.add_argument(
        "--samples_per_query",
        type=int,
        default=1,
        help=(
            "Independent chunks drawn per observation and averaged, reducing "
            "flow-matching sampler variance by 1/sqrt(n)."
        ),
    )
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
    parser.add_argument(
        "--max_spillage_ratio",
        type=float,
        default=None,
        help=(
            "Optional strict upper bound on the retained-load spillage "
            "proxy; e.g. 0.2 requires spillage <20%%."
        ),
    )
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--env_override", action="append", default=[])
    parser.add_argument(
        "--rigged_truck",
        action="store_true",
        help=(
            "Replace the legacy kinematic truck with the 8-body, 7-DOF "
            "haul_truck_rigged.usda asset and its finalized collision geometry."
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--bed_xy_estimator",
        default="",
        help=(
            "Required for a served 21-D policy. Path to the deployable "
            "RGB/LiDAR/proprio bed-center estimator checkpoint."
        ),
    )
    parser.add_argument(
        "--video_dir",
        default="",
        help="Optional directory for one front+side-PiP MP4 per episode.",
    )
    parser.add_argument("--video_width", type=int, default=1280)
    parser.add_argument("--video_height", type=int, default=720)
    parser.add_argument("--video_fps", type=float, default=float(POLICY_HZ))
    parser.add_argument(
        "--overwrite_videos",
        action="store_true",
        help="Replace existing episode MP4s in --video_dir.",
    )
    parser.add_argument(
        "--hud",
        action="store_true",
        help=(
            "Record through display-only high-resolution cameras and burn in "
            "live bucket load and carry-referenced spill. The policy keeps "
            "reading its own 128x128 streams, so behaviour is unchanged; the "
            "HUD cameras only add render cost. Frames are buffered and written "
            "at episode end because spill needs the post-hoc carry reference."
        ),
    )
    parser.add_argument(
        "--hud_cam_width",
        type=int,
        default=1920,
        help="Width of the display-only front camera used by --hud.",
    )
    parser.add_argument(
        "--hud_cam_height",
        type=int,
        default=1080,
        help="Height of the display-only front camera used by --hud.",
    )
    parser.add_argument(
        "--hud_end_card_s",
        type=float,
        default=2.0,
        help="Seconds of end card stating the grader verdict for the episode.",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402

from data_pipeline.common.config_utils import (  # noqa: E402
    load_task_config,
    parse_overrides,
    write_json_atomic,
)
from data_pipeline.mathscavator9000.replay.replay_common import build_env_cfg  # noqa: E402
from models.mathscavator9000.student_bc_transformer.contracts import (  # noqa: E402
    LIDAR_AZIMUTH_BINS,
    LIDAR_CHANNELS,
    RGB_HEIGHT,
    RGB_WIDTH,
    student_proprio_from_teacher_obs,
)
from models.mathscavator9000.student_bc_transformer.multicam_video import compose_multicam_frame  # noqa: E402
from models.mathscavator9000.student_bc_transformer.randomization import (  # noqa: E402
    apply_teacher_scene,
    geometry_randomization_contract,
    sample_teacher_scene,
    scene_sample_metadata,
)
from models.mathscavator9000.student_bc_transformer.sensors import (  # noqa: E402
    configure_student_sensors,
    student_rgb_observations,
    student_sensor_observations,
)
from models.mathscavator9000.student_vla_pi05 import hud_overlay  # noqa: E402
from models.mathscavator9000.student_vla_pi05.action_ensemble import ChunkEnsembler  # noqa: E402
from models.mathscavator9000.student_vla_pi05.bed_xy_estimator import (  # noqa: E402
    BED_XY_TRACKER_WINDOW,
    BedXYEstimator,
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
from models.mathscavator9000.teacher_bc_transformer.eval_metrics import aggregate, episode_summary  # noqa: E402
from robots.mathscavator9000.constants import BED_RIM_Z  # noqa: E402
from robots.mathscavator9000.sensors import (  # noqa: E402
    browser_rgb,
    browser_side_rgb,
)

ACTION_DIM = 4
ACTION_HORIZON = 16


class ReconnectingClient:
    def __init__(self, host: str, port: int):
        self.host = host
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


def _policy_observation(
    raw_env,
    obs_dict: dict[str, Any],
    state_dims: int,
    bed_xy_model: BedXYEstimator | None,
    bed_xy_tracker: BedXYTracker | None,
) -> dict[str, Any]:
    physical = obs_dict["policy"][0].detach().cpu().numpy().astype(np.float32)
    base_state = student_proprio_from_teacher_obs(physical)
    state = base_state
    if state_dims in (19, 21):
        clearance = estimate_clearance(raw_env)
        state = append_clearance_state(
            state,
            float(clearance.clearance_m[0]),
        )
    if state_dims == 21:
        if bed_xy_model is None or bed_xy_tracker is None:
            raise RuntimeError(
                "21-D policy observation requires the bed X/Y estimator "
                "and episode tracker"
            )
        sensors = student_sensor_observations(raw_env)
        bucket_xy = bucket_xy_from_fk(raw_env)
        bed = estimate_bed_xy(
            bed_xy_model,
            sensors["scan"],
            base_state,
            sensors["rgb"],
            sensors["rgb_left"],
            sensors["rgb_right"],
            bucket_xy,
        )
        tracked_center = bed_xy_tracker.update(bed.bed_center_xy_m[0])
        state = append_bed_xy_state(
            state,
            tracked_center - bucket_xy[0],
        )
        rgb = sensors
    elif state_dims in (18, 19):
        rgb = student_rgb_observations(raw_env)
    else:
        raise ValueError(
            f"served policy must declare 18, 19, or 21 state dimensions; "
            f"got {state_dims}"
        )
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
        "prompt": str(args_cli.prompt),
    }


def _metric_sample(
    raw_env,
    action: np.ndarray,
    previous_load: int,
) -> tuple[dict[str, float], int]:
    state = raw_env.states[0]
    dump_event = int(int(state.load) < int(previous_load) and bool(state.over_bed))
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


def _encode_frame(frame: np.ndarray) -> np.ndarray:
    """JPEG-compress one captured frame for the deferred HUD pass.

    A 25 s episode at 10 Hz holds 250 frames; kept raw at 1080p plus two 540p
    side views that is roughly 2.3 GB per episode. Encoded it is about 125 MB.
    Channel order is irrelevant here as long as encode and decode agree, so the
    array is passed through untouched and interpreted on the way out.
    """

    ok, buffer = cv2.imencode(
        ".jpg",
        np.ascontiguousarray(frame),
        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
    )
    if not ok:
        raise RuntimeError("failed to encode HUD frame")
    return buffer


def _write_hud_video(
    buffered: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    samples: list[dict[str, float]],
    summary: dict[str, Any],
    video_path: Path,
    partial_video_path: Path,
    *,
    episode_index: int,
    truck_side: str,
) -> None:
    """Render buffered frames with telemetry and write the episode MP4."""

    if not buffered:
        return
    size = (int(args_cli.video_width), int(args_cli.video_height))
    writer = cv2.VideoWriter(
        str(partial_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args_cli.video_fps),
        size,
    )
    if not writer.isOpened():
        raise RuntimeError(f"unable to open video writer: {partial_video_path}")

    track = hud_overlay.spill_track(samples, summary)
    header = (
        f"pi0.5 checkpoint {args_cli.checkpoint_label}   "
        f"episode {episode_index + 1:02d}/{int(args_cli.num_episodes):02d}   "
        f"{truck_side.upper()} truck"
    )
    subheader = (
        f"execution horizon {int(args_cli.execution_horizon)}   "
        f"success gate: >={float(args_cli.success_mass_kg):.0f} kg delivered, "
        f"spill <{float(args_cli.max_spillage_ratio) * 100.0:.0f}%, "
        "return complete, zero bed contact"
        if args_cli.max_spillage_ratio is not None
        else f"execution horizon {int(args_cli.execution_horizon)}"
    )
    frame = None
    try:
        for index, (front, left, right) in enumerate(buffered):
            if index >= len(track):
                break
            frame = hud_overlay.render_frame(
                cv2.imdecode(front, cv2.IMREAD_COLOR),
                cv2.imdecode(left, cv2.IMREAD_COLOR),
                cv2.imdecode(right, cv2.IMREAD_COLOR),
                entry=track[index],
                header=header,
                subheader=subheader,
                elapsed_s=(index + 1) / float(POLICY_HZ),
                spill_gate=(
                    None
                    if args_cli.max_spillage_ratio is None
                    else float(args_cli.max_spillage_ratio)
                ),
                output_size=size,
            )
            writer.write(frame)
        end_card_frames = int(
            round(max(float(args_cli.hud_end_card_s), 0.0) * float(args_cli.video_fps))
        )
        if frame is not None and end_card_frames > 0:
            card = hud_overlay.render_end_card(frame, summary, header=header)
            for _ in range(end_card_frames):
                writer.write(card)
    finally:
        writer.release()
    partial_video_path.replace(video_path)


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
    clipped_values = int(np.count_nonzero(np.abs(clipped - chunk) > 1.0e-7))
    return clipped, clipped_values


def _run_episode(
    env,
    raw_env,
    client: ReconnectingClient,
    episode_index: int,
    scene_rng: np.random.Generator,
    state_dims: int,
    bed_xy_model: BedXYEstimator | None,
) -> dict[str, Any]:
    print(f"[vla-eval] starting ep={episode_index:02d}", flush=True)
    scene = sample_teacher_scene(scene_rng, episode_index)
    apply_teacher_scene(raw_env, scene)
    print(
        f"[vla-eval] resetting ep={episode_index:02d} side={scene.truck_side}",
        flush=True,
    )
    obs_dict, _ = env.reset()
    if str(raw_env.truck_layout(0).side) != scene.truck_side:
        raise RuntimeError("applied truck side does not match sampled scene")
    client.reset()
    bed_xy_tracker = (
        BedXYTracker(window=BED_XY_TRACKER_WINDOW)
        if state_dims == 21
        else None
    )

    horizon_steps = max(1, int(round(float(args_cli.horizon_s) * POLICY_HZ)))
    execution_horizon = min(
        max(1, int(args_cli.execution_horizon)),
        ACTION_HORIZON,
    )
    samples: list[dict[str, float]] = []
    latencies: list[float] = []
    previous_load = int(raw_env.states[0].load)
    invalid_chunks = 0
    clipped_values = 0
    inference_count = 0
    step = 0
    writer: cv2.VideoWriter | None = None
    video_path: Path | None = None
    partial_video_path: Path | None = None
    # HUD mode defers writing: the spill denominator is the bucket load at the
    # carry commit, which is not resolvable until the episode has ended.
    hud_buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = (
        [] if (args_cli.video_dir and bool(args_cli.hud)) else None
    )
    if args_cli.video_dir:
        checkpoint_dir = (
            Path(args_cli.video_dir).resolve()
            / f"checkpoint_{args_cli.checkpoint_label}"
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        video_path = (
            checkpoint_dir
            / f"episode_{episode_index:02d}_{scene.truck_side}.mp4"
        )
        partial_video_path = video_path.with_name(
            f".{video_path.stem}.partial.mp4"
        )
        for candidate in (video_path, partial_video_path):
            if candidate.exists():
                if not bool(args_cli.overwrite_videos):
                    raise FileExistsError(
                        f"video already exists: {candidate}; "
                        "pass --overwrite_videos to replace it"
                    )
                candidate.unlink()
        if hud_buffer is None:
            writer = cv2.VideoWriter(
                str(partial_video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                float(args_cli.video_fps),
                (int(args_cli.video_width), int(args_cli.video_height)),
            )
            if not writer.isOpened():
                raise RuntimeError(
                    f"unable to open video writer: {partial_video_path}"
                )

    ensembler = ChunkEnsembler(
        ACTION_DIM,
        ACTION_HORIZON,
        execution_horizon=execution_horizon,
        temporal_ensemble=bool(args_cli.temporal_ensemble),
        query_every=max(1, int(args_cli.query_every)),
        ensemble_decay=float(args_cli.ensemble_decay),
    )
    samples_per_query = max(1, int(args_cli.samples_per_query))

    try:
        while step < horizon_steps:
            # Observed every step in both modes so the bed-X/Y tracker sees the
            # same number of updates regardless of query rate. Otherwise a
            # faster query rate would also silently improve the state estimate
            # and the two effects could not be separated.
            observation = _policy_observation(
                raw_env,
                obs_dict,
                state_dims,
                bed_xy_model,
                bed_xy_tracker,
            )
            if ensembler.should_query:
                started = time.perf_counter()
                drawn: list[np.ndarray] = []
                for _ in range(samples_per_query):
                    try:
                        result = client.infer(observation)
                        chunk, clipped = _validate_chunk(result.get("actions"))
                    except Exception as exc:
                        print(
                            f"[vla-eval] inference failed at step {step}: {exc}",
                            flush=True,
                        )
                        chunk, clipped = None, 0
                    inference_count += 1
                    clipped_values += clipped
                    if chunk is None:
                        invalid_chunks += 1
                    else:
                        drawn.append(chunk)
                latencies.append(time.perf_counter() - started)
                averaged = ChunkEnsembler.average(drawn)
                if averaged is not None:
                    ensembler.submit(step, averaged)

            action = ensembler.action(step)

            action_tensor = torch.as_tensor(
                action[None],
                device=raw_env.device,
                dtype=torch.float32,
            )
            obs_dict, _, terminated, truncated, _ = env.step(action_tensor)
            sample, previous_load = _metric_sample(
                raw_env,
                action,
                previous_load,
            )
            samples.append(sample)
            step += 1
            ensembler.advance(step)
            if hud_buffer is not None:
                left_hud, right_hud = browser_side_rgb(raw_env)
                hud_buffer.append(
                    (
                        _encode_frame(
                            browser_rgb(raw_env)[0].detach().cpu().numpy()
                        ),
                        _encode_frame(left_hud[0].detach().cpu().numpy()),
                        _encode_frame(right_hud[0].detach().cpu().numpy()),
                    )
                )
            elif writer is not None:
                rgb = student_rgb_observations(raw_env)
                state = raw_env.states[0]
                frame = compose_multicam_frame(
                    rgb["rgb"][0].detach().cpu().numpy(),
                    rgb["rgb_left"][0].detach().cpu().numpy(),
                    rgb["rgb_right"][0].detach().cpu().numpy(),
                    title=(
                        f"pi0.5 checkpoint {args_cli.checkpoint_label}  "
                        f"episode {episode_index + 1:02d}/"
                        f"{int(args_cli.num_episodes):02d}"
                    ),
                    status=(
                        f"{scene.truck_side.upper()} truck  "
                        f"t={step / float(POLICY_HZ):04.1f}s  "
                        f"bed={float(state.delivered_mass_kg):6.0f}kg  "
                        f"contact={int(state.collision_steps)}"
                    ),
                    output_size=(
                        int(args_cli.video_width),
                        int(args_cli.video_height),
                    ),
                )
                writer.write(frame)
            if bool(terminated[0]) or bool(truncated[0]):
                break
    finally:
        if writer is not None:
            writer.release()

    if (
        hud_buffer is None
        and video_path is not None
        and partial_video_path is not None
    ):
        partial_video_path.replace(video_path)

    summary = episode_summary(
        samples,
        partial_success_mass_kg=args_cli.partial_success_mass_kg,
        success_mass_kg=args_cli.success_mass_kg,
        max_spillage_ratio=args_cli.max_spillage_ratio,
    )
    latency = np.asarray(latencies, dtype=np.float64)
    summary.update(scene_sample_metadata(scene))
    summary.update(
        {
            "episode_index": int(episode_index),
            "inference_count": int(inference_count),
            "invalid_chunks": int(invalid_chunks),
            "clipped_action_values": int(clipped_values),
            "latency_mean_ms": float(latency.mean() * 1_000.0),
            "latency_p95_ms": float(np.percentile(latency, 95) * 1_000.0),
        }
    )
    if (
        hud_buffer is not None
        and video_path is not None
        and partial_video_path is not None
    ):
        _write_hud_video(
            hud_buffer,
            samples,
            summary,
            video_path,
            partial_video_path,
            episode_index=episode_index,
            truck_side=scene.truck_side,
        )
        hud_buffer.clear()
    if video_path is not None:
        summary["video_path"] = str(video_path)
    print(
        f"[vla-eval] ep={episode_index:02d} side={scene.truck_side} "
        f"success={int(summary['success'])} "
        f"return={int(summary.get('return_completed', False))} "
        f"cycle={int(summary.get('cycle_success', False))} "
        f"mass={summary['final_delivered_mass_kg']:.1f}kg "
        f"collision_steps={summary['collision_steps']}",
        flush=True,
    )
    return summary


def main() -> None:
    if int(args_cli.num_episodes) <= 0 or int(args_cli.num_episodes) % 2:
        raise ValueError("--num_episodes must be a positive even number")
    if not 1 <= int(args_cli.execution_horizon) <= ACTION_HORIZON:
        raise ValueError(f"--execution_horizon must lie in [1, {ACTION_HORIZON}]")
    if (
        args_cli.max_spillage_ratio is not None
        and not 0.0 <= float(args_cli.max_spillage_ratio) <= 1.0
    ):
        raise ValueError("--max_spillage_ratio must lie in [0, 1]")
    if args_cli.video_dir:
        if int(args_cli.video_width) < 640 or int(args_cli.video_height) < 360:
            raise ValueError("--video_width/--video_height must be at least 640x360")
        if abs(float(args_cli.video_fps) - float(POLICY_HZ)) > 1.0e-6:
            raise ValueError(
                f"--video_fps must match the {POLICY_HZ} Hz policy rate"
            )
    elif bool(args_cli.hud):
        raise ValueError("--hud requires --video_dir")
    if bool(args_cli.hud) and args_cli.max_spillage_ratio is None:
        # The HUD draws the pass/fail gate line on the spill bar; without a
        # threshold the colouring would imply a verdict that was never applied.
        raise ValueError("--hud requires --max_spillage_ratio")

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
        enable_side_cameras=True,
    )
    if bool(args_cli.rigged_truck):
        env_cfg.truck_rigged = True
    if bool(args_cli.hud):
        # Display-only renderers. The policy still reads the 128x128 streams
        # configured above, so enabling these cannot change behaviour -- they
        # only add RTX cost and let the recording show something watchable.
        env_cfg.enable_browser_camera = True
        env_cfg.browser_cam.width = int(args_cli.hud_cam_width)
        env_cfg.browser_cam.height = int(args_cli.hud_cam_height)
        env_cfg.enable_browser_side_cameras = True

    client = ReconnectingClient(args_cli.host, args_cli.port)
    server_metadata = client.metadata()
    state_dims = int(server_metadata.get("state_dims", -1))
    if state_dims not in (18, 19, 21):
        raise ValueError(
            "policy server metadata must declare state_dims=18, 19, or 21; "
            f"got {server_metadata}"
        )
    bed_xy_model: BedXYEstimator | None = None
    bed_xy_metadata: dict[str, Any] | None = None
    if state_dims == 21:
        if not args_cli.bed_xy_estimator:
            raise ValueError(
                "served 21-D policy requires --bed_xy_estimator"
            )
        estimator_path = Path(args_cli.bed_xy_estimator).resolve()
        if not estimator_path.is_file():
            raise FileNotFoundError(
                f"bed X/Y estimator not found: {estimator_path}"
            )
        bed_xy_model, bed_xy_metadata = load_bed_xy_estimator(
            estimator_path,
            device=str(args_cli.device),
        )
        print(
            f"[vla-eval] loaded bed X/Y estimator {estimator_path}",
            flush=True,
        )
    elif args_cli.bed_xy_estimator:
        raise ValueError(
            "--bed_xy_estimator is only valid for a served 21-D policy"
        )
    print(f"[vla-eval] server metadata: {server_metadata}", flush=True)

    env = gym.make(task_name, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    try:
        print(
            f"[vla-eval] beginning {int(args_cli.num_episodes)} episodes "
            f"with execution_horizon={int(args_cli.execution_horizon)}",
            flush=True,
        )
        scene_rng = np.random.default_rng(int(args_cli.seed))
        episodes: list[dict[str, Any]] = []
        with torch.inference_mode():
            for index in range(int(args_cli.num_episodes)):
                episodes.append(
                    _run_episode(
                        env,
                        raw_env,
                        client,
                        index,
                        scene_rng,
                        state_dims,
                        bed_xy_model,
                    )
                )
    finally:
        env.close()

    result = aggregate(
        checkpoint=str(args_cli.checkpoint_label),
        transformer=True,
        context=ACTION_HORIZON,
        episodes=episodes,
    )
    result.update(
        {
            "policy_type": "openpi_pi05_lora",
            "action_semantics": "normalized_direct_joint_rate_physical_machine_frame",
            "action_horizon": ACTION_HORIZON,
            "execution_horizon": int(args_cli.execution_horizon),
            "action_selection": {
                "temporal_ensemble": bool(args_cli.temporal_ensemble),
                "query_every": (
                    max(1, int(args_cli.query_every))
                    if bool(args_cli.temporal_ensemble)
                    else int(args_cli.execution_horizon)
                ),
                "ensemble_decay": float(args_cli.ensemble_decay),
                "samples_per_query": max(1, int(args_cli.samples_per_query)),
                "observation_rate_hz": float(POLICY_HZ),
            },
            "prompt": str(args_cli.prompt),
            "truck": {
                "asset": (
                    "assets/komatsu_hd785/haul_truck_rigged.usda"
                    if bool(args_cli.rigged_truck)
                    else str(env_cfg.truck_usd)
                ),
                "rigged": bool(args_cli.rigged_truck),
                "collisions": True,
                "collider_finalization": (
                    {"bed": "sdf", "chassis": "tuned"}
                    if bool(args_cli.rigged_truck)
                    else None
                ),
            },
            "success_contract": {
                "delivered_mass_kg_min": float(args_cli.success_mass_kg),
                "spillage_ratio_strict_max": (
                    None
                    if args_cli.max_spillage_ratio is None
                    else float(args_cli.max_spillage_ratio)
                ),
                "spillage_definition": (
                    "(bucket load at inferred DIG-to-CARRY transition - "
                    "bed mass delivered after that transition) / carry load"
                ),
                "return_required": True,
                "collision_steps_max": 0,
            },
            "state_dims": state_dims,
            "clearance_feature": (
                "online_lidar_fk_bucket_low_clearance_div_4m"
                if state_dims in (19, 21)
                else None
            ),
            "bed_xy_feature": (
                "online_tracked_estimated_bed_center_minus_bucket_xy_div_10m"
                if state_dims == 21
                else None
            ),
            "bed_xy_estimator": (
                {
                    "path": str(Path(args_cli.bed_xy_estimator).resolve()),
                    "metadata": bed_xy_metadata,
                    "tracker_window": BED_XY_TRACKER_WINDOW,
                }
                if state_dims == 21
                else None
            ),
            "server_metadata": server_metadata,
            "client_reconnects": int(client.reconnects),
            "total_invalid_chunks": int(
                sum(episode["invalid_chunks"] for episode in episodes)
            ),
            "total_clipped_action_values": int(
                sum(episode["clipped_action_values"] for episode in episodes)
            ),
            "latency_mean_ms": float(
                np.mean([episode["latency_mean_ms"] for episode in episodes])
            ),
            "latency_p95_ms": float(
                np.max([episode["latency_p95_ms"] for episode in episodes])
            ),
            "geometry_randomization": geometry_randomization_contract(),
        }
    )
    write_json_atomic(args_cli.output, result)
    print(
        f"[vla-eval] checkpoint={args_cli.checkpoint_label} "
        f"success={result['success_rate']:.3f} "
        f"return={result['return_completion_rate']:.3f} "
        f"cycle={result['cycle_success_rate']:.3f} "
        f"mass={result['mean_final_delivered_mass_kg']:.1f}kg",
        flush=True,
    )
    print(f"[vla-eval] wrote {Path(args_cli.output).resolve()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print(
            f"[vla-eval] fatal {type(exc).__name__}: {exc!r}",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
