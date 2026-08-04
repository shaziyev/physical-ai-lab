"""Build Isaac Lab Mimic source episodes from accepted teleop captures.

The official Mimic generator works with end-effector trajectories and
object-relative subtask annotations.  For the excavator, the bucket-link
origin is the end effector controlled by swing/boom/stick, while bucket curl
is treated as the gripper channel.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from robots.mathscavator9000.constants import JOINT_LOWER, JOINT_UPPER, PIT_CENTER

EEF_NAME = "bucket"
MIMIC_ENV_NAME = "Isaac-Excavator-Mimic-Bridge-v0"
PHASE_ORDER = {"dig": 0, "carry": 1, "dump": 2, "return": 3}
JOINT_SHORT_NAMES = ("swing", "boom", "stick", "bucket")


@dataclass(frozen=True)
class MimicSourceEpisode:
    """One source episode in the tensor layout consumed by Isaac Lab Mimic."""

    source: Path
    actions: np.ndarray
    eef_pose: np.ndarray
    target_eef_pose: np.ndarray
    pile_pose: np.ndarray
    truck_pose: np.ndarray
    dig_done: np.ndarray
    dump_done: np.ndarray

    @property
    def num_samples(self) -> int:
        return int(self.actions.shape[0])


def accepted_reference_paths(root: str | Path) -> list[Path]:
    """Return only captures that passed the teleop collection quality gate."""

    paths: list[Path] = []
    for report_path in Path(root).glob("teleop_*/**/quality_report.json"):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if bool(report.get("capture_ready_for_replay", False)):
            reference_path = report_path.with_name("reference.csv")
            if reference_path.is_file():
                paths.append(reference_path)
    return sorted(paths)


def _pose_matrices(positions: np.ndarray, yaw_rad: float = 0.0) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.float32)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3); got {positions.shape}")
    result = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], positions.shape[0], axis=0)
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    result[:, 0, 0] = c
    result[:, 0, 1] = -s
    result[:, 1, 0] = s
    result[:, 1, 1] = c
    result[:, :3, 3] = positions
    return result


def _phase_runs(phases: list[str]) -> list[str]:
    runs: list[str] = []
    for phase in phases:
        if not runs or runs[-1] != phase:
            runs.append(phase)
    return runs


def _reconstruct_actions(
    targets: np.ndarray,
    frame_indices: np.ndarray,
    *,
    action_filter_alpha: float,
    effective_action_scale: float,
) -> np.ndarray:
    """Invert the excavator target integrator at the 10 Hz policy rate."""

    alpha = float(action_filter_alpha)
    scale = float(effective_action_scale)
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f"action_filter_alpha must be in [0, 1); got {alpha}")
    if scale <= 0.0:
        raise ValueError(f"effective_action_scale must be positive; got {scale}")

    cmd_target = targets[0].astype(np.float64).copy()
    filtered_action = np.zeros(4, dtype=np.float64)
    actions: list[np.ndarray] = []
    for frame in frame_indices:
        desired = targets[int(frame)].astype(np.float64)
        filtered_needed = (desired - cmd_target) / scale
        raw = (filtered_needed - alpha * filtered_action) / max(1.0 - alpha, 1.0e-8)
        raw = np.clip(raw, -1.0, 1.0)
        filtered_action = alpha * filtered_action + (1.0 - alpha) * raw
        cmd_target = cmd_target + scale * filtered_action
        actions.append(raw.astype(np.float32))
    return np.stack(actions, axis=0)


def build_source_episode(
    reference_path: str | Path,
    *,
    decimation: int = 6,
    action_filter_alpha: float = 0.58,
    action_scale: float = 0.102,
) -> MimicSourceEpisode:
    """Convert one clean, phase-annotated 60 Hz reference to Mimic tensors."""

    reference_path = Path(reference_path)
    metadata_path = reference_path.with_name("metadata.json")
    if not metadata_path.is_file():
        raise ValueError(f"{reference_path}: metadata.json is required")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    with reference_path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < int(decimation) + 1:
        raise ValueError(f"{reference_path}: too few rows for decimation={decimation}")

    phases = [str(row.get("phase", "")).strip().lower() for row in rows]
    runs = _phase_runs(phases)
    expected_runs = ["dig", "carry", "dump", "return"]
    if runs != expected_runs:
        raise ValueError(
            f"{reference_path}: Mimic requires monotonic {expected_runs} annotations; got {runs}"
        )

    times = np.asarray([float(row["time_s"]) for row in rows], dtype=np.float64)
    differences = np.diff(times)
    if not np.all(np.isfinite(times)) or np.any(differences <= 0.0):
        raise ValueError(f"{reference_path}: timestamps must be finite and strictly increasing")
    dt = float(np.median(differences))
    if np.max(np.abs(differences - dt)) > max(1.0e-4, 0.10 * dt):
        raise ValueError(f"{reference_path}: timestamps are not uniform")

    targets = np.asarray(
        [[float(row[f"target_{name}"]) for name in JOINT_SHORT_NAMES] for row in rows],
        dtype=np.float32,
    )
    bucket_positions = np.asarray(
        [[float(row["bucket_x"]), float(row["bucket_y"]), float(row["bucket_z"])] for row in rows],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(targets)) or not np.all(np.isfinite(bucket_positions)):
        raise ValueError(f"{reference_path}: joint targets or bucket positions contain non-finite values")

    decimation = int(decimation)
    num_steps = int(np.ceil(len(rows) / decimation))
    target_frames = np.minimum((np.arange(num_steps) + 1) * decimation - 1, len(rows) - 1)
    current_frames = np.maximum(target_frames - decimation, 0)
    sampled_phases = [phases[int(frame)] for frame in target_frames]

    # Isaac Lab Mimic treats the gripper channel as an opaque per-waypoint
    # payload. The excavator bridge uses it for a normalized four-joint posture
    # reference plus the untransformed source bucket position. Mimic transforms
    # the Cartesian target relative to pile/truck; the bridge applies only that
    # displacement as a Jacobian correction to the expert posture. This keeps
    # bucket orientation faithful while retaining object-relative generation.
    del action_filter_alpha, action_scale
    posture = 2.0 * (targets[target_frames] - JOINT_LOWER[None, :]) / (
        JOINT_UPPER[None, :] - JOINT_LOWER[None, :]
    ) - 1.0
    phase_codes = np.asarray([PHASE_ORDER[phase] for phase in sampled_phases], dtype=np.float32)[:, None]
    actions = np.concatenate(
        [np.clip(posture, -1.0, 1.0), bucket_positions[target_frames], phase_codes],
        axis=1,
    ).astype(np.float32)
    eef_pose = _pose_matrices(bucket_positions[current_frames])
    target_eef_pose = _pose_matrices(bucket_positions[target_frames])

    scene = metadata.get("scene_randomization", {})
    dump_point = np.asarray(scene.get("dump_point_m", []), dtype=np.float32)
    if dump_point.shape != (3,) or not np.all(np.isfinite(dump_point)):
        raise ValueError(f"{reference_path}: metadata has no valid randomized dump_point_m")
    yaw_rad = float(np.deg2rad(float(scene.get("truck_yaw_deg", 0.0))))
    pile_positions = np.repeat(np.asarray(PIT_CENTER, dtype=np.float32)[None, :], num_steps, axis=0)
    truck_positions = np.repeat(dump_point[None, :], num_steps, axis=0)

    dig_done = np.asarray([PHASE_ORDER[phase] >= PHASE_ORDER["carry"] for phase in sampled_phases], dtype=np.bool_)
    dump_done = np.asarray(
        [PHASE_ORDER[phase] >= PHASE_ORDER["return"] for phase in sampled_phases],
        dtype=np.bool_,
    )
    for name, signal in (("dig_done", dig_done), ("dump_done", dump_done)):
        transitions = np.flatnonzero(np.diff(signal.astype(np.int8)) == 1)
        if transitions.size != 1:
            raise ValueError(f"{reference_path}: {name} must contain exactly one 0->1 transition")

    return MimicSourceEpisode(
        source=reference_path,
        actions=actions,
        eef_pose=eef_pose,
        target_eef_pose=target_eef_pose,
        pile_pose=_pose_matrices(pile_positions),
        truck_pose=_pose_matrices(truck_positions, yaw_rad=yaw_rad),
        dig_done=dig_done,
        dump_done=dump_done,
    )


def write_mimic_source_hdf5(
    output_path: str | Path,
    episodes: list[MimicSourceEpisode],
    *,
    env_name: str = MIMIC_ENV_NAME,
) -> Path:
    """Write official Isaac Lab episode groups with Mimic datagen annotations."""

    if not episodes:
        raise ValueError("at least one Mimic source episode is required")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as hdf5_file:
        hdf5_file.attrs["format_version"] = 1
        data = hdf5_file.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": str(env_name), "type": 2})
        data.attrs["total"] = int(sum(episode.num_samples for episode in episodes))
        for demo_id, episode in enumerate(episodes):
            demo = data.create_group(f"demo_{demo_id}")
            demo.attrs["num_samples"] = episode.num_samples
            demo.attrs["success"] = True
            demo.attrs["source"] = str(episode.source)
            demo.create_dataset("actions", data=episode.actions, compression="gzip", compression_opts=2)
            datagen = demo.create_group("obs").create_group("datagen_info")
            datagen.create_group("eef_pose").create_dataset(
                EEF_NAME, data=episode.eef_pose, compression="gzip", compression_opts=2
            )
            datagen.create_group("target_eef_pose").create_dataset(
                EEF_NAME, data=episode.target_eef_pose, compression="gzip", compression_opts=2
            )
            object_pose = datagen.create_group("object_pose")
            object_pose.create_dataset("pile", data=episode.pile_pose, compression="gzip", compression_opts=2)
            object_pose.create_dataset("truck", data=episode.truck_pose, compression="gzip", compression_opts=2)
            signals = datagen.create_group("subtask_term_signals")
            signals.create_dataset("dig_done", data=episode.dig_done)
            signals.create_dataset("dump_done", data=episode.dump_done)
    return output_path
