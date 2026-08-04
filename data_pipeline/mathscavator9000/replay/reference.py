"""Load 60 Hz teleop reference CSV files."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data_pipeline.mathscavator9000.dataset_paths import CANONICAL_LOADING_REFERENCE
from robots.mathscavator9000.constants import JOINT_LOWER, JOINT_NAMES, JOINT_UPPER

DEFAULT_REFERENCE_CSV = CANONICAL_LOADING_REFERENCE
_SHORT = {
    "base_chassis_joint": "swing",
    "chassis_boom_joint": "boom",
    "boom_stick_joint": "stick",
    "stick_bucket_joint": "bucket",
}


@dataclass
class ReferenceTrajectory:
    targets: np.ndarray
    dt: float
    source: str

    @property
    def num_frames(self) -> int:
        return int(self.targets.shape[0])

    @property
    def duration_s(self) -> float:
        return max(self.num_frames - 1, 0) * float(self.dt)


def load_reference(path: str | Path = DEFAULT_REFERENCE_CSV, clamp: bool = True) -> ReferenceTrajectory:
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"reference CSV not found: {csv_path}")
    meta_path = csv_path.with_name("metadata.json")
    meta: dict = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        names = meta.get("joint_names")
        if names is not None and list(names) != list(JOINT_NAMES):
            raise ValueError(f"{csv_path}: joint_names {names} != expected {JOINT_NAMES}")

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty reference CSV: {csv_path}")

    required = {f"target_{_SHORT[name]}" for name in JOINT_NAMES}
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise ValueError(f"{csv_path}: missing required columns: {', '.join(missing)}")

    def col(kind: str, joint_name: str) -> np.ndarray:
        key = f"{kind}_{_SHORT[joint_name]}"
        return np.asarray([float(r[key]) for r in rows], dtype=np.float32)

    targets = np.stack([col("target", n) for n in JOINT_NAMES], axis=1)
    if not np.all(np.isfinite(targets)):
        raise ValueError(f"{csv_path}: joint targets contain NaN or infinite values")

    dt = float(meta.get("dt", 1.0 / 60.0))
    if "time_s" in rows[0] and len(rows) > 1:
        timestamps = np.asarray([float(row["time_s"]) for row in rows], dtype=np.float64)
        differences = np.diff(timestamps)
        if not np.all(np.isfinite(timestamps)) or np.any(differences <= 0.0):
            raise ValueError(f"{csv_path}: time_s must be finite and strictly increasing")
        dt = float(np.median(differences))
        tolerance = max(1.0e-4, 0.10 * dt)
        if np.max(np.abs(differences - dt)) > tolerance:
            raise ValueError(
                f"{csv_path}: non-uniform timestamps indicate a paused or concatenated recording; "
                f"median dt={dt:.6g}, largest deviation={np.max(np.abs(differences - dt)):.6g}"
            )
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"{csv_path}: invalid sample interval dt={dt}")
    if clamp:
        targets = np.clip(targets, JOINT_LOWER, JOINT_UPPER).astype(np.float32)
    return ReferenceTrajectory(targets=targets, dt=dt, source=str(csv_path))
