"""Atomic HDF5 writing and lightweight validation for student demonstrations."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np

from robots.mathscavator9000.constants import ACTION_SCHEMA_VERSION, OBS_SCHEMA_VERSION

from .contracts import (
    ACTION_DIM,
    STUDENT_DATASET_SCHEMA_VERSION,
    STUDENT_OBS_SCHEMA_VERSION,
    STUDENT_PROPRIO_DIM,
    STUDENT_PROPRIO_NAMES,
    TEACHER_OBS_DIM,
)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot JSON encode {type(value).__name__}")


def _string_array(values: list[str]) -> np.ndarray:
    return np.asarray(values, dtype=h5py.string_dtype(encoding="utf-8"))


@dataclass
class EpisodeBuffer:
    """In-memory buffer for one accepted rollout."""

    proprio: list[np.ndarray] = field(default_factory=list)
    rgb: list[np.ndarray] = field(default_factory=list)
    rgb_left: list[np.ndarray] = field(default_factory=list)
    rgb_right: list[np.ndarray] = field(default_factory=list)
    depth: list[np.ndarray] = field(default_factory=list)
    scan: list[np.ndarray] = field(default_factory=list)
    teacher_obs: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    actions_executed: list[np.ndarray] = field(default_factory=list)
    delivered_mass_kg: list[float] = field(default_factory=list)
    bucket_mass_kg: list[float] = field(default_factory=list)
    collision_steps: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.actions)

    def append(
        self,
        *,
        proprio: np.ndarray,
        rgb: np.ndarray,
        rgb_left: np.ndarray,
        rgb_right: np.ndarray,
        depth: np.ndarray,
        scan: np.ndarray,
        teacher_obs: np.ndarray,
        action: np.ndarray,
        action_executed: np.ndarray,
        delivered_mass_kg: float,
        bucket_mass_kg: float,
        collision_steps: int,
    ) -> None:
        self.proprio.append(np.asarray(proprio, dtype=np.float32))
        self.rgb.append(np.asarray(rgb, dtype=np.uint8))
        self.rgb_left.append(np.asarray(rgb_left, dtype=np.uint8))
        self.rgb_right.append(np.asarray(rgb_right, dtype=np.uint8))
        self.depth.append(np.asarray(depth, dtype=np.float16))
        self.scan.append(np.asarray(scan, dtype=np.float16))
        self.teacher_obs.append(np.asarray(teacher_obs, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.actions_executed.append(np.asarray(action_executed, dtype=np.float32))
        self.delivered_mass_kg.append(float(delivered_mass_kg))
        self.bucket_mass_kg.append(float(bucket_mass_kg))
        self.collision_steps.append(int(collision_steps))


def validate_episode_buffer(buffer: EpisodeBuffer) -> dict[str, tuple[int, ...]]:
    """Validate alignment and return the per-step shapes."""

    if len(buffer) == 0:
        raise ValueError("cannot write an empty episode")
    lengths = {
        name: len(getattr(buffer, name))
        for name in (
            "proprio",
            "rgb",
            "rgb_left",
            "rgb_right",
            "depth",
            "scan",
            "teacher_obs",
            "actions",
            "actions_executed",
            "delivered_mass_kg",
            "bucket_mass_kg",
            "collision_steps",
        )
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(f"episode arrays are not aligned: {lengths}")
    shapes = {
        "proprio": tuple(buffer.proprio[0].shape),
        "rgb": tuple(buffer.rgb[0].shape),
        "rgb_left": tuple(buffer.rgb_left[0].shape),
        "rgb_right": tuple(buffer.rgb_right[0].shape),
        "depth": tuple(buffer.depth[0].shape),
        "scan": tuple(buffer.scan[0].shape),
        "teacher_obs": tuple(buffer.teacher_obs[0].shape),
        "actions": tuple(buffer.actions[0].shape),
        "actions_executed": tuple(buffer.actions_executed[0].shape),
    }
    expected = {
        "proprio": (STUDENT_PROPRIO_DIM,),
        "teacher_obs": (TEACHER_OBS_DIM,),
        "actions": (ACTION_DIM,),
        "actions_executed": (ACTION_DIM,),
    }
    for key, shape in expected.items():
        if shapes[key] != shape:
            raise ValueError(f"{key} shape must be {shape}; got {shapes[key]}")
    for key in ("rgb", "rgb_left", "rgb_right"):
        if len(shapes[key]) != 3 or shapes[key][-1] != 3:
            raise ValueError(f"{key} must be HWC with three channels; got {shapes[key]}")
        if shapes[key] != shapes["rgb"]:
            raise ValueError(
                f"all RGB streams must have the same shape; rgb={shapes['rgb']}, "
                f"{key}={shapes[key]}"
            )
    if len(shapes["depth"]) != 3 or shapes["depth"][0] != 2:
        raise ValueError(f"depth must be [range, validity] CHW; got {shapes['depth']}")
    if len(shapes["scan"]) != 3 or shapes["scan"][0] != 2:
        raise ValueError(f"scan must be [range, validity] CHW; got {shapes['scan']}")
    return shapes


class StudentDatasetWriter:
    """Write a robomimic-compatible dataset and atomically publish on close."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        root_metadata: Mapping[str, Any],
        valid_fraction: float = 0.1,
    ) -> None:
        self.output_path = Path(output_path).resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.output_path.exists():
            raise FileExistsError(
                f"output dataset already exists: {self.output_path}; choose a new --output"
            )
        self.temp_path = self.output_path.with_name(self.output_path.name + ".partial")
        if self.temp_path.exists():
            raise FileExistsError(
                f"incomplete dataset already exists: {self.temp_path}; inspect or remove it explicitly"
            )
        self.valid_fraction = float(valid_fraction)
        if not 0.0 <= self.valid_fraction < 1.0:
            raise ValueError("valid_fraction must be in [0, 1)")
        self.file = h5py.File(self.temp_path, "w")
        self.data = self.file.create_group("data")
        self.mask = self.file.create_group("mask")
        self.demo_names: list[str] = []
        self.demo_sides: list[str] = []
        self.total_steps = 0
        self._closed = False

        metadata = {
            "student_dataset_schema_version": STUDENT_DATASET_SCHEMA_VERSION,
            "student_observation_schema_version": STUDENT_OBS_SCHEMA_VERSION,
            "observation_schema_version": OBS_SCHEMA_VERSION,
            "action_schema_version": ACTION_SCHEMA_VERSION,
            "student_proprio_names": list(STUDENT_PROPRIO_NAMES),
            "student_proprio_dim": STUDENT_PROPRIO_DIM,
            "teacher_observation_dim": TEACHER_OBS_DIM,
            "action_dim": ACTION_DIM,
            **dict(root_metadata),
        }
        for key, value in metadata.items():
            if isinstance(value, (dict, list, tuple)):
                self.data.attrs[key] = json.dumps(value, default=_json_default, sort_keys=True)
            else:
                self.data.attrs[key] = value

    def add_episode(
        self,
        buffer: EpisodeBuffer,
        *,
        episode_metadata: Mapping[str, Any],
    ) -> str:
        validate_episode_buffer(buffer)
        name = f"demo_{len(self.demo_names)}"
        demo = self.data.create_group(name)
        obs = demo.create_group("obs")
        proprio = np.stack(buffer.proprio)
        rgb = np.stack(buffer.rgb)
        rgb_left = np.stack(buffer.rgb_left)
        rgb_right = np.stack(buffer.rgb_right)
        depth = np.stack(buffer.depth)
        scan = np.stack(buffer.scan)
        teacher_obs = np.stack(buffer.teacher_obs)
        actions = np.stack(buffer.actions)
        actions_executed = np.stack(buffer.actions_executed)

        obs.create_dataset("proprio", data=proprio, compression="gzip", shuffle=True)
        obs.create_dataset(
            "rgb",
            data=rgb,
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            chunks=(1, *rgb.shape[1:]),
        )
        obs.create_dataset(
            "rgb_left",
            data=rgb_left,
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            chunks=(1, *rgb_left.shape[1:]),
        )
        obs.create_dataset(
            "rgb_right",
            data=rgb_right,
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            chunks=(1, *rgb_right.shape[1:]),
        )
        obs.create_dataset(
            "depth",
            data=depth,
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            chunks=(1, *depth.shape[1:]),
        )
        obs.create_dataset(
            "scan",
            data=scan,
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            chunks=(1, *scan.shape[1:]),
        )
        # Privileged values stay outside obs, so the student cannot consume
        # them accidentally through an observation-key wildcard.
        demo.create_dataset("teacher_obs", data=teacher_obs, compression="gzip", shuffle=True)
        demo.create_dataset("actions", data=actions)
        demo.create_dataset("actions_executed", data=actions_executed)
        demo.create_dataset("delivered_mass_kg", data=np.asarray(buffer.delivered_mass_kg, np.float32))
        demo.create_dataset("bucket_mass_kg", data=np.asarray(buffer.bucket_mass_kg, np.float32))
        demo.create_dataset("collision_steps", data=np.asarray(buffer.collision_steps, np.int32))
        demo.attrs["num_samples"] = int(len(buffer))
        for key, value in episode_metadata.items():
            if isinstance(value, (dict, list, tuple)):
                demo.attrs[key] = json.dumps(value, default=_json_default, sort_keys=True)
            elif value is None:
                demo.attrs[key] = "null"
            else:
                demo.attrs[key] = value
        self.demo_names.append(name)
        self.demo_sides.append(str(episode_metadata.get("truck_side", "")))
        self.total_steps += len(buffer)
        self.file.flush()
        return name

    def _select_holdout(self, valid_count: int) -> list[str]:
        """Spread the holdout across the run and across both physical sides.

        Collection alternates truck sides, so a single periodic stride selects
        one parity and therefore one side.  Sampling within each side instead
        keeps the validation split representative of the collected balance.
        """

        if valid_count <= 0:
            return []
        by_side: dict[str, list[str]] = {}
        for name, side in zip(self.demo_names, self.demo_sides):
            by_side.setdefault(side, []).append(name)
        sides = sorted(by_side)
        quotas = {side: valid_count // len(sides) for side in sides}
        for index in range(valid_count - sum(quotas.values())):
            quotas[sides[index % len(sides)]] += 1
        selected: set[str] = set()
        for side in sides:
            names = by_side[side]
            quota = min(quotas[side], len(names))
            if quota <= 0:
                continue
            step = len(names) / quota
            selected.update(
                names[min(len(names) - 1, int((offset + 0.5) * step))]
                for offset in range(quota)
            )
        # Top up when a rounding collision or an exhausted side left it short.
        for name in reversed(self.demo_names):
            if len(selected) >= valid_count:
                break
            selected.add(name)
        return [name for name in self.demo_names if name in selected]

    def _write_masks(self) -> None:
        valid_count = (
            max(1, int(round(len(self.demo_names) * self.valid_fraction)))
            if self.valid_fraction > 0.0 and len(self.demo_names) > 1
            else 0
        )
        valid_count = min(valid_count, len(self.demo_names) - 1) if valid_count else 0
        valid = self._select_holdout(valid_count)
        train = [name for name in self.demo_names if name not in set(valid)]
        if not train:
            raise ValueError("dataset split left no training demonstrations")
        self.mask.create_dataset("train", data=_string_array(train))
        self.mask.create_dataset("valid", data=_string_array(valid))

    def close(self, *, publish: bool = True) -> None:
        if self._closed:
            return
        try:
            if publish:
                if not self.demo_names:
                    raise ValueError("cannot publish a dataset with no demonstrations")
                self._write_masks()
                self.data.attrs["total"] = int(self.total_steps)
                self.data.attrs["num_demos"] = int(len(self.demo_names))
            self.file.flush()
            self.file.close()
            if publish:
                os.replace(self.temp_path, self.output_path)
        finally:
            self._closed = True

    def __enter__(self) -> "StudentDatasetWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close(publish=exc_type is None)


def inspect_dataset(path: str | Path) -> dict[str, Any]:
    """Return a dependency-light summary used by QA and tests."""

    source = Path(path)
    with h5py.File(source, "r") as hdf5_file:
        data = hdf5_file["data"]
        demos = sorted(name for name in data if name.startswith("demo_"))
        if not demos:
            raise ValueError(f"no demonstrations in {source}")
        first = data[demos[0]]
        train = list(hdf5_file["mask/train"].asstr()[()])
        valid = list(hdf5_file["mask/valid"].asstr()[()])
        return {
            "path": str(source.resolve()),
            "num_demos": len(demos),
            "total_steps": int(sum(int(data[name].attrs["num_samples"]) for name in demos)),
            "train_demos": len(train),
            "valid_demos": len(valid),
            "shapes": {
                "proprio": list(first["obs/proprio"].shape[1:]),
                "rgb": list(first["obs/rgb"].shape[1:]),
                "rgb_left": list(first["obs/rgb_left"].shape[1:]),
                "rgb_right": list(first["obs/rgb_right"].shape[1:]),
                "depth": list(first["obs/depth"].shape[1:]),
                "scan": list(first["obs/scan"].shape[1:]),
                "actions": list(first["actions"].shape[1:]),
            },
        }
