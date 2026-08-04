"""Robomimic-compatible HDF5 layout for excavator low-dimensional demos."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from robots.mathscavator9000.constants import (
    ACTION_SCHEMA_VERSION,
    OBS_DIM,
    OBS_NAMES,
    OBS_SCHEMA_VERSION,
    action_schema_version,
)

OBS_KEY = "flat"


@dataclass
class DemoRecord:
    obs: np.ndarray
    actions: np.ndarray
    joint_target: np.ndarray
    joint_pos: np.ndarray
    bucket_pos: np.ndarray
    load: np.ndarray
    in_bed: np.ndarray
    rewards: np.ndarray | None = None
    bucket_mass_kg: np.ndarray | None = None
    delivered_mass_kg: np.ndarray | None = None
    bucket_reaction_force_n: np.ndarray | None = None
    pressure_proxy_bar: np.ndarray | None = None
    imu_lin_acc_b: np.ndarray | None = None
    imu_ang_vel_b: np.ndarray | None = None
    joint_effort_nm: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def num_samples(self) -> int:
        return int(self.actions.shape[0])


class DemoWriter:
    """Atomically build a robomimic HDF5 dataset.

    The destination is replaced only after :meth:`close` completes. If an
    exception escapes a ``with DemoWriter(...)`` block, the temporary file is
    discarded and an existing destination is preserved.
    """

    def __init__(self, path: str | Path, env_name: str, env_kwargs: dict[str, Any] | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        os.close(handle)
        self._temp_path = Path(temp_name)
        self._f = h5py.File(str(self._temp_path), "w")
        self._data = self._f.create_group("data")
        self._data.attrs["observation_schema_version"] = int(OBS_SCHEMA_VERSION)
        self._data.attrs["observation_dim"] = int(OBS_DIM)
        self._data.attrs["observation_names"] = json.dumps(list(OBS_NAMES))
        action_mode = (env_kwargs or {}).get("action_mode")
        dataset_action_schema = (
            ACTION_SCHEMA_VERSION if action_mode is None else action_schema_version(str(action_mode))
        )
        self._data.attrs["action_schema_version"] = int(dataset_action_schema)
        self._data.attrs["env_args"] = json.dumps(
            {"env_name": str(env_name), "type": 1, "env_kwargs": dict(env_kwargs or {})}
        )
        self._masks: dict[str, list[str]] = {}
        self._count = 0
        self._total = 0
        self._closed = False

    def __enter__(self) -> DemoWriter:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False

    @staticmethod
    def _validate_record(name: str, rec: DemoRecord) -> None:
        k = rec.num_samples
        if k <= 0:
            raise ValueError(f"{name}: demo must contain at least one action")

        expected = {
            "obs": ((k + 1, OBS_DIM), rec.obs.shape[0], rec.obs.shape[1:] == (OBS_DIM,)),
            "actions": ((k, 4), rec.actions.shape[0], rec.actions.shape[1:] == (4,)),
            "joint_target": ((k, 4), rec.joint_target.shape[0], rec.joint_target.shape[1:] == (4,)),
            "joint_pos": ((k, 4), rec.joint_pos.shape[0], rec.joint_pos.shape[1:] == (4,)),
            "bucket_pos": ((k, 3), rec.bucket_pos.shape[0], rec.bucket_pos.shape[1:] == (3,)),
            "load": ((k,), rec.load.shape[0], rec.load.ndim == 1),
            "in_bed": ((k,), rec.in_bed.shape[0], rec.in_bed.ndim == 1),
        }
        for field_name, (wanted, rows, trailing_ok) in expected.items():
            expected_rows = k + 1 if field_name == "obs" else k
            if rows != expected_rows or not trailing_ok:
                value = getattr(rec, field_name)
                raise ValueError(f"{name}: {field_name} must have shape {wanted}; got {value.shape}")
        if rec.rewards is not None and rec.rewards.shape != (k,):
            raise ValueError(f"{name}: rewards must have shape ({k},); got {rec.rewards.shape}")
        optional_shapes = {
            "bucket_mass_kg": (k,),
            "delivered_mass_kg": (k,),
            "bucket_reaction_force_n": (k,),
            "pressure_proxy_bar": (k, 3),
            "imu_lin_acc_b": (k, 3),
            "imu_ang_vel_b": (k, 3),
            "joint_effort_nm": (k, 4),
        }
        for field_name, wanted in optional_shapes.items():
            value = getattr(rec, field_name)
            if value is not None and value.shape != wanted:
                raise ValueError(f"{name}: {field_name} must have shape {wanted}; got {value.shape}")
        finite_fields = ("obs", "actions", "joint_target", "joint_pos", "bucket_pos")
        for field_name in (*finite_fields, *optional_shapes):
            value = getattr(rec, field_name)
            if value is not None and not np.all(np.isfinite(value)):
                raise ValueError(f"{name}: {field_name} contains NaN or infinite values")

    def add_demo(self, rec: DemoRecord, filters: list[str] | None = None) -> str:
        if self._closed:
            raise RuntimeError("Cannot add a demo after the writer is closed")
        name = f"demo_{self._count}"
        k = rec.num_samples
        self._validate_record(name, rec)
        g = self._data.create_group(name)
        g.attrs["num_samples"] = k
        for key, value in rec.meta.items():
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, (dict, list, tuple)):
                value = json.dumps(value)
            g.attrs[key] = value
        g.create_dataset(f"obs/{OBS_KEY}", data=rec.obs[:k].astype(np.float32))
        g.create_dataset(f"next_obs/{OBS_KEY}", data=rec.obs[1 : k + 1].astype(np.float32))
        g.create_dataset("actions", data=rec.actions.astype(np.float32))
        rewards = rec.rewards if rec.rewards is not None else np.zeros(k, dtype=np.float32)
        g.create_dataset("rewards", data=rewards.astype(np.float32))
        dones = np.zeros(k, dtype=np.int64)
        dones[-1] = 1
        g.create_dataset("dones", data=dones)
        g.create_dataset("joint_target", data=rec.joint_target.astype(np.float32))
        g.create_dataset("joint_pos", data=rec.joint_pos.astype(np.float32))
        g.create_dataset("bucket_pos", data=rec.bucket_pos.astype(np.float32))
        g.create_dataset("load", data=rec.load.astype(np.int64))
        g.create_dataset("in_bed", data=rec.in_bed.astype(np.int64))
        for field_name in (
            "bucket_mass_kg",
            "delivered_mass_kg",
            "bucket_reaction_force_n",
            "pressure_proxy_bar",
            "imu_lin_acc_b",
            "imu_ang_vel_b",
            "joint_effort_nm",
        ):
            value = getattr(rec, field_name)
            if value is not None:
                g.create_dataset(field_name, data=value.astype(np.float32))
        for filt in filters or []:
            self._masks.setdefault(str(filt), []).append(name)
        self._count += 1
        self._total += k
        return name

    def close(self) -> None:
        if self._closed:
            return
        self._data.attrs["total"] = self._total
        if self._masks:
            mask = self._f.create_group("mask")
            for key, names in self._masks.items():
                mask.create_dataset(key, data=np.asarray(names, dtype="S"))
        self._f.flush()
        self._f.close()
        os.replace(self._temp_path, self.path)
        self._closed = True
        print(f"[dataset_io] wrote {self._count} demos / {self._total} samples -> {self.path}", flush=True)

    def abort(self) -> None:
        """Discard a partial temporary dataset without touching the destination."""
        if self._closed:
            return
        try:
            self._f.close()
        finally:
            self._temp_path.unlink(missing_ok=True)
            self._closed = True


def read_filter_names(path: str | Path, filter_key: str) -> set[str]:
    """Return demo names belonging to one robomimic mask."""
    with h5py.File(str(path), "r") as f:
        if "mask" not in f or filter_key not in f["mask"]:
            return set()
        return {
            item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in np.asarray(f["mask"][filter_key])
        }


def read_demo_arrays(
    path: str | Path,
    keys: list[str],
    filter_key: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with h5py.File(str(path), "r") as f:
        if filter_key is None:
            names = list(f["data"].keys())
        else:
            if "mask" not in f or filter_key not in f["mask"]:
                raise KeyError(f"Dataset has no mask named {filter_key!r}: {path}")
            names = [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in f["mask"][filter_key]]
        names = sorted(names, key=lambda n: int(n.split("_")[1]))
        for name in names:
            g = f["data"][name]
            item: dict[str, Any] = {"name": name}
            item.update({k: g.attrs[k] for k in g.attrs})
            for key in keys:
                item[key] = np.asarray(g[key])
            out.append(item)
    return out
