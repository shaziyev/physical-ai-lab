"""Read-only dataset contract detection for perception-student training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

from .contracts import (
    ACTION_DIM,
    STUDENT_DATASET_SCHEMA_VERSION,
    STUDENT_OBS_SCHEMA_VERSION,
    STUDENT_PROPRIO_DIM,
    TEACHER_OBS_DIM,
)

STUDENT_V2_CONTRACT = "student_v2"
PHASE3_VLA_HDF5_CONTRACT = "phase3_vla_hdf5"
PHASE3_VLA_STATE_DIM = 21
SUPPORTED_TRAINING_MODALITIES = ("proprio", "rgb", "depth", "scan")


@dataclass(frozen=True)
class TrainingDatasetInfo:
    """Validated dataset information needed by the Robomimic entry point."""

    contract: str
    env_metadata: dict[str, Any]
    synthetic_env_metadata: bool
    num_demos: int
    total_steps: int
    train_demos: int
    valid_demos: int
    checkpoint_metadata: dict[str, Any]


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json_mapping(value: Any, *, label: str) -> dict[str, Any]:
    value = _decode(value)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return dict(value)


def _demo_names(data: h5py.Group) -> list[str]:
    return sorted(
        (str(name) for name in data if str(name).startswith("demo_")),
        key=lambda value: int(value.split("_")[1]),
    )


def _mask_names(hdf5_file: h5py.File, key: str, *, option: str) -> list[str]:
    masks = hdf5_file.get("mask")
    if masks is None or key not in masks or len(masks[key]) == 0:
        raise ValueError(f"{option}={key!r} is missing or empty")
    return [str(value) for value in masks[key].asstr()[()]]


def detect_dataset_contract(hdf5_file: h5py.File) -> tuple[str, dict[str, Any]]:
    """Identify Student-v2 or the frozen Phase-3 VLA-source HDF5."""

    data = hdf5_file.get("data")
    if data is None:
        raise ValueError("dataset has no data group")

    if "student_observation_schema_version" in data.attrs:
        observation_version = int(data.attrs["student_observation_schema_version"])
        dataset_version = int(data.attrs.get("student_dataset_schema_version", -1))
        if observation_version != STUDENT_OBS_SCHEMA_VERSION:
            raise ValueError(
                f"student observation schema is v{observation_version}, "
                f"expected v{STUDENT_OBS_SCHEMA_VERSION}"
            )
        if dataset_version != STUDENT_DATASET_SCHEMA_VERSION:
            raise ValueError(
                f"student dataset schema is v{dataset_version}, "
                f"expected v{STUDENT_DATASET_SCHEMA_VERSION}"
            )
        return STUDENT_V2_CONTRACT, {
            "student_dataset_schema_version": dataset_version,
            "student_observation_schema_version": observation_version,
        }

    if "phase3_contract" in data.attrs:
        contract = _json_mapping(data.attrs["phase3_contract"], label="phase3_contract")
        state_dim = int(contract.get("state_dim", -1))
        if state_dim != PHASE3_VLA_STATE_DIM:
            raise ValueError(
                f"phase3_contract state_dim is {state_dim}, expected {PHASE3_VLA_STATE_DIM}"
            )
        if not str(contract.get("selection", "")).strip():
            raise ValueError("phase3_contract has no episode-selection description")
        if not isinstance(contract.get("blocks"), dict):
            raise ValueError("phase3_contract has no block composition")
        if not isinstance(contract.get("truck_sides"), dict):
            raise ValueError("phase3_contract has no truck-side composition")
        split = _json_mapping(data.attrs.get("phase3_split", "{}"), label="phase3_split")
        if not {"train", "valid"}.issubset(split):
            raise ValueError("phase3_split must declare train and valid counts")
        return PHASE3_VLA_HDF5_CONTRACT, {
            "phase3_contract": contract,
            "phase3_split": split,
        }

    raise ValueError(
        "unsupported student dataset: expected Student-v2 metadata or phase3_contract"
    )


def _environment_metadata(
    data: h5py.Group,
    *,
    contract: str,
    contract_metadata: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    if "env_args" in data.attrs:
        return _json_mapping(data.attrs["env_args"], label="env_args"), False
    if contract != PHASE3_VLA_HDF5_CONTRACT:
        raise ValueError("Student-v2 dataset has no Robomimic env_args metadata")

    phase3 = contract_metadata["phase3_contract"]
    return (
        {
            "env_name": "Isaac-Excavator-BC-Transformer-v0",
            "type": 1,
            "env_kwargs": {
                "dataset_contract": PHASE3_VLA_HDF5_CONTRACT,
                "student_observation_coordinate_frame": "physical_machine",
                "student_action_coordinate_frame": "physical_machine",
                "phase3_vla_state_dim": int(phase3["state_dim"]),
                "student_bc_proprio_dim": STUDENT_PROPRIO_DIM,
            },
        },
        True,
    )


def _validate_observation_shape(key: str, shape: tuple[int, ...]) -> None:
    if key == "proprio" and shape != (STUDENT_PROPRIO_DIM,):
        raise ValueError(f"proprio shape must be ({STUDENT_PROPRIO_DIM},), got {shape}")
    if key == "rgb" and (len(shape) != 3 or shape[-1] != 3):
        raise ValueError(f"rgb must be HWC with three channels, got {shape}")
    if key in {"depth", "scan"} and (len(shape) != 3 or shape[0] != 2):
        raise ValueError(f"{key} must be [range, validity] CHW, got {shape}")


def validate_training_dataset(
    path: str | Path,
    *,
    modalities: Iterable[str],
    train_key: str,
    valid_key: str,
) -> TrainingDatasetInfo:
    """Validate a dataset without loading its image tensors into memory."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"student dataset not found: {source}")
    requested = tuple(dict.fromkeys(str(value) for value in modalities))
    unknown = sorted(set(requested) - set(SUPPORTED_TRAINING_MODALITIES))
    if not requested or unknown:
        raise ValueError(
            f"modalities must be a non-empty subset of {SUPPORTED_TRAINING_MODALITIES}; "
            f"got {requested}, unknown={unknown}"
        )

    with h5py.File(source, "r") as hdf5_file:
        data = hdf5_file.get("data")
        if data is None:
            raise ValueError(f"dataset has no data group: {source}")
        contract, contract_metadata = detect_dataset_contract(hdf5_file)
        env_metadata, synthetic_env_metadata = _environment_metadata(
            data,
            contract=contract,
            contract_metadata=contract_metadata,
        )
        if not {"env_name", "type", "env_kwargs"}.issubset(env_metadata):
            raise ValueError("env_args must contain env_name, type, and env_kwargs")

        demos = _demo_names(data)
        if not demos:
            raise ValueError(f"dataset has no demonstrations: {source}")
        train = _mask_names(hdf5_file, train_key, option="--filter_key") if train_key else []
        valid = _mask_names(hdf5_file, valid_key, option="--valid_key") if valid_key else []
        all_demo_names = set(demos)
        for key, names in ((train_key, train), (valid_key, valid)):
            unknown_names = sorted(set(names) - all_demo_names)
            if unknown_names:
                raise ValueError(f"mask {key!r} references unknown demonstrations: {unknown_names[:3]}")
            if len(names) != len(set(names)):
                raise ValueError(f"mask {key!r} contains duplicate demonstrations")
        if train_key and valid_key:
            overlap = sorted(set(train) & set(valid))
            if overlap:
                raise ValueError(f"training and validation masks overlap: {overlap[:3]}")
            if set(train) | set(valid) != all_demo_names:
                raise ValueError("training and validation masks do not cover every demonstration")

        expected_shapes: dict[str, tuple[int, ...]] = {}
        total_steps = 0
        side_counts = {"left": 0, "right": 0}
        phase3_required = (
            "teacher_obs",
            "actions_executed",
            "estimated_clearance_m",
            "estimated_bed_error_xy_m",
        )
        shared_signals = ("delivered_mass_kg", "bucket_mass_kg", "collision_steps")
        for name in demos:
            demo = data[name]
            steps = int(demo.attrs.get("num_samples", -1))
            if steps <= 0:
                raise ValueError(f"{name} has invalid num_samples={steps}")
            total_steps += steps
            if "obs" not in demo or "actions" not in demo:
                raise ValueError(f"{name} is missing obs or actions")
            for key in requested:
                if key not in demo["obs"]:
                    raise ValueError(f"{name} is missing obs/{key}")
                dataset = demo[f"obs/{key}"]
                if int(dataset.shape[0]) != steps:
                    raise ValueError(f"{name}/obs/{key} length does not match num_samples")
                trailing = tuple(int(value) for value in dataset.shape[1:])
                _validate_observation_shape(key, trailing)
                previous = expected_shapes.setdefault(f"obs/{key}", trailing)
                if trailing != previous:
                    raise ValueError(f"{name}/obs/{key} shape {trailing} differs from {previous}")
            actions = demo["actions"]
            if tuple(actions.shape) != (steps, ACTION_DIM):
                raise ValueError(f"{name}/actions must be [{steps},{ACTION_DIM}], got {actions.shape}")
            for key in shared_signals:
                if key not in demo or int(demo[key].shape[0]) != steps:
                    raise ValueError(f"{name}/{key} is missing or unaligned")
            if contract == PHASE3_VLA_HDF5_CONTRACT:
                for key in phase3_required:
                    if key not in demo or int(demo[key].shape[0]) != steps:
                        raise ValueError(f"{name}/{key} is missing or unaligned for Phase-3")
                if tuple(demo["teacher_obs"].shape[1:]) != (TEACHER_OBS_DIM,):
                    raise ValueError(f"{name}/teacher_obs must be {TEACHER_OBS_DIM}-D")
                if tuple(demo["actions_executed"].shape[1:]) != (ACTION_DIM,):
                    raise ValueError(f"{name}/actions_executed must be {ACTION_DIM}-D")
                if tuple(demo["estimated_clearance_m"].shape[1:]) != ():
                    raise ValueError(f"{name}/estimated_clearance_m must be scalar per frame")
                if tuple(demo["estimated_bed_error_xy_m"].shape[1:]) != (2,):
                    raise ValueError(f"{name}/estimated_bed_error_xy_m must be 2-D per frame")
            side = str(_decode(demo.attrs.get("truck_side", "")))
            if side in side_counts:
                side_counts[side] += 1

        if int(data.attrs.get("num_demos", len(demos))) != len(demos):
            raise ValueError("data/num_demos does not match the demonstration groups")
        if int(data.attrs.get("total", total_steps)) != total_steps:
            raise ValueError("data/total does not match summed demonstration lengths")

        if contract == PHASE3_VLA_HDF5_CONTRACT and not bool(hdf5_file.attrs.get("inspection_sample", False)):
            phase3 = contract_metadata["phase3_contract"]
            phase3_split = contract_metadata["phase3_split"]
            declared_sides = {key: int(value) for key, value in phase3["truck_sides"].items()}
            if declared_sides != side_counts:
                raise ValueError(
                    f"phase3_contract truck-side counts {declared_sides} do not match {side_counts}"
                )
            if sum(int(value) for value in phase3["blocks"].values()) != len(demos):
                raise ValueError("phase3_contract block counts do not match num_demos")
            if int(phase3_split["train"]) != len(train) or int(phase3_split["valid"]) != len(valid):
                raise ValueError("phase3_split counts do not match the HDF5 masks")

        checkpoint_metadata: dict[str, Any] = {
            "name": contract,
            "student_bc_proprio_dim": STUDENT_PROPRIO_DIM,
            "modalities": list(requested),
        }
        if contract == PHASE3_VLA_HDF5_CONTRACT:
            phase3 = contract_metadata["phase3_contract"]
            checkpoint_metadata.update(
                {
                    "phase3_vla_state_dim": int(phase3["state_dim"]),
                    "phase3_selection": str(phase3["selection"]),
                    "phase3_derived_state_used_by_bc": False,
                }
            )

        return TrainingDatasetInfo(
            contract=contract,
            env_metadata=env_metadata,
            synthetic_env_metadata=synthetic_env_metadata,
            num_demos=len(demos),
            total_steps=total_steps,
            train_demos=len(train),
            valid_demos=len(valid),
            checkpoint_metadata=checkpoint_metadata,
        )
