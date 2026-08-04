"""Atomically canonicalize a two-sided v4 excavator dataset to the left side."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_pipeline.mathscavator9000.dataset_paths import WORK_PRIVILEGED_STATE_ROOT
from robots.mathscavator9000.constants import ACTION_SCHEMA_VERSION, OBS_SCHEMA_VERSION
from robots.mathscavator9000.side_canonicalization import (
    CANONICAL_TRUCK_SIDE,
    canonicalization_metadata,
    canonicalize_actions,
    canonicalize_bucket_positions,
    canonicalize_imu_angular_velocity,
    canonicalize_imu_linear_acceleration,
    canonicalize_joint_effort,
    canonicalize_joint_values,
    canonicalize_observations,
    needs_reflection,
    validate_canonicalization_metadata,
    validate_truck_side,
)

DEFAULT_INPUT = WORK_PRIVILEGED_STATE_ROOT / "isaac_mimic_loading_cycles_500_v4.hdf5"
DEFAULT_OUTPUT = WORK_PRIVILEGED_STATE_ROOT / "isaac_mimic_loading_cycles_500_v4_canonical_left.hdf5"


def _decode(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _replace_dataset(dataset: h5py.Dataset, transform: Callable[[np.ndarray], np.ndarray]) -> None:
    values = np.asarray(dataset)
    transformed = np.asarray(transform(values), dtype=values.dtype)
    if transformed.shape != values.shape:
        raise ValueError(
            f"transform changed {dataset.name} shape from {values.shape} to {transformed.shape}"
        )
    dataset[...] = transformed


def _update_root_metadata(data: h5py.Group, *, input_path: Path, canonical_side: str) -> None:
    contract = canonicalization_metadata(canonical_side)
    for key, value in contract.items():
        data.attrs[key] = json.dumps(value) if isinstance(value, list) else value
    data.attrs["array_coordinate_frame"] = f"canonical_{canonical_side}"
    data.attrs["scene_metadata_frame"] = "physical_world"
    data.attrs["side_canonicalization_source"] = str(input_path.resolve())

    env_args = json.loads(_decode(data.attrs.get("env_args", "{}")))
    env_kwargs = dict(env_args.get("env_kwargs", {}))
    env_kwargs.update(contract)
    env_kwargs["array_coordinate_frame"] = f"canonical_{canonical_side}"
    env_kwargs["scene_metadata_frame"] = "physical_world"
    env_args["env_kwargs"] = env_kwargs
    data.attrs["env_args"] = json.dumps(env_args)


def canonicalize_dataset(
    input_path: Path,
    output_path: Path,
    *,
    canonical_side: str = CANONICAL_TRUCK_SIDE,
) -> dict[str, int | str]:
    """Write a canonicalized copy while leaving the physical source untouched."""

    input_path = Path(input_path)
    output_path = Path(output_path)
    canonical_side = validate_truck_side(canonical_side)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must be different")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    handle, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    os.close(handle)
    temp_path = Path(temp_name)
    mirrored_episodes = 0
    total_samples = 0
    side_counts = {"left": 0, "right": 0}
    try:
        shutil.copyfile(input_path, temp_path)
        with h5py.File(temp_path, "r+") as hdf5_file:
            data = hdf5_file.get("data")
            if data is None:
                raise ValueError("source dataset has no /data group")
            if int(data.attrs.get("observation_schema_version", -1)) != OBS_SCHEMA_VERSION:
                raise ValueError(
                    f"source observation schema must be v{OBS_SCHEMA_VERSION}; "
                    f"got v{int(data.attrs.get('observation_schema_version', -1))}"
                )
            if int(data.attrs.get("action_schema_version", -1)) != ACTION_SCHEMA_VERSION:
                raise ValueError(
                    f"source action schema must be v{ACTION_SCHEMA_VERSION}; "
                    f"got v{int(data.attrs.get('action_schema_version', -1))}"
                )
            if int(data.attrs.get("side_canonicalization_version", 0)) != 0:
                existing = {str(key): data.attrs[key] for key in data.attrs}
                validate_canonicalization_metadata(existing)
                raise ValueError("source dataset is already side-canonicalized")

            demos = sorted(
                (name for name in data if str(name).startswith("demo_")),
                key=lambda name: int(str(name).split("_", 1)[1]),
            )
            if not demos:
                raise ValueError("source dataset contains no demonstrations")

            for demo_name in demos:
                demo = data[demo_name]
                side = validate_truck_side(_decode(demo.attrs.get("truck_side", "")))
                side_counts[side] += 1
                reflected = needs_reflection(side, canonical_side)
                mirrored_episodes += int(reflected)
                total_samples += int(demo["actions"].shape[0])

                if reflected:
                    _replace_dataset(
                        demo["obs/flat"],
                        lambda values, s=side: canonicalize_observations(values, s, canonical_side),
                    )
                    _replace_dataset(
                        demo["next_obs/flat"],
                        lambda values, s=side: canonicalize_observations(values, s, canonical_side),
                    )
                    _replace_dataset(
                        demo["actions"],
                        lambda values, s=side: canonicalize_actions(values, s, canonical_side),
                    )
                    if "actions_raw_v3" in demo:
                        _replace_dataset(
                            demo["actions_raw_v3"],
                            lambda values, s=side: canonicalize_actions(values, s, canonical_side),
                        )
                    for key in ("joint_target", "joint_pos"):
                        if key in demo:
                            _replace_dataset(
                                demo[key],
                                lambda values, s=side: canonicalize_joint_values(
                                    values, s, canonical_side
                                ),
                            )
                    if "bucket_pos" in demo:
                        _replace_dataset(
                            demo["bucket_pos"],
                            lambda values, s=side: canonicalize_bucket_positions(
                                values, s, canonical_side
                            ),
                        )
                    if "imu_lin_acc_b" in demo:
                        _replace_dataset(
                            demo["imu_lin_acc_b"],
                            lambda values, s=side: canonicalize_imu_linear_acceleration(
                                values, s, canonical_side
                            ),
                        )
                    if "imu_ang_vel_b" in demo:
                        _replace_dataset(
                            demo["imu_ang_vel_b"],
                            lambda values, s=side: canonicalize_imu_angular_velocity(
                                values, s, canonical_side
                            ),
                        )
                    if "joint_effort_nm" in demo:
                        _replace_dataset(
                            demo["joint_effort_nm"],
                            lambda values, s=side: canonicalize_joint_effort(
                                values, s, canonical_side
                            ),
                        )

                demo.attrs["physical_truck_side"] = side
                demo.attrs["canonical_truck_side"] = canonical_side
                demo.attrs["side_reflected_to_canonical"] = bool(reflected)
                demo.attrs["side_canonicalization_version"] = int(
                    canonicalization_metadata(canonical_side)["side_canonicalization_version"]
                )
                demo.attrs["array_coordinate_frame"] = f"canonical_{canonical_side}"
                demo.attrs["scene_metadata_frame"] = "physical_world"

            _update_root_metadata(
                data,
                input_path=input_path,
                canonical_side=canonical_side,
            )
            hdf5_file.flush()

        os.replace(temp_path, output_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    return {
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "episodes": int(sum(side_counts.values())),
        "samples": int(total_samples),
        "physical_left_episodes": int(side_counts["left"]),
        "physical_right_episodes": int(side_counts["right"]),
        "reflected_episodes": int(mirrored_episodes),
        "canonical_truck_side": canonical_side,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--canonical_side", choices=("left",), default=CANONICAL_TRUCK_SIDE)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = canonicalize_dataset(
        args.input,
        args.output,
        canonical_side=str(args.canonical_side),
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
