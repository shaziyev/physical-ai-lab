"""Shared contracts and dependency-light QA for student VLA source shards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

FPS = 10
ACTION_DIM = 4
STATE_DIM = 18
RGB_HEIGHT = 192
RGB_WIDTH = 320
RGB_KEYS = ("rgb", "rgb_left", "rgb_right")
IMAGE_FEATURES = ("image", "image_left", "image_right")

PROPRIO_NAMES = (
    "joint_pos_swing_normalized",
    "joint_pos_boom_normalized",
    "joint_pos_stick_normalized",
    "joint_pos_bucket_normalized",
    "joint_vel_swing_div_2rad_s",
    "joint_vel_boom_div_2rad_s",
    "joint_vel_stick_div_2rad_s",
    "joint_vel_bucket_div_2rad_s",
    "previous_action_swing",
    "previous_action_boom",
    "previous_action_stick",
    "previous_action_bucket",
    "imu_linear_accel_x_in_g",
    "imu_linear_accel_y_in_g",
    "imu_linear_accel_z_in_g",
    "imu_angular_vel_x_div_2rad_s",
    "imu_angular_vel_y_div_2rad_s",
    "imu_angular_vel_z_div_2rad_s",
)

ACTION_NAMES = (
    "normalized_joint_rate_swing",
    "normalized_joint_rate_boom",
    "normalized_joint_rate_stick",
    "normalized_joint_rate_bucket",
)

PILOT_PROMPTS = (
    "load one scoop of soil into the haul truck",
    "dig one bucket of soil and dump it into the truck",
    "scoop soil from the pile and place one load in the truck",
    "perform one excavation cycle and load the haul truck",
)


def demo_sort_key(name: str) -> int:
    """Sort robomimic-style ``demo_N`` names numerically."""

    return int(name.rsplit("_", 1)[1])


def decode_strings(values: Any) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def selected_demos(handle: h5py.File, split: str) -> list[str]:
    if split == "all":
        return sorted(handle["data"].keys(), key=demo_sort_key)
    if "mask" not in handle or split not in handle["mask"]:
        raise KeyError(f"source dataset has no mask/{split}")
    return decode_strings(handle[f"mask/{split}"][:])


def _json_attr(attrs: h5py.AttributeManager, key: str) -> dict[str, Any]:
    value = attrs.get(key)
    if isinstance(value, bytes):
        value = value.decode()
    if not isinstance(value, str):
        raise ValueError(f"data attribute {key!r} must be JSON text")
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError(f"data attribute {key!r} must contain a JSON object")
    return parsed


def inspect_source(path: str | Path, *, sample_images: bool = True) -> dict[str, Any]:
    """Validate one completed student HDF5 shard without loading it into memory."""

    source = Path(path).resolve()
    failures: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {
        "path": str(source),
        "exists": source.is_file(),
        "failures": failures,
        "warnings": warnings,
    }
    if not source.is_file():
        failures.append("source file does not exist")
        report["passed"] = False
        return report
    if source.name.endswith(".partial"):
        failures.append("source is an active partial file")
        report["passed"] = False
        return report

    try:
        with h5py.File(source, "r") as handle:
            if "data" not in handle:
                raise ValueError("missing data group")
            data = handle["data"]
            attrs = data.attrs
            expected_attrs = {
                "action_mode": "rate_direct",
                "action_schema_version": 4,
                "action_dim": ACTION_DIM,
                "student_dataset_schema_version": 2,
                "student_observation_schema_version": 2,
                "student_proprio_dim": STATE_DIM,
                "student_action_coordinate_frame": "physical_machine",
                "student_observation_coordinate_frame": "physical_machine",
            }
            for key, expected in expected_attrs.items():
                actual = attrs.get(key)
                if isinstance(actual, np.generic):
                    actual = actual.item()
                if actual != expected:
                    failures.append(f"data attribute {key}: expected {expected!r}, got {actual!r}")

            sensor = _json_attr(attrs, "sensor_contract")
            expected_sensor = {
                "policy_hz": FPS,
                "rgb_dtype": "uint8",
                "rgb_shape_hwc": [RGB_HEIGHT, RGB_WIDTH, 3],
                "rgb_synchronization": "same_policy_step",
            }
            for key, expected in expected_sensor.items():
                if sensor.get(key) != expected:
                    failures.append(f"sensor_contract.{key}: expected {expected!r}, got {sensor.get(key)!r}")
            streams = sensor.get("rgb_streams", {})
            if set(streams) != set(RGB_KEYS):
                failures.append(f"sensor_contract.rgb_streams must contain {list(RGB_KEYS)}")

            names = sorted(data.keys(), key=demo_sort_key)
            if not names:
                failures.append("dataset has no demonstrations")
                report.update({"num_demos": 0, "total_steps": 0})
                report["passed"] = False
                return report

            split_names: dict[str, list[str]] = {}
            if "mask" not in handle:
                failures.append("missing mask group")
            else:
                for split in ("train", "valid"):
                    if split not in handle["mask"]:
                        failures.append(f"missing mask/{split}")
                    else:
                        split_names[split] = decode_strings(handle[f"mask/{split}"][:])
                if set(split_names.get("train", ())) & set(split_names.get("valid", ())):
                    failures.append("mask/train and mask/valid overlap")
                if set(split_names.get("train", ())) | set(split_names.get("valid", ())) != set(names):
                    failures.append("train and valid masks do not cover the demonstrations exactly")

            side_counts = {"left": 0, "right": 0, "unknown": 0}
            total_steps = 0
            action_min = np.full(ACTION_DIM, np.inf, dtype=np.float32)
            action_max = np.full(ACTION_DIM, -np.inf, dtype=np.float32)
            action_mismatch_max = 0.0
            first_shapes: dict[str, list[int]] = {}

            for demo_name in names:
                group = data[demo_name]
                steps = int(group.attrs.get("num_samples", -1))
                if steps <= 0:
                    failures.append(f"{demo_name}: invalid num_samples={steps}")
                    continue
                total_steps += steps
                side = str(group.attrs.get("truck_side", "unknown"))
                side_counts[side if side in side_counts else "unknown"] += 1

                expected_shapes = {
                    "obs/proprio": (steps, STATE_DIM),
                    "obs/rgb": (steps, RGB_HEIGHT, RGB_WIDTH, 3),
                    "obs/rgb_left": (steps, RGB_HEIGHT, RGB_WIDTH, 3),
                    "obs/rgb_right": (steps, RGB_HEIGHT, RGB_WIDTH, 3),
                    "actions": (steps, ACTION_DIM),
                    "actions_executed": (steps, ACTION_DIM),
                }
                for key, expected_shape in expected_shapes.items():
                    if key not in group:
                        failures.append(f"{demo_name}: missing {key}")
                        continue
                    dataset = group[key]
                    if tuple(dataset.shape) != expected_shape:
                        failures.append(f"{demo_name}/{key}: expected {expected_shape}, got {dataset.shape}")
                    if demo_name == names[0]:
                        first_shapes[key] = list(dataset.shape)

                if "actions" in group and "actions_executed" in group:
                    actions = np.asarray(group["actions"], dtype=np.float32)
                    executed = np.asarray(group["actions_executed"], dtype=np.float32)
                    if not np.isfinite(actions).all() or not np.isfinite(executed).all():
                        failures.append(f"{demo_name}: actions contain non-finite values")
                    else:
                        action_min = np.minimum(action_min, executed.min(axis=0))
                        action_max = np.maximum(action_max, executed.max(axis=0))
                        action_mismatch_max = max(
                            action_mismatch_max,
                            float(np.max(np.abs(actions - executed))),
                        )
                        if np.max(np.abs(executed)) > 1.0 + 1e-6:
                            failures.append(f"{demo_name}: direct-rate action lies outside [-1, 1]")

                if "obs/proprio" in group:
                    proprio = np.asarray(group["obs/proprio"], dtype=np.float32)
                    if not np.isfinite(proprio).all():
                        failures.append(f"{demo_name}: proprio contains non-finite values")

            if action_mismatch_max > 1e-7:
                failures.append(
                    "actions and actions_executed differ despite the clean rate_direct action contract "
                    f"(max abs difference {action_mismatch_max:.6g})"
                )

            image_samples: dict[str, Any] = {}
            if sample_images:
                sample_demo_names = sorted(
                    {names[0], names[len(names) // 2], names[-1]},
                    key=demo_sort_key,
                )
                for demo_name in sample_demo_names:
                    group = data[demo_name]
                    steps = int(group.attrs["num_samples"])
                    indices = sorted({0, steps // 2, steps - 1})
                    arrays = {
                        key: np.asarray(group[f"obs/{key}"][indices], dtype=np.uint8)
                        for key in RGB_KEYS
                    }
                    for key, array in arrays.items():
                        if float(array.std()) < 1.0:
                            failures.append(f"{demo_name}/obs/{key}: sampled images are nearly constant")
                    pair_differences = {
                        "front_left": float(
                            np.mean(np.abs(arrays["rgb"].astype(np.int16) - arrays["rgb_left"].astype(np.int16)))
                        ),
                        "front_right": float(
                            np.mean(np.abs(arrays["rgb"].astype(np.int16) - arrays["rgb_right"].astype(np.int16)))
                        ),
                        "left_right": float(
                            np.mean(
                                np.abs(arrays["rgb_left"].astype(np.int16) - arrays["rgb_right"].astype(np.int16))
                            )
                        ),
                    }
                    if min(pair_differences.values()) < 0.5:
                        failures.append(f"{demo_name}: two sampled camera streams appear duplicated")
                    image_samples[demo_name] = {
                        "std": {key: float(value.std()) for key, value in arrays.items()},
                        "mean_absolute_pair_difference": pair_differences,
                    }

            report.update(
                {
                    "num_demos": len(names),
                    "total_steps": total_steps,
                    "split_counts": {key: len(value) for key, value in split_names.items()},
                    "side_counts": side_counts,
                    "first_demo_shapes": first_shapes,
                    "action_min": action_min.tolist(),
                    "action_max": action_max.tolist(),
                    "action_vs_executed_max_abs_difference": action_mismatch_max,
                    "sampled_images": image_samples,
                    "sensor_contract": sensor,
                    "teacher_checkpoint_sha256": str(attrs.get("teacher_checkpoint_sha256", "")),
                }
            )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        failures.append(str(exc))

    report["passed"] = not failures
    return report
