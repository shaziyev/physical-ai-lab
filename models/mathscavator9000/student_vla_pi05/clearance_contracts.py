"""Contracts and dependency-light QA for the clearance-conditioned VLA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from models.mathscavator9000.student_bc_transformer.contracts import STUDENT_PROPRIO_DIM
from models.mathscavator9000.student_vla_pi05.contracts import (
    ACTION_DIM,
    RGB_HEIGHT,
    RGB_KEYS,
    RGB_WIDTH,
    decode_strings,
    demo_sort_key,
)
from models.mathscavator9000.student_vla_pi05.contracts import (
    PROPRIO_NAMES as BASE_PROPRIO_NAMES,
)

CLEARANCE_SCALE_M = 4.0
STATE_DIM = STUDENT_PROPRIO_DIM + 1
PROPRIO_NAMES = (
    *BASE_PROPRIO_NAMES,
    "estimated_bucket_low_clearance_above_bed_rim_div_4m",
)
COLLECTION_MODES = ("clean_teacher", "dagger_recovery")
SOURCE_CONTRACT_VERSION = 1


def _json_attr(attrs: h5py.AttributeManager, key: str) -> dict[str, Any]:
    value = attrs.get(key)
    if isinstance(value, bytes):
        value = value.decode()
    if not isinstance(value, str):
        raise ValueError(f"attribute {key!r} must be JSON text")
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError(f"attribute {key!r} must contain a JSON object")
    return parsed


def inspect_clearance_source(
    path: str | Path,
    *,
    sample_images: bool = True,
) -> dict[str, Any]:
    """Validate one completed clean-plus-DAgger HDF5 source."""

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
        failures.append("source is still partial")
        report["passed"] = False
        return report

    try:
        with h5py.File(source, "r") as handle:
            data = handle["data"]
            contract = _json_attr(
                data.attrs,
                "clearance_vla_contract",
            )
            if contract.get("version") != SOURCE_CONTRACT_VERSION:
                failures.append(
                    "clearance_vla_contract.version must be "
                    f"{SOURCE_CONTRACT_VERSION}"
                )
            if contract.get("state_dim") != STATE_DIM:
                failures.append(
                    f"clearance_vla_contract.state_dim must be {STATE_DIM}"
                )
            if bool(contract.get("privileged_clearance_input", True)):
                failures.append("clearance estimator is marked privileged")

            names = sorted(data.keys(), key=demo_sort_key)
            if len(names) != 100:
                failures.append(f"expected 100 demonstrations, found {len(names)}")
            total_steps = 0
            side_counts = {"left": 0, "right": 0}
            mode_counts = {mode: 0 for mode in COLLECTION_MODES}
            label_execution_delta: dict[str, list[float]] = {
                mode: [] for mode in COLLECTION_MODES
            }
            clearance_errors: list[np.ndarray] = []
            intervention_frames = 0
            confidence_values: list[np.ndarray] = []

            for name in names:
                group = data[name]
                steps = int(group.attrs.get("num_samples", -1))
                if steps <= 0:
                    failures.append(f"{name}: invalid num_samples={steps}")
                    continue
                total_steps += steps
                side = str(group.attrs.get("truck_side", ""))
                mode = str(group.attrs.get("collection_mode", ""))
                if side not in side_counts:
                    failures.append(f"{name}: invalid truck_side={side!r}")
                else:
                    side_counts[side] += 1
                if mode not in mode_counts:
                    failures.append(f"{name}: invalid collection_mode={mode!r}")
                    continue
                mode_counts[mode] += 1

                expected = {
                    "obs/proprio": (steps, STUDENT_PROPRIO_DIM),
                    "obs/rgb": (steps, RGB_HEIGHT, RGB_WIDTH, 3),
                    "obs/rgb_left": (steps, RGB_HEIGHT, RGB_WIDTH, 3),
                    "obs/rgb_right": (steps, RGB_HEIGHT, RGB_WIDTH, 3),
                    "actions": (steps, ACTION_DIM),
                    "actions_executed": (steps, ACTION_DIM),
                    "estimated_clearance_m": (steps,),
                    "clearance_ground_confidence": (steps,),
                    "dagger_intervention": (steps,),
                }
                for key, shape in expected.items():
                    if key not in group:
                        failures.append(f"{name}: missing {key}")
                    elif tuple(group[key].shape) != shape:
                        failures.append(
                            f"{name}/{key}: expected {shape}, got "
                            f"{group[key].shape}"
                        )
                if any(key not in group for key in expected):
                    continue

                proprio = np.asarray(group["obs/proprio"], dtype=np.float32)
                labels = np.asarray(group["actions"], dtype=np.float32)
                executed = np.asarray(
                    group["actions_executed"],
                    dtype=np.float32,
                )
                clearance = np.asarray(
                    group["estimated_clearance_m"],
                    dtype=np.float32,
                )
                confidence = np.asarray(
                    group["clearance_ground_confidence"],
                    dtype=np.float32,
                )
                intervention = np.asarray(
                    group["dagger_intervention"],
                    dtype=np.uint8,
                )
                finite = (
                    np.isfinite(proprio).all()
                    and np.isfinite(labels).all()
                    and np.isfinite(executed).all()
                    and np.isfinite(clearance).all()
                    and np.isfinite(confidence).all()
                )
                if not finite:
                    failures.append(f"{name}: non-finite control/state values")
                if max(np.max(np.abs(labels)), np.max(np.abs(executed))) > 1.0 + 1e-6:
                    failures.append(f"{name}: action outside [-1, 1]")
                delta = float(np.max(np.abs(labels - executed)))
                label_execution_delta[mode].append(delta)
                if mode == "clean_teacher" and delta > 1e-7:
                    failures.append(
                        f"{name}: clean label/execution mismatch={delta:.6g}"
                    )
                if mode == "dagger_recovery":
                    frames = int(np.count_nonzero(intervention))
                    intervention_frames += frames
                    if frames == 0:
                        failures.append(f"{name}: no DAgger intervention frames")
                confidence_values.append(confidence)
                if "teacher_obs" in group:
                    truth = (
                        np.asarray(group["teacher_obs"][:, 14], np.float32)
                        * 5.0
                        - 4.0
                    )
                    clearance_errors.append(clearance - truth)

            if side_counts != {"left": 50, "right": 50}:
                failures.append(f"expected 50/50 truck sides, got {side_counts}")
            expected_modes = {"clean_teacher": 70, "dagger_recovery": 30}
            if mode_counts != expected_modes:
                failures.append(
                    f"expected collection modes {expected_modes}, got "
                    f"{mode_counts}"
                )

            split_counts: dict[str, int] = {}
            if "mask" not in handle:
                failures.append("missing mask group")
            else:
                split_union: set[str] = set()
                for split in ("train", "valid"):
                    if split not in handle["mask"]:
                        failures.append(f"missing mask/{split}")
                        continue
                    split_names = decode_strings(handle[f"mask/{split}"][:])
                    split_counts[split] = len(split_names)
                    overlap = split_union.intersection(split_names)
                    if overlap:
                        failures.append(
                            f"split overlap: {sorted(overlap)[:3]}"
                        )
                    split_union.update(split_names)
                if split_union != set(names):
                    failures.append("train/valid masks do not cover all demos")

            if sample_images and names:
                for name in (names[0], names[-1]):
                    group = data[name]
                    index = int(group.attrs["num_samples"]) // 2
                    images = [
                        np.asarray(group[f"obs/{key}"][index], np.uint8)
                        for key in RGB_KEYS
                    ]
                    if min(float(image.std()) for image in images) < 1.0:
                        failures.append(f"{name}: nearly constant RGB stream")
                    differences = [
                        float(
                            np.mean(
                                np.abs(
                                    images[left].astype(np.int16)
                                    - images[right].astype(np.int16)
                                )
                            )
                        )
                        for left, right in ((0, 1), (0, 2), (1, 2))
                    ]
                    if min(differences) < 0.5:
                        failures.append(f"{name}: duplicated RGB streams")

            all_confidence = (
                np.concatenate(confidence_values)
                if confidence_values
                else np.asarray([], dtype=np.float32)
            )
            all_errors = (
                np.concatenate(clearance_errors)
                if clearance_errors
                else np.asarray([], dtype=np.float32)
            )
            report.update(
                {
                    "num_demos": len(names),
                    "total_steps": total_steps,
                    "side_counts": side_counts,
                    "collection_mode_counts": mode_counts,
                    "split_counts": split_counts,
                    "dagger_intervention_frames": intervention_frames,
                    "label_execution_max_abs_delta_by_mode": {
                        mode: (
                            float(max(values)) if values else 0.0
                        )
                        for mode, values in label_execution_delta.items()
                    },
                    "clearance_abs_error_m": {
                        "mean": (
                            float(np.mean(np.abs(all_errors)))
                            if all_errors.size
                            else None
                        ),
                        "p95": (
                            float(np.percentile(np.abs(all_errors), 95))
                            if all_errors.size
                            else None
                        ),
                        "max": (
                            float(np.max(np.abs(all_errors)))
                            if all_errors.size
                            else None
                        ),
                    },
                    "ground_confidence": {
                        "mean": (
                            float(np.mean(all_confidence))
                            if all_confidence.size
                            else None
                        ),
                        "min": (
                            float(np.min(all_confidence))
                            if all_confidence.size
                            else None
                        ),
                    },
                    "clearance_scale_m": CLEARANCE_SCALE_M,
                }
            )
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        failures.append(str(exc))

    report["passed"] = not failures
    return report
