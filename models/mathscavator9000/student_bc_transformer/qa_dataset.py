"""Quality gates for a collected student RGB-D/LiDAR HDF5 dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.mathscavator9000.student_bc_transformer.contracts import (
    DEFAULT_DATASET,
    sha256_file,
)
from models.mathscavator9000.student_bc_transformer.dataset_contracts import (
    PHASE3_VLA_HDF5_CONTRACT,
    STUDENT_V2_CONTRACT,
    detect_dataset_contract,
)


def _json_attr(value: Any) -> dict[str, Any]:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        parsed = json.loads(value)
        return dict(parsed)
    return dict(value)


def inspect(path: str | Path, *, verify_teacher_hash: bool = False) -> dict[str, Any]:
    source = Path(path)
    failures: list[str] = []
    warnings: list[str] = []
    demo_reports: list[dict[str, Any]] = []
    with h5py.File(source, "r") as hdf5_file:
        data = hdf5_file.get("data")
        if data is None:
            raise ValueError(f"dataset has no data group: {source}")
        try:
            dataset_contract, _ = detect_dataset_contract(hdf5_file)
        except ValueError as exc:
            dataset_contract = "unsupported"
            failures.append(str(exc))
        if dataset_contract == STUDENT_V2_CONTRACT:
            geometry = _json_attr(data.attrs.get("geometry_randomization", "{}"))
            for key in (
                "bed_elevation_randomization",
                "pile_shape_randomization",
                "pile_location_randomization",
                "pile_amount_randomization",
            ):
                if geometry.get(key) is not False:
                    failures.append(f"geometry contract must set {key}=false")
            if float(geometry.get("reset_joint_noise", -1.0)) != 0.0:
                failures.append("geometry contract must set reset_joint_noise=0")
        elif dataset_contract == PHASE3_VLA_HDF5_CONTRACT:
            warnings.append(
                "Phase-3 union predates Student-v2 root geometry metadata; "
                "selection and composition are validated from phase3_contract"
            )

        demos = sorted(
            (name for name in data if name.startswith("demo_")),
            key=lambda value: int(value.split("_")[1]),
        )
        if not demos:
            failures.append("dataset has no demonstrations")
        reference_shapes: dict[str, tuple[int, ...]] | None = None
        side_counts = {"left": 0, "right": 0}
        total_steps = 0

        for name in demos:
            demo = data[name]
            required = (
                "obs/proprio",
                "obs/rgb",
                "obs/rgb_left",
                "obs/rgb_right",
                "obs/depth",
                "obs/scan",
                "teacher_obs",
                "actions",
                "actions_executed",
            )
            if dataset_contract == PHASE3_VLA_HDF5_CONTRACT:
                required += (
                    "estimated_clearance_m",
                    "estimated_bed_error_xy_m",
                )
            missing = [key for key in required if key not in demo]
            if missing:
                failures.append(f"{name}: missing {missing}")
                continue
            arrays = {key: demo[key] for key in required}
            lengths = {key: int(value.shape[0]) for key, value in arrays.items()}
            if len(set(lengths.values())) != 1:
                failures.append(f"{name}: unaligned lengths {lengths}")
                continue
            steps = next(iter(lengths.values()))
            total_steps += steps
            shapes = {key: tuple(value.shape[1:]) for key, value in arrays.items()}
            if reference_shapes is None:
                reference_shapes = shapes
            elif shapes != reference_shapes:
                failures.append(f"{name}: shapes differ from first demo: {shapes}")

            rgb_streams = {
                "front": np.asarray(demo["obs/rgb"]),
                "left": np.asarray(demo["obs/rgb_left"]),
                "right": np.asarray(demo["obs/rgb_right"]),
            }
            depth = np.asarray(demo["obs/depth"], dtype=np.float32)
            scan = np.asarray(demo["obs/scan"], dtype=np.float32)
            proprio = np.asarray(demo["obs/proprio"], dtype=np.float32)
            actions = np.asarray(demo["actions"], dtype=np.float32)
            finite_values = [depth, scan, proprio, actions]
            if dataset_contract == PHASE3_VLA_HDF5_CONTRACT:
                finite_values.extend(
                    (
                        np.asarray(demo["estimated_clearance_m"], dtype=np.float32),
                        np.asarray(demo["estimated_bed_error_xy_m"], dtype=np.float32),
                    )
                )
            if not all(np.all(np.isfinite(values)) for values in finite_values):
                failures.append(f"{name}: non-finite numeric values")
            rgb_stats: dict[str, dict[str, float]] = {}
            for stream_name, rgb in rgb_streams.items():
                if rgb.dtype != np.uint8:
                    failures.append(
                        f"{name}: {stream_name} RGB dtype is {rgb.dtype}, expected uint8"
                    )
                stream_std = float(rgb.std())
                if stream_std < 2.0:
                    failures.append(
                        f"{name}: {stream_name} RGB is blank or nearly uniform"
                    )
                frame_delta = (
                    float(
                        np.mean(
                            np.abs(
                                rgb[1:].astype(np.float32)
                                - rgb[:-1].astype(np.float32)
                            )
                        )
                    )
                    if steps > 1
                    else 0.0
                )
                if frame_delta < 0.05:
                    failures.append(
                        f"{name}: {stream_name} RGB appears frozen "
                        f"(mean frame delta={frame_delta:.4f})"
                    )
                rgb_stats[stream_name] = {
                    "std": stream_std,
                    "frame_delta": frame_delta,
                }
            for key, values in (("depth", depth), ("scan", scan)):
                if values.ndim != 4 or values.shape[1] != 2:
                    failures.append(f"{name}: {key} is not [T,2,H,W]")
                    continue
                if float(values.min()) < -1.0e-3 or float(values.max()) > 1.001:
                    failures.append(f"{name}: {key} is outside normalized [0,1]")
                validity = values[:, 1]
                valid_fraction = float(np.mean(validity > 0.5))
                if valid_fraction < 0.01:
                    failures.append(f"{name}: {key} has too few valid returns ({valid_fraction:.4f})")
            if float(np.max(np.abs(actions))) > 1.001:
                failures.append(f"{name}: action exceeds normalized bounds")

            side = str(demo.attrs.get("truck_side", ""))
            if side in side_counts:
                side_counts[side] += 1
            else:
                failures.append(f"{name}: invalid or missing truck_side={side!r}")
            demo_reports.append(
                {
                    "demo": name,
                    "steps": steps,
                    "truck_side": side,
                    "rgb_streams": rgb_stats,
                    "depth_valid_fraction": float(np.mean(depth[:, 1] > 0.5)),
                    "scan_valid_fraction": float(np.mean(scan[:, 1] > 0.5)),
                    "final_delivered_mass_kg": float(demo["delivered_mass_kg"][-1]),
                }
            )

        if abs(side_counts["left"] - side_counts["right"]) > 1:
            failures.append(f"truck sides are unbalanced: {side_counts}")
        mask = hdf5_file.get("mask")
        if mask is None or "train" not in mask or "valid" not in mask:
            failures.append("train/valid masks are missing")
            train_names: set[str] = set()
            valid_names: set[str] = set()
        else:
            train_names = set(mask["train"].asstr()[()])
            valid_names = set(mask["valid"].asstr()[()])
            if not train_names:
                failures.append("train mask is empty")
            if not valid_names:
                warnings.append("valid mask is empty")
            if train_names & valid_names:
                failures.append("train and valid masks overlap")
            if train_names | valid_names != set(demos):
                failures.append("train/valid masks do not cover every demo exactly once")

        teacher_checkpoint = Path(str(data.attrs.get("teacher_checkpoint", "")))
        stored_hash = str(data.attrs.get("teacher_checkpoint_sha256", "")).lower()
        if dataset_contract == PHASE3_VLA_HDF5_CONTRACT:
            warnings.append(
                "Phase-3 combines clean and recovery sources and has no single "
                "teacher_checkpoint_sha256"
            )
            if verify_teacher_hash:
                failures.append(
                    "cannot verify one teacher checkpoint hash for the mixed-source Phase-3 union"
                )
        else:
            if len(stored_hash) != 64:
                failures.append("teacher_checkpoint_sha256 is missing or malformed")
            if verify_teacher_hash:
                if not teacher_checkpoint.is_file():
                    failures.append(f"teacher checkpoint is unavailable: {teacher_checkpoint}")
                elif sha256_file(teacher_checkpoint).lower() != stored_hash:
                    failures.append("teacher checkpoint SHA-256 does not match dataset provenance")

    return {
        "path": str(source.resolve()),
        "dataset_contract": dataset_contract,
        "passed": not failures,
        "failures": failures,
        "warnings": warnings,
        "num_demos": len(demo_reports),
        "total_steps": total_steps,
        "side_counts": side_counts,
        "reference_shapes": reference_shapes,
        "demos": demo_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run student dataset quality gates.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--verify_teacher_hash", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    report = inspect(args.dataset, verify_teacher_hash=args.verify_teacher_hash)
    summary = {
        key: value
        for key, value in report.items()
        if key != "demos"
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
