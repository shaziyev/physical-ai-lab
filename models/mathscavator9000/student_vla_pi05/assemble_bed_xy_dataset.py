"""Assemble existing 100 episodes plus 50 bed-centering DAgger recoveries."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from models.mathscavator9000.student_vla_pi05.bed_xy_estimator import (
    BED_XY_DOWNSAMPLE,
    BED_XY_IMAGE_DOWNSAMPLE,
    BED_XY_SCALE_M,
    BED_XY_STATE_DIM,
    BED_XY_TRACKER_WINDOW,
    BedXYTracker,
    load_estimator,
    physical_bucket_xy_from_group,
    truth_bed_center_xy_from_group,
)


def _estimate_group(
    model,
    group: h5py.Group,
    *,
    device: torch.device,
    batch_size: int,
) -> None:
    count = int(group.attrs["num_samples"])
    raw_parts: list[np.ndarray] = []
    vertical, horizontal = BED_XY_DOWNSAMPLE
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            scan = torch.as_tensor(
                np.asarray(
                    group["obs/scan"][
                        start:stop,
                        :,
                        ::vertical,
                        ::horizontal,
                    ],
                    np.float32,
                ),
                device=device,
            )
            proprio = torch.as_tensor(
                np.asarray(
                    group["obs/proprio"][start:stop],
                    np.float32,
                ),
                device=device,
            )
            images = torch.as_tensor(
                np.stack(
                    [
                        np.asarray(
                            group[f"obs/{key}"][
                                start:stop,
                                ::BED_XY_IMAGE_DOWNSAMPLE,
                                ::BED_XY_IMAGE_DOWNSAMPLE,
                                :,
                            ],
                            np.uint8,
                        ).transpose(0, 3, 1, 2)
                        for key in ("rgb", "rgb_left", "rgb_right")
                    ],
                    axis=1,
                ),
                device=device,
                dtype=torch.float32,
            ) / 255.0
            raw_parts.append(
                model(scan, proprio, images).cpu().numpy()
                * BED_XY_SCALE_M
            )
    raw_center = np.concatenate(raw_parts).astype(np.float32)
    tracker = BedXYTracker(window=BED_XY_TRACKER_WINDOW)
    tracked_center = np.stack(
        [tracker.update(value) for value in raw_center],
        axis=0,
    )
    bucket_xy = physical_bucket_xy_from_group(group)
    truth_center = truth_bed_center_xy_from_group(group)
    group.create_dataset(
        "raw_bed_center_xy_m",
        data=raw_center,
    )
    group.create_dataset(
        "tracked_bed_center_xy_m",
        data=tracked_center,
    )
    group.create_dataset(
        "estimated_bed_error_xy_m",
        data=(tracked_center - bucket_xy).astype(np.float32),
    )
    group.create_dataset(
        "truth_bed_error_xy_m",
        data=(truth_center - bucket_xy).astype(np.float32),
    )
    group.create_dataset(
        "bed_centering_swing_perturbation",
        data=np.zeros(count, np.float32),
    )


def _copy_attrs(source: h5py.AttributeManager, target) -> None:
    for key, value in source.items():
        target.attrs[key] = value


def _split_members(source: h5py.File, split: str) -> set[str]:
    return {
        value.decode() if isinstance(value, bytes) else str(value)
        for value in source[f"mask/{split}"][:]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--bed-dagger", type=Path, required=True)
    parser.add_argument("--estimator", type=Path, required=True)
    parser.add_argument("--estimator-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = json.loads(
        args.estimator_report.read_text(encoding="utf-8-sig")
    )
    if not bool(report.get("passed", False)):
        raise ValueError("bed X/Y estimator accuracy gate did not pass")
    model, metadata = load_estimator(args.estimator, device="cuda")
    temporary = args.output.with_name(args.output.name + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with (
            h5py.File(args.base, "r") as base,
            h5py.File(args.bed_dagger, "r") as recovery,
            h5py.File(temporary, "w") as target,
        ):
            target_data = target.create_group("data")
            target_mask = target.create_group("mask")
            _copy_attrs(recovery["data"].attrs, target_data)
            target_data.attrs["num_demos"] = 150
            target_data.attrs["total"] = 37_500
            target_data.attrs["dataset_mix"] = json.dumps(
                {
                    "clean_teacher": 70,
                    "general_dagger_recovery": 30,
                    "bed_centering_dagger_recovery": 50,
                },
                sort_keys=True,
            )
            target_data.attrs["bed_xy_vla_contract"] = json.dumps(
                {
                    "version": 1,
                    "state_dim": BED_XY_STATE_DIM,
                    "estimator": str(args.estimator.resolve()),
                    "estimator_metadata": metadata,
                    "tracker": (
                        "causal_median_window_"
                        f"{BED_XY_TRACKER_WINDOW}"
                    ),
                    "privileged_runtime_input": False,
                },
                sort_keys=True,
            )
            sources: list[tuple[h5py.File, str, int]] = [
                (base, "existing_clearance100", 100),
                (recovery, "bed_centering_dagger50", 50),
            ]
            index = 0
            train_names: list[bytes] = []
            valid_names: list[bytes] = []
            for source, source_label, expected in sources:
                names = sorted(
                    source["data"],
                    key=lambda value: int(value.split("_")[-1]),
                )
                source_train = _split_members(source, "train")
                source_valid = _split_members(source, "valid")
                if source_train & source_valid:
                    raise ValueError(
                        f"{source_label}: train/valid masks overlap"
                    )
                if source_train | source_valid != set(names):
                    raise ValueError(
                        f"{source_label}: train/valid masks do not cover data"
                    )
                if len(names) != expected:
                    raise ValueError(
                        f"{source_label}: expected {expected}, "
                        f"found {len(names)}"
                    )
                for source_name in names:
                    target_name = f"demo_{index}"
                    source.file.copy(
                        source[f"data/{source_name}"],
                        target_data,
                        name=target_name,
                    )
                    group = target_data[target_name]
                    group.attrs["bed_xy_merge_source"] = source_label
                    group.attrs["bed_xy_merge_demo"] = source_name
                    if "estimated_bed_error_xy_m" not in group:
                        _estimate_group(
                            model,
                            group,
                            device=torch.device("cuda"),
                            batch_size=args.batch_size,
                        )
                    for key in (
                        "estimated_bed_error_xy_m",
                        "truth_bed_error_xy_m",
                        "raw_bed_center_xy_m",
                        "tracked_bed_center_xy_m",
                    ):
                        if group[key].shape != (250, 2):
                            raise ValueError(
                                f"{target_name}: invalid {key} shape"
                            )
                    destination = (
                        valid_names
                        if source_name in source_valid
                        else train_names
                    )
                    destination.append(target_name.encode())
                    index += 1
                    print(
                        f"[{index:03d}/150] {source_label}/{source_name}",
                        flush=True,
                    )
            string_dtype = h5py.string_dtype(encoding="utf-8")
            target_mask.create_dataset(
                "train",
                data=np.asarray(train_names, dtype=string_dtype),
            )
            target_mask.create_dataset(
                "valid",
                data=np.asarray(valid_names, dtype=string_dtype),
            )
            target.flush()
        os.replace(temporary, args.output)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    print(f"published {args.output.resolve()}")


if __name__ == "__main__":
    main()
