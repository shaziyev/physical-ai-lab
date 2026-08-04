"""Append 50 height/return recoveries to the verified 150-episode source."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np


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
    parser.add_argument("--recovery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary = args.output.with_name(args.output.name + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with (
            h5py.File(args.base, "r") as base,
            h5py.File(args.recovery, "r") as recovery,
            h5py.File(temporary, "w") as target,
        ):
            target_data = target.create_group("data")
            target_mask = target.create_group("mask")
            _copy_attrs(base["data"].attrs, target_data)
            target_data.attrs["num_demos"] = 200
            target_data.attrs["total"] = 50_000
            target_data.attrs["dataset_mix"] = json.dumps(
                {
                    "clean_teacher": 70,
                    "general_dagger_recovery": 30,
                    "bed_centering_dagger_recovery": 50,
                    "height_return_dagger_recovery": 50,
                },
                sort_keys=True,
            )
            sources = (
                (base, "bedxy_dagger150", 150),
                (recovery, "height_return_dagger50", 50),
            )
            train_names: list[bytes] = []
            valid_names: list[bytes] = []
            index = 0
            for source, source_label, expected in sources:
                names = sorted(
                    source["data"],
                    key=lambda value: int(value.split("_")[-1]),
                )
                if len(names) != expected:
                    raise ValueError(
                        f"{source_label}: expected {expected}, "
                        f"found {len(names)}"
                    )
                source_train = _split_members(source, "train")
                source_valid = _split_members(source, "valid")
                if (
                    source_train & source_valid
                    or source_train | source_valid != set(names)
                ):
                    raise ValueError(
                        f"{source_label}: invalid train/valid partition"
                    )
                for source_name in names:
                    target_name = f"demo_{index}"
                    source.file.copy(
                        source[f"data/{source_name}"],
                        target_data,
                        name=target_name,
                    )
                    group = target_data[target_name]
                    group.attrs["height_return_merge_source"] = (
                        source_label
                    )
                    group.attrs["height_return_merge_demo"] = source_name
                    count = int(group.attrs["num_samples"])
                    for key, dtype in (
                        ("height_boom_perturbation", np.float32),
                        ("return_stall_mask", np.uint8),
                    ):
                        if key not in group:
                            group.create_dataset(
                                key,
                                data=np.zeros(count, dtype=dtype),
                            )
                    for key, shape in (
                        ("estimated_clearance_m", (count,)),
                        ("estimated_bed_error_xy_m", (count, 2)),
                        ("truth_bed_error_xy_m", (count, 2)),
                        ("height_boom_perturbation", (count,)),
                        ("return_stall_mask", (count,)),
                    ):
                        if key not in group or group[key].shape != shape:
                            raise ValueError(
                                f"{target_name}: {key} must be {shape}"
                            )
                    destination = (
                        valid_names
                        if source_name in source_valid
                        else train_names
                    )
                    destination.append(target_name.encode())
                    index += 1
                    print(
                        f"[{index:03d}/200] "
                        f"{source_label}/{source_name}",
                        flush=True,
                    )
            if len(train_names) != 180 or len(valid_names) != 20:
                raise ValueError(
                    "expected 180 train and 20 valid episodes, found "
                    f"{len(train_names)} and {len(valid_names)}"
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
