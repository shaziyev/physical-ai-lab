"""Merge compatible clean and recovery student shards into one HDF5 file."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def _required_contract(data: h5py.Group) -> dict[str, str]:
    keys = (
        "student_observation_schema_version",
        "observation_schema_version",
        "action_schema_version",
        "teacher_checkpoint_sha256",
        "sensor_contract",
        "geometry_randomization",
        "student_observation_coordinate_frame",
        "student_action_coordinate_frame",
    )
    return {key: str(data.attrs.get(key, "")) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge compatible student HDF5 shards.")
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.input) < 2:
        raise ValueError("provide at least two --input datasets")

    sources = [Path(value).resolve() for value in args.input]
    output_path = Path(args.output).resolve()
    partial_path = output_path.with_name(output_path.name + ".partial")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    if partial_path.exists():
        raise FileExistsError(f"partial output already exists: {partial_path}")

    handles = [h5py.File(path, "r") for path in sources]
    try:
        contracts = [_required_contract(handle["data"]) for handle in handles]
        if any(contract != contracts[0] for contract in contracts[1:]):
            raise ValueError(
                "input contracts differ; refusing to merge:\n"
                + json.dumps(
                    {str(path): contract for path, contract in zip(sources, contracts)},
                    indent=2,
                )
            )
        with h5py.File(partial_path, "w") as output:
            data = output.create_group("data")
            mask = output.create_group("mask")
            for key, value in handles[0]["data"].attrs.items():
                data.attrs[key] = value
            new_masks: dict[str, list[str]] = {}
            next_index = 0
            total_steps = 0
            for source_index, handle in enumerate(handles):
                source_data = handle["data"]
                name_map: dict[str, str] = {}
                demos = sorted(
                    (name for name in source_data if name.startswith("demo_")),
                    key=lambda value: int(value.split("_")[1]),
                )
                for old_name in demos:
                    new_name = f"demo_{next_index}"
                    handle.copy(f"data/{old_name}", data, name=new_name)
                    data[new_name].attrs["merge_source_dataset"] = str(sources[source_index])
                    data[new_name].attrs["merge_source_demo"] = old_name
                    name_map[old_name] = new_name
                    total_steps += int(data[new_name].attrs["num_samples"])
                    next_index += 1
                for filter_name in handle["mask"]:
                    new_masks.setdefault(filter_name, []).extend(
                        name_map[name]
                        for name in handle[f"mask/{filter_name}"].asstr()[()]
                        if name in name_map
                    )
                print(
                    f"[student-merge] {sources[source_index]}: {len(demos)} demos",
                    flush=True,
                )
            for filter_name, names in new_masks.items():
                mask.create_dataset(
                    filter_name,
                    data=np.asarray(names, dtype=h5py.string_dtype("utf-8")),
                )
            data.attrs["total"] = int(total_steps)
            data.attrs["num_demos"] = int(next_index)
            data.attrs["merged_source_datasets"] = json.dumps([str(path) for path in sources])
            data.attrs["action_noise_probability"] = "mixed_by_demo_source"
            output.flush()
        os.replace(partial_path, output_path)
    finally:
        for handle in handles:
            handle.close()
    print(
        f"[student-merge] published {next_index} demos, {total_steps} steps -> {output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
