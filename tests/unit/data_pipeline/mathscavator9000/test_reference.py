from __future__ import annotations

import csv
from pathlib import Path

import pytest

from data_pipeline.mathscavator9000.replay.reference import load_reference
from robots.mathscavator9000.constants import JOINT_NAMES


def test_reference_rejects_non_contiguous_timestamps(tmp_path: Path) -> None:
    short_names = {
        "base_chassis_joint": "swing",
        "chassis_boom_joint": "boom",
        "boom_stick_joint": "stick",
        "stick_bucket_joint": "bucket",
    }
    fields = ["time_s"]
    for kind in ("target", "actual"):
        fields.extend(f"{kind}_{short_names[name]}" for name in JOINT_NAMES)

    path = tmp_path / "reference.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for timestamp in (0.0, 1.0 / 60.0, 0.5):
            row = {field: 0.0 for field in fields}
            row["time_s"] = timestamp
            writer.writerow(row)
    with pytest.raises(ValueError, match="non-uniform timestamps"):
        load_reference(path)
