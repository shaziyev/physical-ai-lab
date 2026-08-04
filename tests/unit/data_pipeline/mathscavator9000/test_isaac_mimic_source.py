from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from data_pipeline.mathscavator9000.mimic.isaac_mimic_source import (
    EEF_NAME,
    accepted_reference_paths,
    build_source_episode,
    write_mimic_source_hdf5,
)


def _write_capture(root: Path, phases: list[str]) -> Path:
    episode = root / "teleop_2026-01-01_00-00-00" / "episode_0001"
    episode.mkdir(parents=True)
    (episode / "quality_report.json").write_text(
        json.dumps({"capture_ready_for_replay": True}),
        encoding="utf-8",
    )
    (episode / "metadata.json").write_text(
        json.dumps(
            {
                "scene_randomization": {
                    "dump_point_m": [-5.2, -5.7, 5.4],
                    "truck_yaw_deg": 3.0,
                }
            }
        ),
        encoding="utf-8",
    )
    header = [
        "frame",
        "time_s",
        "phase",
        "target_swing",
        "target_boom",
        "target_stick",
        "target_bucket",
        "bucket_x",
        "bucket_y",
        "bucket_z",
    ]
    lines = [",".join(header)]
    for index, phase in enumerate(phases):
        row = [
            index,
            index / 60.0,
            phase,
            0.001 * index,
            0.7 + 0.001 * index,
            0.4 - 0.001 * index,
            -2.0 + 0.001 * index,
            0.01 * index,
            6.0 - 0.01 * index,
            1.0 + 0.005 * index,
        ]
        lines.append(",".join(str(value) for value in row))
    reference = episode / "reference.csv"
    reference.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return reference


def test_export_builds_official_mimic_datagen_groups(tmp_path: Path):
    phases = ["dig"] * 12 + ["carry"] * 12 + ["dump"] * 12 + ["return"] * 12
    reference = _write_capture(tmp_path, phases)
    assert accepted_reference_paths(tmp_path) == [reference]

    episode = build_source_episode(reference)
    assert episode.actions.shape == (8, 8)
    assert episode.eef_pose.shape == (8, 4, 4)
    assert np.count_nonzero(np.diff(episode.dig_done.astype(np.int8)) == 1) == 1
    assert np.count_nonzero(np.diff(episode.dump_done.astype(np.int8)) == 1) == 1

    output = write_mimic_source_hdf5(tmp_path / "source.hdf5", [episode])
    with h5py.File(output, "r") as hdf5_file:
        demo = hdf5_file["data/demo_0"]
        assert demo["actions"].shape == (8, 8)
        assert demo[f"obs/datagen_info/eef_pose/{EEF_NAME}"].shape == (8, 4, 4)
        assert demo["obs/datagen_info/object_pose/pile"].shape == (8, 4, 4)
        assert demo["obs/datagen_info/object_pose/truck"].shape == (8, 4, 4)


def test_nonmonotonic_phase_labels_are_rejected(tmp_path: Path):
    phases = ["dig"] * 12 + ["carry"] * 12 + ["return"] * 12 + ["dump"] * 12
    reference = _write_capture(tmp_path, phases)
    try:
        build_source_episode(reference)
    except ValueError as exc:
        assert "monotonic" in str(exc)
    else:
        raise AssertionError("Expected non-monotonic Mimic phase annotations to be rejected")
