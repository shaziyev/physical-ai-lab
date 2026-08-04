from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from models.mathscavator9000.student_bc_transformer.contracts import STUDENT_PROPRIO_DIM, sensor_contract
from models.mathscavator9000.student_bc_transformer.dataset_contracts import STUDENT_V2_CONTRACT
from models.mathscavator9000.student_bc_transformer.dataset_io import (
    EpisodeBuffer,
    StudentDatasetWriter,
    inspect_dataset,
)
from models.mathscavator9000.student_bc_transformer.qa_dataset import inspect as inspect_qa
from models.mathscavator9000.student_bc_transformer.randomization import geometry_randomization_contract


def _episode(side_seed: int, steps: int = 3) -> EpisodeBuffer:
    rng = np.random.default_rng(side_seed)
    buffer = EpisodeBuffer()
    for step in range(steps):
        buffer.append(
            proprio=rng.normal(size=STUDENT_PROPRIO_DIM),
            rgb=rng.integers(0, 255, size=(8, 12, 3), dtype=np.uint8),
            rgb_left=rng.integers(0, 255, size=(8, 12, 3), dtype=np.uint8),
            rgb_right=rng.integers(0, 255, size=(8, 12, 3), dtype=np.uint8),
            depth=np.stack((rng.uniform(0.0, 1.0, size=(8, 12)), np.ones((8, 12)))),
            scan=np.stack((rng.uniform(0.0, 1.0, size=(4, 16)), np.ones((4, 16)))),
            teacher_obs=rng.normal(size=50),
            action=rng.uniform(-1.0, 1.0, size=4),
            action_executed=rng.uniform(-1.0, 1.0, size=4),
            delivered_mass_kg=1000.0 + step,
            bucket_mass_kg=1200.0,
            collision_steps=0,
        )
    return buffer


def test_validation_holdout_keeps_both_physical_truck_sides(tmp_path: Path) -> None:
    output = tmp_path / "balanced.hdf5"
    with StudentDatasetWriter(
        output,
        root_metadata={
            "teacher_checkpoint_sha256": "b" * 64,
            "geometry_randomization": geometry_randomization_contract(),
        },
        valid_fraction=0.1,
    ) as writer:
        for index in range(40):
            writer.add_episode(
                _episode(index),
                episode_metadata={"truck_side": "left" if index % 2 == 0 else "right"},
            )
    with h5py.File(output, "r") as source:
        valid = list(source["mask/valid"].asstr()[()])
        train = list(source["mask/train"].asstr()[()])
        sides = [str(source[f"data/{name}"].attrs["truck_side"]) for name in valid]
    assert len(valid) == 4
    assert len(train) == 36
    assert not set(valid) & set(train)
    assert sides.count("left") == 2 and sides.count("right") == 2


def test_atomic_student_dataset_layout(tmp_path: Path) -> None:
    output = tmp_path / "student.hdf5"
    metadata = {
        "env_args": {"env_name": "test", "type": 1, "env_kwargs": {}},
        "teacher_checkpoint": "teacher.pth",
        "teacher_checkpoint_sha256": "a" * 64,
        "sensor_contract": sensor_contract(rgb_width=12, rgb_height=8, lidar_channels=4, lidar_azimuth_bins=16),
        "geometry_randomization": geometry_randomization_contract(),
        "student_observation_coordinate_frame": "physical_machine",
        "student_action_coordinate_frame": "physical_machine",
    }
    with StudentDatasetWriter(output, root_metadata=metadata, valid_fraction=0.5) as writer:
        writer.add_episode(
            _episode(1),
            episode_metadata={"truck_side": "left", "metrics": {"cycle_success": True}},
        )
        writer.add_episode(
            _episode(2),
            episode_metadata={"truck_side": "right", "metrics": {"cycle_success": True}},
        )
    assert output.is_file()
    assert not output.with_name(output.name + ".partial").exists()
    report = inspect_dataset(output)
    assert report["num_demos"] == 2
    assert report["train_demos"] == 1
    assert report["valid_demos"] == 1
    assert report["shapes"]["proprio"] == [STUDENT_PROPRIO_DIM]
    assert report["shapes"]["rgb"] == [8, 12, 3]
    assert report["shapes"]["rgb_left"] == [8, 12, 3]
    assert report["shapes"]["rgb_right"] == [8, 12, 3]
    assert report["shapes"]["depth"] == [2, 8, 12]
    assert report["shapes"]["scan"] == [2, 4, 16]
    qa_report = inspect_qa(output)
    assert qa_report["passed"], qa_report["failures"]
    assert qa_report["dataset_contract"] == STUDENT_V2_CONTRACT
