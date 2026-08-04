from __future__ import annotations

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="rollout recording uses Torch tensors")
pytestmark = pytest.mark.requires_torch

from data_pipeline.common.rollout_log import RolloutRecorder
from data_pipeline.mathscavator9000.transforms.dataset_io import DemoRecord, DemoWriter
from robots.mathscavator9000.constants import LEGACY_ACTION_SCHEMA_VERSION, OBS_DIM, OBS_NAMES, OBS_SCHEMA_VERSION


def make_record(samples: int = 3) -> DemoRecord:
    return DemoRecord(
        obs=np.zeros((samples + 1, OBS_DIM), dtype=np.float32),
        actions=np.zeros((samples, 4), dtype=np.float32),
        joint_target=np.zeros((samples, 4), dtype=np.float32),
        joint_pos=np.zeros((samples, 4), dtype=np.float32),
        bucket_pos=np.zeros((samples, 3), dtype=np.float32),
        load=np.zeros(samples, dtype=np.int64),
        in_bed=np.zeros(samples, dtype=np.int64),
        rewards=np.zeros(samples, dtype=np.float32),
        bucket_mass_kg=np.zeros(samples, dtype=np.float32),
        delivered_mass_kg=np.zeros(samples, dtype=np.float32),
        bucket_reaction_force_n=np.zeros(samples, dtype=np.float32),
        pressure_proxy_bar=np.zeros((samples, 3), dtype=np.float32),
        imu_lin_acc_b=np.zeros((samples, 3), dtype=np.float32),
        imu_ang_vel_b=np.zeros((samples, 3), dtype=np.float32),
        joint_effort_nm=np.zeros((samples, 4), dtype=np.float32),
        meta={"success": 1},
    )


def test_rollout_recorder_stacks_shared_batch_schema():
    class State:
        bucket_pos = np.zeros(3, dtype=np.float32)
        load = 1
        in_bed = 0
        collision_steps = 0

    class Data:
        joint_pos = torch.zeros((1, 4))

    class Robot:
        data = Data()

    class Environment:
        _cmd_target = torch.zeros((1, 4))
        _robot = Robot()
        _joint_idx = torch.arange(4)
        states = [State()]

    observations = {"policy": torch.zeros((1, OBS_DIM))}
    recorder = RolloutRecorder(observations)
    recorder.append(observations, torch.zeros(1), torch.zeros((1, 4)), Environment())
    rollout = recorder.stack()
    assert rollout.observations.shape == (2, 1, OBS_DIM)
    assert rollout.actions.shape == (1, 1, 4)
    assert rollout.bucket_positions.shape == (1, 1, 3)
    assert rollout.pressure_proxies_bar.shape == (1, 1, 3)
    assert rollout.joint_efforts_nm.shape == (1, 1, 4)


def test_writer_commits_valid_dataset_atomically(tmp_path):
    path = tmp_path / "dataset.hdf5"
    with DemoWriter(path, env_name="test") as writer:
        writer.add_demo(make_record(), filters=["train", "successful"])
    with h5py.File(path, "r") as hdf5_file:
        assert hdf5_file["data"].attrs["total"] == 3
        assert hdf5_file["data/demo_0/actions"].shape == (3, 4)
        assert hdf5_file["data/demo_0/pressure_proxy_bar"].shape == (3, 3)
        assert hdf5_file["data/demo_0/joint_effort_nm"].shape == (3, 4)
        assert hdf5_file["data"].attrs["observation_schema_version"] == OBS_SCHEMA_VERSION
        assert hdf5_file["data"].attrs["observation_dim"] == OBS_DIM
        assert len(hdf5_file["mask/train"]) == 1


def test_observation_names_match_schema_dimension():
    assert len(OBS_NAMES) == OBS_DIM


def test_legacy_action_ablation_is_labeled_separately(tmp_path):
    path = tmp_path / "legacy_action_dataset.hdf5"
    with DemoWriter(path, env_name="test", env_kwargs={"action_mode": "legacy_delta"}) as writer:
        writer.add_demo(make_record())
    with h5py.File(path, "r") as hdf5_file:
        assert hdf5_file["data"].attrs["action_schema_version"] == LEGACY_ACTION_SCHEMA_VERSION


def test_nonfinite_optional_telemetry_is_rejected(tmp_path):
    record = make_record()
    record.bucket_mass_kg[1] = np.nan
    with pytest.raises(ValueError, match="bucket_mass_kg contains NaN"):
        with DemoWriter(tmp_path / "dataset.hdf5", env_name="test") as writer:
            writer.add_demo(record)


def test_failure_preserves_existing_destination(tmp_path):
    path = tmp_path / "dataset.hdf5"
    sentinel = b"existing dataset"
    path.write_bytes(sentinel)
    bad_record = make_record()
    bad_record.actions = np.zeros((3, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="actions must have shape"):
        with DemoWriter(path, env_name="test") as writer:
            writer.add_demo(bad_record)
    assert path.read_bytes() == sentinel
