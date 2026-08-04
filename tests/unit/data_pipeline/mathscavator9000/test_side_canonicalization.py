from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from data_pipeline.mathscavator9000.transforms.canonicalize_side_dataset import canonicalize_dataset
from robots.mathscavator9000.constants import ACTION_SCHEMA_VERSION, OBS_DIM, OBS_SCHEMA_VERSION
from robots.mathscavator9000.side_canonicalization import (
    ACTION_SIGN_FLIP_INDICES,
    CANONICAL_TRUCK_SIDE,
    IMU_ANGULAR_VELOCITY_SIGN_FLIP_INDICES,
    OBSERVATION_SIGN_FLIP_INDICES,
    canonicalization_metadata,
    canonicalize_actions,
    canonicalize_observations,
    physicalize_actions,
    reflect_observations,
    validate_canonicalization_metadata,
)


def test_observation_reflection_flips_only_declared_channels():
    obs = np.arange(1, OBS_DIM + 1, dtype=np.float32)
    reflected = reflect_observations(obs)
    expected = obs.copy()
    expected[list(OBSERVATION_SIGN_FLIP_INDICES)] *= -1
    np.testing.assert_array_equal(reflected, expected)
    np.testing.assert_array_equal(reflect_observations(reflected), obs)


def test_right_actions_round_trip_and_left_actions_pass_through():
    actions = np.asarray([[0.75, -0.25, 0.5, -1.0]], dtype=np.float32)
    canonical = canonicalize_actions(actions, "right")
    expected = actions.copy()
    expected[:, list(ACTION_SIGN_FLIP_INDICES)] *= -1
    np.testing.assert_array_equal(canonical, expected)
    np.testing.assert_array_equal(physicalize_actions(canonical, "right"), actions)
    np.testing.assert_array_equal(canonicalize_actions(actions, "left"), actions)


def test_contract_is_versioned_and_validated():
    metadata = canonicalization_metadata()
    assert validate_canonicalization_metadata(metadata) == CANONICAL_TRUCK_SIDE
    assert IMU_ANGULAR_VELOCITY_SIGN_FLIP_INDICES == (1, 2)
    invalid = dict(metadata)
    invalid["side_canonicalization_version"] = 999
    with pytest.raises(ValueError):
        validate_canonicalization_metadata(invalid)


def test_atomic_dataset_conversion_canonicalizes_only_right_arrays(tmp_path):
    source = tmp_path / "source.hdf5"
    output = tmp_path / "canonical.hdf5"
    source_arrays: dict[str, dict[str, np.ndarray]] = {}
    with h5py.File(source, "w") as hdf5_file:
        data = hdf5_file.create_group("data")
        data.attrs["observation_schema_version"] = OBS_SCHEMA_VERSION
        data.attrs["action_schema_version"] = ACTION_SCHEMA_VERSION
        data.attrs["env_args"] = json.dumps(
            {
                "env_name": "Excavator-Task",
                "type": 1,
                "env_kwargs": {
                    "observation_schema_version": OBS_SCHEMA_VERSION,
                    "action_schema_version": ACTION_SCHEMA_VERSION,
                },
            }
        )
        for index, side in enumerate(("left", "right")):
            group = data.create_group(f"demo_{index}")
            group.attrs["truck_side"] = side
            obs = np.arange(2 * OBS_DIM, dtype=np.float32).reshape(2, OBS_DIM) + 1.0 + index
            actions = np.asarray(
                [[0.2 + index, -0.3, 0.4, -0.5], [-0.6, 0.7, -0.8, 0.9]],
                dtype=np.float32,
            )
            joint = np.asarray(
                [[0.1, 0.2, 0.3, 0.4], [-0.5, 0.6, 0.7, 0.8]],
                dtype=np.float32,
            )
            bucket = np.asarray(
                [[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0]],
                dtype=np.float32,
            )
            imu_lin = np.asarray(
                [[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]],
                dtype=np.float32,
            )
            imu_ang = imu_lin.copy()
            group.create_dataset("obs/flat", data=obs)
            group.create_dataset("next_obs/flat", data=obs + 0.5)
            group.create_dataset("actions", data=actions)
            group.create_dataset("actions_raw_v3", data=actions * 0.5)
            group.create_dataset("joint_target", data=joint)
            group.create_dataset("joint_pos", data=joint)
            group.create_dataset("bucket_pos", data=bucket)
            group.create_dataset("imu_lin_acc_b", data=imu_lin)
            group.create_dataset("imu_ang_vel_b", data=imu_ang)
            group.create_dataset("joint_effort_nm", data=joint * 10.0)
            source_arrays[side] = {
                "obs": obs,
                "actions": actions,
                "joint": joint,
                "bucket": bucket,
                "imu_lin": imu_lin,
                "imu_ang": imu_ang,
            }

    result = canonicalize_dataset(source, output)
    assert result["episodes"] == 2
    assert result["reflected_episodes"] == 1
    with h5py.File(source, "r") as source_file:
        np.testing.assert_array_equal(
            source_file["data/demo_1/obs/flat"][:],
            source_arrays["right"]["obs"],
        )
    with h5py.File(output, "r") as output_file:
        data = output_file["data"]
        assert validate_canonicalization_metadata(dict(data.attrs)) == "left"
        env_args = json.loads(data.attrs["env_args"])
        assert validate_canonicalization_metadata(env_args["env_kwargs"]) == "left"
        np.testing.assert_array_equal(
            data["demo_0/obs/flat"][:],
            source_arrays["left"]["obs"],
        )
        np.testing.assert_array_equal(
            data["demo_1/obs/flat"][:],
            canonicalize_observations(source_arrays["right"]["obs"], "right"),
        )
        np.testing.assert_array_equal(
            data["demo_1/actions"][:],
            canonicalize_actions(source_arrays["right"]["actions"], "right"),
        )
        np.testing.assert_array_equal(
            data["demo_1/imu_lin_acc_b"][:, 0],
            -source_arrays["right"]["imu_lin"][:, 0],
        )
        np.testing.assert_array_equal(
            data["demo_1/imu_ang_vel_b"][:, 1:3],
            -source_arrays["right"]["imu_ang"][:, 1:3],
        )
        assert data["demo_1"].attrs["physical_truck_side"] == "right"
        assert data["demo_1"].attrs["side_reflected_to_canonical"]
