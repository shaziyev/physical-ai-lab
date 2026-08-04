from __future__ import annotations

import math

import numpy as np
import pytest

from models.mathscavator9000.student_bc_transformer.contracts import (
    POLICY_HZ,
    STUDENT_PROPRIO_DIM,
    STUDENT_PROPRIO_INDICES,
    episode_length_s,
    sensor_contract,
    student_proprio_from_teacher_obs,
)
from models.mathscavator9000.student_bc_transformer.randomization import (
    geometry_randomization_contract,
    sample_teacher_scene,
)


def test_student_proprio_selector_is_exact_and_deployable() -> None:
    source = np.arange(50, dtype=np.float32)
    result = student_proprio_from_teacher_obs(source)
    assert result.shape == (STUDENT_PROPRIO_DIM,)
    assert np.array_equal(result, source[list(STUDENT_PROPRIO_INDICES)])
    assert max(STUDENT_PROPRIO_INDICES) < 45
    contract = sensor_contract(rgb_width=12, rgb_height=8)
    assert contract["rgb_streams"] == {
        "rgb": "front_rgbd_camera",
        "rgb_left": "cab_left_rgb_camera",
        "rgb_right": "cab_right_rgb_camera",
    }


def test_geometry_contract_matches_teacher_without_bed_or_pile_variance() -> None:
    contract = geometry_randomization_contract()
    assert contract["ramp_elevation_range_m"] == 0.25
    assert contract["reset_joint_noise"] == 0.0
    assert contract["bed_elevation_randomization"] is False
    assert contract["pile_shape_randomization"] is False
    assert contract["pile_location_randomization"] is False
    assert contract["pile_amount_randomization"] is False
    rng = np.random.default_rng(7)
    assert sample_teacher_scene(rng, 0).truck_side == "left"
    assert sample_teacher_scene(rng, 1).truck_side == "right"


@pytest.mark.parametrize("horizon_s", (0.9, 5.0, 25.0))
def test_rollout_horizon_never_reaches_the_environment_timeout(horizon_s: float) -> None:
    recorded_steps = max(1, int(round(horizon_s * POLICY_HZ)))
    timeout_step = math.ceil(episode_length_s(horizon_s) * POLICY_HZ) - 1
    assert timeout_step > recorded_steps


@pytest.mark.parametrize("invalid", (0.0, -1.0, float("nan")))
def test_rollout_horizon_rejects_invalid_values(invalid: float) -> None:
    with pytest.raises(ValueError):
        episode_length_s(invalid)
