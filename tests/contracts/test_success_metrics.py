from __future__ import annotations

import math

import numpy as np

from data_pipeline.mathscavator9000.contracts.success_metrics import (
    MIN_SUCCESS_DELIVERED_MASS_KG,
    TARGET_SUCCESS_DELIVERED_MASS_KG,
    cycle_completion_statistics,
    delivery_mass_statistics,
    meets_delivery_mass,
)
from models.mathscavator9000.teacher_bc_transformer.eval_metrics import aggregate, episode_summary


def sample(*, bed_count: int, delivered_kg: float, collision_steps: int = 0) -> dict[str, float]:
    return {
        "in_bed": float(bed_count),
        "delivered_mass_kg": float(delivered_kg),
        "bucket_z": 5.0,
        "clearance": 0.5,
        "collision_steps": float(collision_steps),
        "dump_event": 1.0,
    }


def test_three_pebbles_do_not_score_as_success() -> None:
    summary = episode_summary([sample(bed_count=3, delivered_kg=15.0)])
    assert not summary["partial_success"]
    assert not summary["success"]
    assert summary["peak_bed_count"] == 3


def test_one_boulder_can_score_target_success() -> None:
    summary = episode_summary([sample(bed_count=1, delivered_kg=1_250.0)])
    assert summary["partial_success"]
    assert summary["success"]
    assert summary["final_delivered_mass_kg"] == 1_250.0


def test_success_uses_final_retained_mass_not_transient_peak() -> None:
    summary = episode_summary(
        [
            sample(bed_count=1, delivered_kg=1_250.0),
            sample(bed_count=1, delivered_kg=400.0),
        ]
    )
    assert summary["peak_delivered_mass_kg"] == 1_250.0
    assert summary["final_delivered_mass_kg"] == 400.0
    assert not summary["partial_success"]
    assert not summary["success"]


def test_shared_mass_helpers_and_aggregate() -> None:
    assert MIN_SUCCESS_DELIVERED_MASS_KG == 500.0
    assert TARGET_SUCCESS_DELIVERED_MASS_KG == 1_000.0
    stats = delivery_mass_statistics([0.0, 700.0, 650.0])
    assert stats == {"peak_delivered_mass_kg": 700.0, "final_delivered_mass_kg": 650.0}
    assert meets_delivery_mass(650.0, MIN_SUCCESS_DELIVERED_MASS_KG)
    assert not meets_delivery_mass(650.0, TARGET_SUCCESS_DELIVERED_MASS_KG)

    first = episode_summary([sample(bed_count=10, delivered_kg=650.0)])
    second = episode_summary([sample(bed_count=1, delivered_kg=1_250.0)])
    result = aggregate("checkpoint.pth", True, 10, [first, second])
    assert result["partial_success_rate"] == 1.0
    assert result["success_rate"] == 0.5
    assert result["mean_final_delivered_mass_kg"] == 950.0


def test_cycle_completion_scales_return_duration_to_teleop_rate() -> None:
    phases = ["dig"] * 10 + ["carry"] * 10 + ["dump"] * 10 + ["return"] * 60
    swing = (
        [0.0] * 10
        + list(np.linspace(0.0, -1.5, 10))
        + list(np.linspace(-1.5, -2.0, 10))
        + list(np.linspace(-2.0, -0.5, 60))
    )

    result = cycle_completion_statistics(phases, swing, sample_dt_s=1.0 / 60.0)

    assert result["phase_runs"] == ["dig", "carry", "dump", "return"]
    assert result["phase_order_valid"]
    assert result["return_steps"] == 60
    assert result["min_return_steps"] == 60
    assert math.isclose(result["return_duration_s"], 1.0)
    assert result["return_swing_progress"] >= 0.70
    assert result["return_completed"]


def test_cycle_completion_rejects_bad_order_and_short_or_stalled_return() -> None:
    bad_order = cycle_completion_statistics(
        ["dig", "dump", "carry"] + ["return"] * 60,
        [0.0, -2.0, -2.0] + list(np.linspace(-2.0, -0.5, 60)),
        sample_dt_s=1.0 / 60.0,
    )
    assert not bad_order["phase_order_valid"]

    short_return = cycle_completion_statistics(
        ["dig", "carry", "dump"] + ["return"] * 59,
        [0.0, -1.0, -2.0] + list(np.linspace(-2.0, -0.5, 59)),
        sample_dt_s=1.0 / 60.0,
    )
    assert short_return["phase_order_valid"]
    assert not short_return["return_completed"]

    stalled_return = cycle_completion_statistics(
        ["dig", "carry", "dump"] + ["return"] * 60,
        [0.0, -1.0, -2.0] + [-2.0] * 60,
        sample_dt_s=1.0 / 60.0,
    )
    assert stalled_return["phase_order_valid"]
    assert stalled_return["return_steps"] == stalled_return["min_return_steps"]
    assert stalled_return["return_swing_progress"] == 0.0
    assert not stalled_return["return_completed"]


def test_action_and_boom_motion_smoothness_metrics() -> None:
    commands = [0.5, 0.4, -0.3, -0.2]
    samples = []
    for index, command in enumerate(commands):
        item = sample(bed_count=0, delivered_kg=0.0)
        item.update(
            {
                "action_swing": 0.0,
                "action_boom": command,
                "action_stick": 0.1,
                "action_bucket": -0.1,
                "raw_action_boom": command + 0.1,
                "joint_vel_boom": 0.1 * index,
            }
        )
        samples.append(item)

    summary = episode_summary(samples)
    assert math.isclose(summary["mean_abs_action_delta"]["boom"], (0.1 + 0.7 + 0.1) / 3.0)
    assert math.isclose(summary["action_sign_reversal_rate"]["boom"], 1.0 / 3.0)
    assert math.isclose(summary["mean_abs_boom_smoothing_correction"], 0.1)
    assert math.isclose(summary["boom_joint_accel_rms_rad_s2"], 1.0)
    assert math.isclose(summary["boom_joint_jerk_rms_rad_s3"], 0.0, abs_tol=1.0e-12)

    result = aggregate("checkpoint.pth", True, 10, [summary])
    assert result["mean_abs_action_delta"]["boom"] == summary["mean_abs_action_delta"]["boom"]
    assert result["mean_action_sign_reversal_rate"]["boom"] == summary["action_sign_reversal_rate"]["boom"]


def test_return_requires_post_dump_steps_and_swing_back_toward_pit() -> None:
    samples = []
    swing = list(np.linspace(0.0, -2.0, 13)) + list(np.linspace(-1.875, -0.5, 10))
    for index, angle in enumerate(swing):
        item = sample(
            bed_count=0 if index < 10 else 1,
            delivered_kg=0.0 if index < 10 else 700.0,
        )
        item.update(
            {
                "load": 1.0,
                "bucket_mass_kg": 100.0 if index < 10 else 0.0,
                "joint_pos_swing": float(angle),
                "joint_pos_bucket": 0.0,
            }
        )
        samples.append(item)

    summary = episode_summary(samples)
    assert summary["return_steps"] == 10
    assert summary["return_swing_progress"] >= 0.70
    assert summary["return_completed"]
    assert not summary["cycle_success"]


def test_spillage_uses_carry_transition_load_not_digging_peak() -> None:
    samples = []
    swing = [0.0, 0.0, 0.0, 0.10, 0.20, 0.30, 0.40, 0.30, 0.20, 0.10]
    bucket_mass = [100.0, 150.0, 120.0, 100.0, 98.0, 95.0, 0.0, 0.0, 0.0, 0.0]
    delivered = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 90.0, 90.0, 90.0, 90.0]
    for index in range(len(swing)):
        item = sample(
            bed_count=0 if index < 6 else 1,
            delivered_kg=delivered[index],
        )
        item.update(
            {
                "load": 1.0,
                "bucket_mass_kg": bucket_mass[index],
                "joint_pos_swing": swing[index],
                "joint_pos_bucket": 0.0,
            }
        )
        samples.append(item)

    summary = episode_summary(
        samples,
        partial_success_mass_kg=50.0,
        success_mass_kg=70.0,
        max_spillage_ratio=0.20,
    )
    assert summary["peak_bucket_load_kg"] == 150.0
    assert summary["bucket_load_reference_kg"] == 100.0
    assert summary["load_reference_source"] == "carry_start"
    assert summary["retained_bed_mass_kg"] == 80.0
    assert summary["spill_mass_kg"] == 20.0
    assert math.isclose(summary["spillage_ratio"], 0.2)
    assert not summary["spillage_success"]


def test_vla_strict_contract_combines_mass_spillage_return_and_contact() -> None:
    samples = []
    swing = list(np.linspace(0.0, -2.0, 13)) + list(np.linspace(-1.875, -0.5, 10))
    for index, angle in enumerate(swing):
        item = sample(
            bed_count=0 if index < 10 else 1,
            delivered_kg=0.0 if index < 10 else 81.0,
        )
        item.update(
            {
                "load": 1.0,
                "bucket_mass_kg": 100.0 if index < 10 else 0.0,
                "joint_pos_swing": float(angle),
                "joint_pos_bucket": 0.0,
            }
        )
        samples.append(item)

    summary = episode_summary(
        samples,
        partial_success_mass_kg=50.0,
        success_mass_kg=70.0,
        max_spillage_ratio=0.20,
    )
    assert summary["mass_success"]
    assert summary["spillage_ratio"] < 0.20
    assert summary["spillage_success"]
    assert summary["return_completed"]
    assert summary["success"]
    assert summary["cycle_success"]

    samples[-1]["collision_steps"] = 1.0
    contact_summary = episode_summary(
        samples,
        partial_success_mass_kg=50.0,
        success_mass_kg=70.0,
        max_spillage_ratio=0.20,
    )
    assert contact_summary["success"]
    assert not contact_summary["cycle_success"]
