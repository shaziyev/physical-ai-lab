"""Dependency-light rollout metrics for excavator policy evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from data_pipeline.mathscavator9000.contracts.subtasks import infer_cycle_phases
from data_pipeline.mathscavator9000.contracts.success_metrics import (
    MIN_SUCCESS_DELIVERED_MASS_KG,
    SUCCESS_METRIC_NAME,
    SUCCESS_METRIC_SCHEMA_VERSION,
    TARGET_SUCCESS_DELIVERED_MASS_KG,
    delivery_mass_statistics,
    meets_delivery_mass,
    validate_mass_threshold,
)
from data_pipeline.mathscavator9000.teleop.teleop_quality import retention_metrics

ACTION_NAMES = ("swing", "boom", "stick", "bucket")
ACTION_REVERSAL_DEADBAND = 0.02
POLICY_DT_S = 0.1
MIN_RETURN_STEPS = 10
MIN_RETURN_SWING_PROGRESS = 0.50
SPILLAGE_RATIO_EPS = 1.0e-12


def _mean_abs_delta(values: np.ndarray) -> float | None:
    if values.size < 2:
        return None
    return float(np.mean(np.abs(np.diff(values))))


def _sign_reversal_rate(values: np.ndarray, deadband: float = ACTION_REVERSAL_DEADBAND) -> float | None:
    """Fraction of active adjacent commands that reverse direction."""

    if values.size < 2:
        return None
    previous = values[:-1]
    current = values[1:]
    active = (np.abs(previous) > float(deadband)) & (np.abs(current) > float(deadband))
    if not np.any(active):
        return 0.0
    return float(np.mean((previous[active] * current[active]) < 0.0))


def _rms_derivative(values: np.ndarray, dt_s: float, order: int) -> float | None:
    result = np.asarray(values, dtype=np.float64)
    for _ in range(int(order)):
        if result.size < 2:
            return None
        result = np.diff(result) / float(dt_s)
    return float(np.sqrt(np.mean(np.square(result))))


def _wrapped_angle_delta(end: float, start: float) -> float:
    return float(np.arctan2(np.sin(end - start), np.cos(end - start)))


def episode_summary(
    samples: Sequence[Mapping[str, float]],
    *,
    partial_success_mass_kg: float = MIN_SUCCESS_DELIVERED_MASS_KG,
    success_mass_kg: float = TARGET_SUCCESS_DELIVERED_MASS_KG,
    max_spillage_ratio: float | None = None,
) -> dict[str, Any]:
    """Summarize one rollout using final retained mass for success."""

    partial_threshold = validate_mass_threshold("partial_success_mass_kg", partial_success_mass_kg)
    target_threshold = validate_mass_threshold("success_mass_kg", success_mass_kg)
    if partial_threshold > target_threshold:
        raise ValueError("partial_success_mass_kg cannot exceed success_mass_kg")
    if max_spillage_ratio is not None and not 0.0 <= float(max_spillage_ratio) <= 1.0:
        raise ValueError("max_spillage_ratio must lie in [0, 1]")

    mass_stats = delivery_mass_statistics(float(sample["delivered_mass_kg"]) for sample in samples)
    final_delivered = mass_stats["final_delivered_mass_kg"]
    peak_bucket_load = max(
        (max(float(sample.get("bucket_mass_kg", 0.0)), 0.0) for sample in samples),
        default=0.0,
    )
    peak_bed_count = int(max((float(sample["in_bed"]) for sample in samples), default=0.0))
    final_bed_count = int(float(samples[-1]["in_bed"])) if samples else 0
    clearances = [float(sample["clearance"]) for sample in samples if bool(sample["dump_event"])]
    dump_z = [float(sample["bucket_z"]) for sample in samples if bool(sample["dump_event"])]
    result = {
        "partial_success": meets_delivery_mass(final_delivered, partial_threshold),
        "success": meets_delivery_mass(final_delivered, target_threshold),
        "partial_success_mass_kg": partial_threshold,
        "success_mass_kg": target_threshold,
        **mass_stats,
        # Diagnostic only: the transient load while the bucket is still in the
        # pile. Never the spill denominator -- see teleop_quality docstring.
        "peak_bucket_load_kg": peak_bucket_load,
        # Filled in below from the carry reference. Left unset when the rollout
        # lacks the signals needed to locate carry, so that a missing phase
        # signal reads as "not measured" instead of silently switching metric.
        "bucket_load_reference_kg": None,
        "load_reference_source": None,
        "retained_bed_mass_kg": None,
        "spill_mass_kg": None,
        "retention_ratio": None,
        "spillage_ratio": None,
        # Counts remain useful diagnostics, but never determine success.
        "peak_bed_count": peak_bed_count,
        "final_bed_count": final_bed_count,
        "collision_steps": int(max((float(sample["collision_steps"]) for sample in samples), default=0.0)),
        "dump_events": len(clearances),
        "mean_dump_z": float(np.mean(dump_z)) if dump_z else None,
        "mean_clearance": float(np.mean(clearances)) if clearances else None,
        "min_clearance": float(np.min(clearances)) if clearances else None,
    }
    if samples and all(f"action_{name}" in samples[0] for name in ACTION_NAMES):
        actions = {
            name: np.asarray([float(sample[f"action_{name}"]) for sample in samples], dtype=np.float64)
            for name in ACTION_NAMES
        }
        result["mean_abs_action_delta"] = {
            name: _mean_abs_delta(values) for name, values in actions.items()
        }
        result["action_sign_reversal_rate"] = {
            name: _sign_reversal_rate(values) for name, values in actions.items()
        }
    if samples and "raw_action_boom" in samples[0]:
        raw_boom = np.asarray([float(sample["raw_action_boom"]) for sample in samples], dtype=np.float64)
        applied_boom = np.asarray([float(sample["action_boom"]) for sample in samples], dtype=np.float64)
        result["raw_boom_mean_abs_delta"] = _mean_abs_delta(raw_boom)
        result["raw_boom_sign_reversal_rate"] = _sign_reversal_rate(raw_boom)
        result["mean_abs_boom_smoothing_correction"] = float(np.mean(np.abs(raw_boom - applied_boom)))
    if samples and "joint_vel_boom" in samples[0]:
        boom_velocity = np.asarray(
            [float(sample["joint_vel_boom"]) for sample in samples],
            dtype=np.float64,
        )
        result["boom_joint_accel_rms_rad_s2"] = _rms_derivative(
            boom_velocity,
            POLICY_DT_S,
            order=1,
        )
        result["boom_joint_jerk_rms_rad_s3"] = _rms_derivative(
            boom_velocity,
            POLICY_DT_S,
            order=2,
        )
    return_keys = {
        "load",
        "in_bed",
        "bucket_mass_kg",
        "joint_pos_swing",
        "joint_pos_bucket",
    }
    if samples and return_keys.issubset(samples[0]):
        load = np.asarray([float(sample["load"]) for sample in samples], dtype=np.float32)
        in_bed = np.asarray([float(sample["in_bed"]) for sample in samples], dtype=np.float32)
        bucket_mass = np.asarray(
            [float(sample["bucket_mass_kg"]) for sample in samples],
            dtype=np.float32,
        )
        swing = np.asarray(
            [float(sample["joint_pos_swing"]) for sample in samples],
            dtype=np.float32,
        )
        bucket = np.asarray(
            [float(sample["joint_pos_bucket"]) for sample in samples],
            dtype=np.float32,
        )
        phases, boundaries = infer_cycle_phases(
            load,
            in_bed,
            bucket_mass,
            swing,
            bucket,
        )
        carry_retention = retention_metrics(
            [
                {
                    "phase": phase,
                    "bucket_mass_kg": float(sample["bucket_mass_kg"]),
                    "delivered_mass_kg": float(sample["delivered_mass_kg"]),
                }
                for phase, sample in zip(phases, samples, strict=True)
            ]
        )
        carry_reference = float(carry_retention["bucket_load_reference_kg"])
        retained_bed_mass = float(carry_retention["retained_bed_mass_kg"])
        result.update(
            {
                # The step the denominator was read at, which may sit after the
                # phase boundary if breakout shedding was still in progress.
                "carry_start_step": int(carry_retention["carry_start_step"]),
                "phase_carry_start_step": int(boundaries["carry_start"]),
                "bucket_load_reference_kg": carry_reference,
                "load_reference_source": str(carry_retention["load_reference_source"]),
                "retained_bed_mass_kg": retained_bed_mass,
                "spill_mass_kg": max(carry_reference - retained_bed_mass, 0.0),
                "retention_ratio": float(carry_retention["retention_ratio"]),
                "spillage_ratio": float(carry_retention["spillage_ratio"]),
            }
        )
        return_steps = int(sum(phase == "RETURN" for phase in phases))
        dump_end = int(boundaries["dump_end"])
        outbound_swing = abs(
            _wrapped_angle_delta(float(swing[dump_end]), float(swing[0]))
        )
        remaining_swing = abs(
            _wrapped_angle_delta(float(swing[-1]), float(swing[0]))
        )
        progress = (
            float(np.clip((outbound_swing - remaining_swing) / outbound_swing, 0.0, 1.0))
            if outbound_swing > 0.05
            else 0.0
        )
        result.update(
            {
                "return_steps": return_steps,
                "return_swing_progress": progress,
                "return_completed": bool(
                    return_steps >= MIN_RETURN_STEPS
                    and progress >= MIN_RETURN_SWING_PROGRESS
                ),
                "min_return_steps": MIN_RETURN_STEPS,
                "min_return_swing_progress": MIN_RETURN_SWING_PROGRESS,
            }
        )
    if max_spillage_ratio is not None:
        result["mass_success"] = bool(result["success"])
        result["max_spillage_ratio"] = float(max_spillage_ratio)
        result["spillage_success"] = bool(
            result["spillage_ratio"] is not None
            and float(result["spillage_ratio"]) + SPILLAGE_RATIO_EPS
            < float(max_spillage_ratio)
        )
        result["success"] = bool(
            result["mass_success"] and result["spillage_success"]
        )
    if "return_completed" in result:
        result["cycle_success"] = bool(
            result["success"]
            and result["return_completed"]
            and result["collision_steps"] == 0
        )
    return result


def aggregate(
    checkpoint: str,
    transformer: bool,
    context: int,
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate mass-based episode results for one checkpoint."""

    def mean(key: str) -> float:
        return float(np.mean([float(episode[key]) for episode in episodes]))

    clearances = [float(episode["mean_clearance"]) for episode in episodes if episode["mean_clearance"] is not None]
    min_clearances = [float(episode["min_clearance"]) for episode in episodes if episode["min_clearance"] is not None]
    dump_z = [float(episode["mean_dump_z"]) for episode in episodes if episode["mean_dump_z"] is not None]
    spillage = [
        float(episode["spillage_ratio"])
        for episode in episodes
        if episode.get("spillage_ratio") is not None
    ]

    def optional_mean(key: str) -> float | None:
        values = [
            float(episode[key])
            for episode in episodes
            if episode.get(key) is not None
        ]
        return float(np.mean(values)) if values else None

    action_delta: dict[str, float | None] = {}
    reversal_rate: dict[str, float | None] = {}
    for name in ACTION_NAMES:
        deltas = [
            float(episode["mean_abs_action_delta"][name])
            for episode in episodes
            if episode.get("mean_abs_action_delta", {}).get(name) is not None
        ]
        reversals = [
            float(episode["action_sign_reversal_rate"][name])
            for episode in episodes
            if episode.get("action_sign_reversal_rate", {}).get(name) is not None
        ]
        action_delta[name] = float(np.mean(deltas)) if deltas else None
        reversal_rate[name] = float(np.mean(reversals)) if reversals else None

    by_side: dict[str, dict[str, float | int]] = {}
    sides = sorted({str(episode["truck_side"]) for episode in episodes if episode.get("truck_side")})
    for side in sides:
        side_episodes = [episode for episode in episodes if episode.get("truck_side") == side]
        by_side[side] = {
            "num_episodes": len(side_episodes),
            "partial_success_rate": float(
                np.mean([float(episode["partial_success"]) for episode in side_episodes])
            ),
            "success_rate": float(np.mean([float(episode["success"]) for episode in side_episodes])),
            "mean_final_delivered_mass_kg": float(
                np.mean([float(episode["final_delivered_mass_kg"]) for episode in side_episodes])
            ),
            "mean_collision_steps": float(
                np.mean([float(episode["collision_steps"]) for episode in side_episodes])
            ),
            "return_completion_rate": float(
                np.mean(
                    [
                        float(episode.get("return_completed", False))
                        for episode in side_episodes
                    ]
                )
            ),
            "cycle_success_rate": float(
                np.mean(
                    [
                        float(episode.get("cycle_success", False))
                        for episode in side_episodes
                    ]
                )
            ),
        }
    return {
        "evaluation_schema_version": SUCCESS_METRIC_SCHEMA_VERSION,
        "success_metric": SUCCESS_METRIC_NAME,
        "checkpoint": str(checkpoint),
        "transformer": bool(transformer),
        "context_length": int(context),
        "episodes": list(episodes),
        "num_episodes": len(episodes),
        "partial_success_rate": mean("partial_success"),
        "success_rate": mean("success"),
        "partial_success_mass_kg": mean("partial_success_mass_kg"),
        "success_mass_kg": mean("success_mass_kg"),
        "mean_peak_delivered_mass_kg": mean("peak_delivered_mass_kg"),
        "mean_final_delivered_mass_kg": mean("final_delivered_mass_kg"),
        "mean_spillage_ratio": float(np.mean(spillage)) if spillage else None,
        "mean_peak_bed_count": mean("peak_bed_count"),
        "mean_final_bed_count": mean("final_bed_count"),
        "mean_collision_steps": mean("collision_steps"),
        "dump_events": int(sum(int(episode["dump_events"]) for episode in episodes)),
        "mean_dump_z": float(np.mean(dump_z)) if dump_z else None,
        "mean_clearance": float(np.mean(clearances)) if clearances else None,
        "min_clearance": float(np.min(min_clearances)) if min_clearances else None,
        "mean_abs_action_delta": action_delta,
        "mean_action_sign_reversal_rate": reversal_rate,
        "raw_boom_mean_abs_delta": optional_mean("raw_boom_mean_abs_delta"),
        "raw_boom_sign_reversal_rate": optional_mean("raw_boom_sign_reversal_rate"),
        "mean_abs_boom_smoothing_correction": optional_mean(
            "mean_abs_boom_smoothing_correction"
        ),
        "boom_joint_accel_rms_rad_s2": optional_mean("boom_joint_accel_rms_rad_s2"),
        "boom_joint_jerk_rms_rad_s3": optional_mean("boom_joint_jerk_rms_rad_s3"),
        "return_completion_rate": optional_mean("return_completed"),
        "cycle_success_rate": optional_mean("cycle_success"),
        "mean_return_steps": optional_mean("return_steps"),
        "mean_return_swing_progress": optional_mean("return_swing_progress"),
        "by_truck_side": by_side,
    }
