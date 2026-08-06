"""Shared mass-based success thresholds for excavation datasets and evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable

# The stock bucket's rated 2.0 m^3 volume at 2,500 kg/m^3 is a 5,000 kg
# nominal payload. Minimum success is deliberately attainable by every
# currently accepted expert demonstration; target success remains a useful
# discriminator between checkpoints.
MIN_SUCCESS_DELIVERED_MASS_KG = 500.0
TARGET_SUCCESS_DELIVERED_MASS_KG = 1_000.0
SUCCESS_METRIC_SCHEMA_VERSION = 2
SUCCESS_METRIC_NAME = "final_retained_bed_mass_kg"
EXPECTED_CYCLE_PHASE_RUNS = ("dig", "carry", "dump", "return")
POLICY_DT_S = 0.1
MIN_RETURN_STEPS = 10
MIN_RETURN_DURATION_S = POLICY_DT_S * MIN_RETURN_STEPS
MIN_RETURN_SWING_PROGRESS = 0.50
MIN_OUTBOUND_SWING_RAD = 0.05


def validate_mass_threshold(name: str, value: float) -> float:
    """Return one finite, positive delivered-mass threshold."""

    threshold = float(value)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value!r}")
    return threshold


def delivery_mass_statistics(values: Iterable[float]) -> dict[str, float]:
    """Summarize material retained in the bed over one rollout."""

    masses = [float(value) for value in values]
    if not masses:
        return {"peak_delivered_mass_kg": 0.0, "final_delivered_mass_kg": 0.0}
    if not all(math.isfinite(value) for value in masses):
        raise ValueError("delivered-mass samples must all be finite")
    masses = [max(value, 0.0) for value in masses]
    return {
        "peak_delivered_mass_kg": max(masses),
        "final_delivered_mass_kg": masses[-1],
    }


def meets_delivery_mass(final_delivered_mass_kg: float, threshold_kg: float) -> bool:
    """Whether final retained bed mass reaches a physical success threshold."""

    threshold = validate_mass_threshold("threshold_kg", threshold_kg)
    delivered = float(final_delivered_mass_kg)
    return bool(math.isfinite(delivered) and delivered >= threshold)


def _phase_runs(phases: Iterable[str]) -> list[str]:
    runs: list[str] = []
    for value in phases:
        phase = str(value).strip().lower()
        if not runs or runs[-1] != phase:
            runs.append(phase)
    return runs


def _wrapped_angle_delta(end: float, start: float) -> float:
    return math.atan2(math.sin(end - start), math.cos(end - start))


def cycle_completion_statistics(
    phases: Iterable[str],
    swing_angles_rad: Iterable[float],
    *,
    sample_dt_s: float,
) -> dict[str, object]:
    """Check ordered phase annotations and physical RETURN completion.

    The policy contract requires ten RETURN steps at 10 Hz and at least 50%
    progress from the dump heading back toward the initial dig heading. A
    higher-rate trace, such as 60 Hz teleoperation, uses the equivalent
    one-second duration rather than accepting only ten high-rate samples.
    """

    dt = float(sample_dt_s)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"sample_dt_s must be finite and positive; got {sample_dt_s!r}")

    phase_values = [str(value).strip().lower() for value in phases]
    swing = [float(value) for value in swing_angles_rad]
    if len(phase_values) != len(swing):
        raise ValueError(
            "phases and swing_angles_rad must have equal lengths; "
            f"got {len(phase_values)} and {len(swing)}"
        )

    runs = _phase_runs(phase_values)
    phase_order_valid = runs == list(EXPECTED_CYCLE_PHASE_RUNS)
    return_indices = [index for index, phase in enumerate(phase_values) if phase == "return"]
    return_steps = len(return_indices)
    min_return_steps = max(int(math.ceil(MIN_RETURN_DURATION_S / dt - 1.0e-9)), 1)
    progress = 0.0
    outbound_swing = 0.0
    remaining_swing = 0.0
    swing_finite = bool(swing) and all(math.isfinite(value) for value in swing)
    if return_indices and swing_finite:
        return_start = return_indices[0]
        dump_end = max(return_start - 1, 0)
        outbound_swing = abs(_wrapped_angle_delta(swing[dump_end], swing[0]))
        remaining_swing = abs(_wrapped_angle_delta(swing[-1], swing[0]))
        if outbound_swing > MIN_OUTBOUND_SWING_RAD:
            progress = min(max((outbound_swing - remaining_swing) / outbound_swing, 0.0), 1.0)

    return_completed = bool(
        return_steps >= min_return_steps
        and progress >= MIN_RETURN_SWING_PROGRESS
    )
    return {
        "phase_runs": runs,
        "expected_phase_runs": list(EXPECTED_CYCLE_PHASE_RUNS),
        "phase_order_valid": phase_order_valid,
        "return_steps": return_steps,
        "min_return_steps": min_return_steps,
        "return_duration_s": float(return_steps * dt),
        "min_return_duration_s": MIN_RETURN_DURATION_S,
        "return_outbound_swing_rad": float(outbound_swing),
        "return_remaining_swing_rad": float(remaining_swing),
        "return_swing_progress": float(progress),
        "min_return_swing_progress": MIN_RETURN_SWING_PROGRESS,
        "return_completed": return_completed,
    }
