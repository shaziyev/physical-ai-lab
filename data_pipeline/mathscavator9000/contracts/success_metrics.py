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
