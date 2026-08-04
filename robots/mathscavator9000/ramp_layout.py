"""Pure helpers for per-episode platform/ramp elevation randomization."""

from __future__ import annotations

import numpy as np

from .constants import PLATFORM_ELEVATION

DEFAULT_RAMP_ELEVATION_RANGE_M = 0.25


def validate_ramp_elevation_range(range_m: float) -> float:
    """Return a safe symmetric range around the nominal platform elevation."""

    value = abs(float(range_m))
    if not np.isfinite(value):
        raise ValueError(f"ramp elevation range must be finite, got {range_m!r}")
    if value > float(PLATFORM_ELEVATION):
        raise ValueError(
            "ramp elevation range would put the lower ramp edge below the ground: "
            f"|range|={value:.3f} m, nominal={float(PLATFORM_ELEVATION):.3f} m"
        )
    return value


def sample_ramp_elevation(
    rng: np.random.Generator,
    *,
    range_m: float = DEFAULT_RAMP_ELEVATION_RANGE_M,
) -> float:
    """Sample a vertical translation without changing ramp pitch or appearance."""

    half_range = validate_ramp_elevation_range(range_m)
    return float(rng.uniform(float(PLATFORM_ELEVATION) - half_range, float(PLATFORM_ELEVATION) + half_range))
