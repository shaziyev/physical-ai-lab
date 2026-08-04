"""Tests for teleop platform/ramp elevation sampling."""

from __future__ import annotations

import numpy as np
import pytest

from robots.mathscavator9000.constants import PLATFORM_ELEVATION
from robots.mathscavator9000.ramp_layout import sample_ramp_elevation, validate_ramp_elevation_range


def test_ramp_elevation_sampling_is_deterministic() -> None:
    first = sample_ramp_elevation(np.random.default_rng(17))
    second = sample_ramp_elevation(np.random.default_rng(17))
    assert first == second


def test_ramp_elevation_sampling_stays_in_requested_range() -> None:
    rng = np.random.default_rng(31)
    values = [sample_ramp_elevation(rng, range_m=0.25) for _ in range(500)]
    assert min(values) >= PLATFORM_ELEVATION - 0.25
    assert max(values) <= PLATFORM_ELEVATION + 0.25
    assert np.std(values) > 0.10


def test_zero_range_returns_nominal_elevation() -> None:
    assert sample_ramp_elevation(np.random.default_rng(3), range_m=0.0) == PLATFORM_ELEVATION


def test_range_cannot_put_ramp_below_ground() -> None:
    with pytest.raises(ValueError, match="below the ground"):
        validate_ramp_elevation_range(PLATFORM_ELEVATION + 0.01)
