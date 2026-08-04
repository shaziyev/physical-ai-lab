"""Regression tests for deterministic heterogeneous stone piles."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from robots.mathscavator9000.constants import STONE_USD
from robots.mathscavator9000.pile import realistic_stone_pile


def _pile_kwargs(count: int) -> dict[str, object]:
    return {
        "count": count,
        "center_xy": (0.0, 6.0),
        "base_z": 0.02,
        "base_radii": (5.60, 3.40),
        "height": 6.60,
        "minimum_diameter": 0.10,
        "maximum_diameter": 1.00,
        "seed": 0,
    }


def test_realistic_3000_stone_mound_is_the_default(repo_root: Path) -> None:
    env_source = (repo_root / "robots" / "mathscavator9000" / "env_cfg.py").read_text(encoding="utf-8")
    assert "dem_grid_nx = 0" in env_source
    assert "dem_grid_ny = 0" in env_source
    assert "dem_grid_layers = 0" in env_source
    assert "mound_grain_count = 3000" in env_source
    assert "grain_diameter = 0.20" in env_source
    assert "stone_min_diameter = 0.10" in env_source
    assert "stone_max_diameter = 1.00" in env_source

    task = json.loads((repo_root / "tasks" / "mathscavator9000" / "loading.json").read_text(encoding="utf-8"))
    defaults = task["environment"]["default_overrides"]
    assert defaults["env.dem_grid_nx"] == "0"
    assert defaults["env.dem_grid_ny"] == "0"
    assert defaults["env.dem_grid_layers"] == "0"
    assert defaults["env.mound_grain_count"] == "3000"
    assert defaults["env.enforce_hydraulic_limits"] == "false"


def test_stone_mound_generation_is_deterministic_at_unit_scale() -> None:
    first = realistic_stone_pile(**_pile_kwargs(128))
    second = realistic_stone_pile(**_pile_kwargs(128))
    np.testing.assert_array_equal(first.positions, second.positions)
    np.testing.assert_array_equal(first.diameters, second.diameters)
    np.testing.assert_array_equal(first.scales, second.scales)
    np.testing.assert_array_equal(first.rotations_xyzw, second.rotations_xyzw)
    np.testing.assert_array_equal(first.color_indices, second.color_indices)


@pytest.mark.slow
def test_realistic_3000_stone_mound_has_the_production_distribution() -> None:
    pile = realistic_stone_pile(**_pile_kwargs(3000))
    assert pile.positions.shape == (3000, 3)
    assert pile.diameters.shape == (3000,)
    assert pile.scales.shape == (3000, 3)
    assert pile.rotations_xyzw.shape == (3000, 4)
    assert math.isclose(float(pile.diameters.min()), 0.10, abs_tol=1.0e-6)
    assert math.isclose(float(pile.diameters.max()), 1.00, abs_tol=1.0e-6)
    assert np.unique(np.round(pile.diameters, decimals=4)).size > 500
    size_quantiles = np.quantile(pile.diameters, (0.50, 0.90, 0.98))
    assert 0.17 < size_quantiles[0] < 0.23
    assert 0.36 < size_quantiles[1] < 0.46
    assert 0.60 < size_quantiles[2] < 0.72
    np.testing.assert_allclose(np.linalg.norm(pile.rotations_xyzw, axis=1), 1.0, atol=1.0e-6)
    assert np.unique(pile.color_indices).size == 6

    radial = np.linalg.norm(pile.positions[:, :2] - np.array([0.0, 6.0]), axis=1)
    z = pile.positions[:, 2]
    low_radius = np.quantile(radial[z <= np.quantile(z, 0.20)], 0.90)
    high_radius = np.quantile(radial[z >= np.quantile(z, 0.90)], 0.90)
    assert high_radius < 0.55 * low_radius
    assert float(z.max() - z.min()) > 6.00
    assert float(radial.max()) < 5.60


def test_irregular_stone_asset_is_self_contained_and_convex() -> None:
    source = STONE_USD.read_text(encoding="utf-8")
    assert STONE_USD.name == "stone_unit.usda"
    assert 'defaultPrim = "Stone"' in source
    assert 'physics:approximation = "convexHull"' in source
    assert "@" not in source
