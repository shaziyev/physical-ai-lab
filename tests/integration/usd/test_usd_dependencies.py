"""Repository-wide USD dependency and branding contracts."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.usd
pytest.importorskip("pxr", reason="USD validation requires pxr; use Isaac Sim Python")

from tools.assets.author.repath_usd import (  # noqa: E402
    validate_branding_removed,
    validate_dependencies,
    validate_truck_colliders,
)


def test_runtime_assets_stay_inside_project() -> None:
    validate_dependencies()


def test_excavator_branding_is_removed() -> None:
    validate_branding_removed()


def test_truck_uses_only_load_bearing_visual_colliders() -> None:
    validate_truck_colliders()
