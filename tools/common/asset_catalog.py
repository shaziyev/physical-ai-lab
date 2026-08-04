"""One authoritative registry for public USD entry points."""

from __future__ import annotations

from pathlib import Path

from tools.common.paths import ASSETS_ROOT

PUBLIC_ASSETS: dict[str, Path] = {
    "excavator": ASSETS_ROOT / "mathscavator9000" / "mathscavator9000_runtime.usd",
    "haul_truck": ASSETS_ROOT / "komatsu_hd785" / "haul_truck_rigged.usda",
    "stone": ASSETS_ROOT / "props" / "stone_unit.usda",
    "unitree_g1": ASSETS_ROOT / "unitree_g1" / "g1_gear_wbc.usda",
}


def require_public_asset(name: str) -> Path:
    """Resolve a registered asset and fail clearly when it is absent."""

    try:
        path = PUBLIC_ASSETS[name]
    except KeyError as error:
        raise ValueError(f"unknown public asset: {name}") from error
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
