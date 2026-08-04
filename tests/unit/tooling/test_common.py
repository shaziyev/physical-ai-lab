from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.common.asset_catalog import PUBLIC_ASSETS, require_public_asset
from tools.common.paths import REPO_ROOT, relative_to_repo
from tools.common.reports import write_json_report


def test_public_asset_registry_points_to_repository_files() -> None:
    assert set(PUBLIC_ASSETS) == {"excavator", "haul_truck", "stone", "unitree_g1"}
    for name, path in PUBLIC_ASSETS.items():
        assert path.is_file(), f"{name}: {path}"
        assert path.is_relative_to(REPO_ROOT)


def test_require_public_asset_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown public asset"):
        require_public_asset("unknown")


def test_relative_to_repo_uses_posix_separators() -> None:
    assert relative_to_repo(PUBLIC_ASSETS["haul_truck"]) == "assets/komatsu_hd785/haul_truck_rigged.usda"


def test_write_json_report_is_formatted_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "report.json"
    write_json_report(destination, {"passed": True, "count": 4})

    assert json.loads(destination.read_text(encoding="utf-8")) == {"passed": True, "count": 4}
    assert destination.read_text(encoding="utf-8").endswith("\n")
    assert not destination.with_name(f".{destination.name}.tmp").exists()
