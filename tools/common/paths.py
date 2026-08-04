"""Canonical repository paths shared by command-line tools."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_ROOT = REPO_ROOT / "artifacts"
ASSET_MEDIA_ROOT = ARTIFACTS_ROOT / "asset_media"
ASSETS_ROOT = REPO_ROOT / "assets"
DATASETS_ROOT = REPO_ROOT / "datasets"


def relative_to_repo(path: Path) -> str:
    """Return a stable POSIX repository-relative path."""

    return path.resolve().relative_to(REPO_ROOT).as_posix()
