"""Shared test configuration and dependency-light fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root without coupling tests to directory depth."""

    return REPO_ROOT
