"""Dependency-light tests for Replicator appearance presets."""

from __future__ import annotations

import numpy as np

from data_pipeline.mathscavator9000.replicator.appearance import (
    PRESETS_PATH,
    appearance_preset_names,
    apply_camera_response,
    camera_response_lut,
    load_appearance_presets,
)


def test_replicator_presets_are_appearance_only_and_use_one_camera() -> None:
    config = load_appearance_presets()
    assert appearance_preset_names() == ("golden_hour", "overcast")
    assert config["geometry_contract"] == "appearance_only"
    assert config["presets"]["golden_hour"]["key"] is not None
    assert config["presets"]["overcast"]["key"] is None
    source = PRESETS_PATH.read_text(encoding="utf-8").lower()
    assert "cat745" not in source
    assert "r920" not in source
    assert "usdz" not in source


def test_camera_responses_are_repeatable_and_visibly_distinct() -> None:
    config = load_appearance_presets()
    rgb = np.full((6, 8, 3), 128, dtype=np.uint8)
    golden_lut = camera_response_lut(config["presets"]["golden_hour"]["camera_response"])
    overcast_lut = camera_response_lut(config["presets"]["overcast"]["camera_response"])
    golden = apply_camera_response(rgb, golden_lut)
    repeated = apply_camera_response(rgb, golden_lut)
    overcast = apply_camera_response(rgb, overcast_lut)
    assert golden.shape == rgb.shape
    assert golden.dtype == np.uint8
    assert np.array_equal(golden, repeated)
    assert not np.array_equal(golden, overcast)
