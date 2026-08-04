"""Appearance-only Replicator presets for the excavation task.

The helpers in this module never add scene geometry or modify collision,
rigid-body, articulation, or task state. Simulator imports stay inside the
stage-editing function so preset parsing remains testable with ordinary Python.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

PRESETS_PATH = Path(__file__).with_name("appearance_presets.json")
VISUALS_PRIM_PATH = "/World/ReplicatorVisuals"
KEY_LIGHT_PATH = f"{VISUALS_PRIM_PATH}/KeyLight"


def load_appearance_presets() -> dict[str, Any]:
    """Load and validate the versioned appearance-preset manifest."""

    config = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    if int(config.get("schema_version", 0)) != 1:
        raise ValueError(f"unsupported Replicator appearance schema: {PRESETS_PATH}")
    if config.get("geometry_contract") != "appearance_only":
        raise ValueError("Replicator presets must declare geometry_contract=appearance_only")
    camera = config.get("camera")
    if not isinstance(camera, dict):
        raise ValueError("Replicator appearance manifest has no camera configuration")
    for field, count in (("position_m", 3), ("target_m", 3), ("clipping_range_m", 2)):
        values = camera.get(field)
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(f"camera.{field} must contain {count} values")
    presets = config.get("presets")
    if not isinstance(presets, dict) or not presets:
        raise ValueError("Replicator appearance manifest has no presets")
    for name, preset in presets.items():
        if not isinstance(preset, dict) or not isinstance(preset.get("dome"), dict):
            raise ValueError(f"preset {name!r} has no dome-light configuration")
        response = preset.get("camera_response")
        if not isinstance(response, dict) or len(response.get("white_balance", [])) != 3:
            raise ValueError(f"preset {name!r} has an invalid camera response")
    return config


def appearance_preset_names() -> tuple[str, ...]:
    """Return public preset names in their documented order."""

    return tuple(load_appearance_presets()["presets"])


def camera_response_lut(camera_response: dict[str, Any]) -> np.ndarray:
    """Build a deterministic 256-by-3 lookup table for an RGB frame."""

    gain = float(camera_response["gain"])
    gamma = max(float(camera_response["gamma"]), 1.0e-3)
    white_balance = np.asarray(camera_response["white_balance"], dtype=np.float32)
    values = np.arange(256, dtype=np.float32)[:, None] / 255.0
    corrected = np.power(np.clip(values * gain * white_balance[None, :], 0.0, 1.0), gamma)
    return np.clip(np.rint(corrected * 255.0), 0.0, 255.0).astype(np.uint8)


def apply_camera_response(rgb: np.ndarray, lookup: np.ndarray) -> np.ndarray:
    """Apply a precomputed per-channel response to one uint8 RGB image."""

    image = np.asarray(rgb)
    table = np.asarray(lookup)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"expected uint8 HxWx3 RGB, got {image.dtype} {image.shape}")
    if table.shape != (256, 3) or table.dtype != np.uint8:
        raise ValueError(f"expected uint8 camera LUT with shape (256, 3), got {table.dtype} {table.shape}")
    result = np.empty(image.shape[:2] + (3,), dtype=np.uint8)
    for channel in range(3):
        result[..., channel] = table[image[..., channel], channel]
    return np.ascontiguousarray(result)


def _set_light_input(prim, name: str, value) -> None:
    attribute = prim.GetAttribute(f"inputs:{name}") or prim.GetAttribute(name)
    if not attribute:
        raise RuntimeError(f"light {prim.GetPath()} has no {name!r} input")
    attribute.Set(value)


def apply_appearance_preset(name: str, *, seed: int) -> dict[str, Any]:
    """Apply one preset to the live stage without changing task geometry."""

    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux

    config = load_appearance_presets()
    presets = config["presets"]
    if name not in presets:
        raise ValueError(f"unknown appearance preset {name!r}; available={tuple(presets)}")
    preset = presets[name]
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("no live USD stage is available")

    visuals = UsdGeom.Xform.Define(stage, VISUALS_PRIM_PATH)
    dome_prim = stage.GetPrimAtPath("/World/Light")
    if not dome_prim.IsValid():
        raise RuntimeError("expected the task dome light at /World/Light")
    dome = preset["dome"]
    _set_light_input(dome_prim, "intensity", float(dome["intensity"]))
    _set_light_input(dome_prim, "color", Gf.Vec3f(*map(float, dome["color"])))

    key = preset.get("key")
    if key is None:
        if stage.GetPrimAtPath(KEY_LIGHT_PATH).IsValid():
            stage.RemovePrim(KEY_LIGHT_PATH)
    else:
        key_light = UsdLux.DistantLight.Define(stage, KEY_LIGHT_PATH)
        key_light.CreateIntensityAttr(float(key["intensity"]))
        key_light.CreateColorAttr(Gf.Vec3f(*map(float, key["color"])))
        key_light.CreateAngleAttr(float(key["angle_deg"]))
        UsdGeom.XformCommonAPI(key_light.GetPrim()).SetRotate(
            Gf.Vec3f(*map(float, key["rotation_xyz_deg"])),
            UsdGeom.XformCommonAPI.RotationOrderXYZ,
        )

    marker = visuals.GetPrim()
    marker.SetCustomDataByKey("replicator:preset", str(name))
    marker.SetCustomDataByKey("replicator:seed", int(seed))
    marker.SetCustomDataByKey("replicator:geometryContract", "appearance_only")
    return {
        "schema_version": int(config["schema_version"]),
        "geometry_contract": str(config["geometry_contract"]),
        "preset": str(name),
        "seed": int(seed),
        "title": str(preset["title"]),
        "description": str(preset["description"]),
        "camera": dict(config["camera"]),
        "dome": dict(dome),
        "key": None if key is None else dict(key),
        "camera_response": dict(preset["camera_response"]),
    }
