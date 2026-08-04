"""Render neutral-input and rigid-body views for the public asset GIFs.

The authored-material views come from :mod:`tools.assets.render.isaac_material_views`. This script
adds the other two static evidence columns used by the Content-Agents-style
GIFs:

* ``input_gray`` binds one neutral material over the complete asset;
* ``physics_bodies`` assigns a stable color to every authored rigid body.

All overrides live on anonymous stages.  The referenced source USD files are
never edited.

Run with Isaac Sim's Python launcher::

    python.bat \
        tools\\assets\\render\\isaac_physics_views.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.common.asset_catalog import PUBLIC_ASSETS  # noqa: E402
from tools.common.paths import ASSET_MEDIA_ROOT  # noqa: E402

DEFAULT_ASSETS = {name: PUBLIC_ASSETS[name] for name in ("excavator", "haul_truck", "stone")}
VIEW_SPECS = (
    ("azimuth_m045", -45.0, 22.0),
    ("azimuth_p045", 45.0, 22.0),
    ("azimuth_p135", 135.0, 22.0),
    ("elevated_m035", -35.0, 48.0),
)
BODY_COLORS = (
    (0.10, 0.62, 0.92),
    (0.98, 0.46, 0.16),
    (0.31, 0.78, 0.39),
    (0.75, 0.36, 0.90),
    (0.96, 0.76, 0.13),
    (0.16, 0.78, 0.73),
    (0.94, 0.35, 0.47),
    (0.55, 0.63, 0.94),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ASSET_MEDIA_ROOT / "isaac" / "workflow",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--rt-subframes", type=int, default=16)
    parser.add_argument(
        "--asset",
        action="append",
        choices=tuple(DEFAULT_ASSETS),
        help="Render only this asset; repeat to select several.",
    )
    args, _ = parser.parse_known_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    return args


ARGS = _parse_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp(
    launch_config={
        "headless": True,
        "renderer": "RaytracedLighting",
        "width": int(ARGS.width),
        "height": int(ARGS.height),
    }
)

import carb.settings  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from omni.replicator.core.functional import write_image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402


def _wait_for_stage() -> Usd.Stage:
    context = omni.usd.get_context()
    for _ in range(240):
        simulation_app.update()
        stage = context.get_stage()
        _, _, loading = context.get_stage_loading_status()
        if stage is not None and loading == 0:
            return stage
    raise RuntimeError("USD stage did not finish loading")


def _bbox(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        includedPurposes=[
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
            UsdGeom.Tokens.proxy,
        ],
        useExtentsHint=True,
    )
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    minimum = np.asarray(aligned.GetMin(), dtype=np.float64)
    maximum = np.asarray(aligned.GetMax(), dtype=np.float64)
    if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
        raise RuntimeError(f"non-finite bounds for {prim.GetPath()}")
    return minimum, maximum


def _preview_material(
    stage: Usd.Stage,
    path: str,
    color: tuple[float, float, float],
    roughness: float = 0.72,
) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _strong_bind(prim: Usd.Prim, material: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        material,
        bindingStrength=UsdShade.Tokens.strongerThanDescendants,
    )


def _add_floor(stage: Usd.Stage, minimum: np.ndarray, maximum: np.ndarray) -> None:
    size = maximum - minimum
    thickness = max(float(np.max(size)) * 0.012, 0.01)
    floor = UsdGeom.Cube.Define(stage, "/World/PreviewFloor")
    floor.CreateSizeAttr(2.0)
    xform = UsdGeom.Xformable(floor.GetPrim())
    xform.AddTranslateOp().Set(
        Gf.Vec3d(
            float((minimum[0] + maximum[0]) * 0.5),
            float((minimum[1] + maximum[1]) * 0.5),
            float(minimum[2] - thickness),
        )
    )
    width = max(float(size[0]), float(size[1]), 1.0) * 2.4
    xform.AddScaleOp().Set(Gf.Vec3f(width, width, thickness))
    _strong_bind(
        floor.GetPrim(),
        _preview_material(stage, "/World/Looks/Floor", (0.18, 0.20, 0.22), 0.84),
    )


def _camera_eye(
    center: np.ndarray,
    size: np.ndarray,
    azimuth_degrees: float,
    elevation_degrees: float,
) -> tuple[float, float, float]:
    radius = max(float(np.linalg.norm(size) * 0.5), 0.1)
    distance = radius * 4.5
    azimuth = math.radians(azimuth_degrees)
    elevation = math.radians(elevation_degrees)
    direction = np.asarray(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )
    return tuple(float(value) for value in center + distance * direction)


def _body_paths(asset_prim: Usd.Prim) -> list[str]:
    return sorted(
        str(prim.GetPath())
        for prim in Usd.PrimRange(asset_prim, Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    )


def _apply_style(
    stage: Usd.Stage,
    asset_prim: Usd.Prim,
    style: str,
) -> list[dict[str, object]]:
    if style == "input_gray":
        _strong_bind(
            asset_prim,
            _preview_material(stage, "/World/Looks/InputGray", (0.46, 0.49, 0.52), 0.76),
        )
        return []

    bodies = _body_paths(asset_prim)
    if not bodies:
        raise RuntimeError(f"{asset_prim.GetPath()} has no authored rigid bodies")
    legend: list[dict[str, object]] = []
    for index, body_path in enumerate(bodies):
        color = BODY_COLORS[index % len(BODY_COLORS)]
        material = _preview_material(
            stage,
            f"/World/Looks/Body_{index:02d}",
            color,
            0.64,
        )
        body_override = stage.OverridePrim(body_path)
        _strong_bind(body_override, material)
        legend.append(
            {
                "body": body_path,
                "color_rgb": [round(float(channel), 3) for channel in color],
            }
        )
    return legend


def _render_style(
    name: str,
    source_path: Path,
    style: str,
    output_dir: Path,
) -> dict[str, object]:
    context = omni.usd.get_context()
    context.new_stage()
    stage = _wait_for_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    asset_prim = rep.functional.create.reference(
        usd_path=source_path.resolve().as_posix(), parent="/World", name="Asset"
    )
    stage = _wait_for_stage()
    minimum, maximum = _bbox(asset_prim)
    center = (minimum + maximum) * 0.5
    size = maximum - minimum
    legend = _apply_style(stage, asset_prim, style)
    _add_floor(stage, minimum, maximum)

    rep.functional.create.dome_light(intensity=600, parent="/World", name="DomeLight")
    rep.functional.create.distant_light(intensity=2600, rotation=(-55, 20, -35), parent="/World", name="KeyLight")
    rep.functional.create.distant_light(intensity=900, rotation=(-20, -35, 145), parent="/World", name="FillLight")

    radius = max(float(np.linalg.norm(size) * 0.5), 0.1)
    camera = rep.functional.create.camera(
        position=_camera_eye(center, size, -45.0, 22.0),
        look_at=tuple(float(value) for value in center),
        look_at_up_axis=(0, 0, 1),
        focal_length=45.0,
        clipping_range=(max(radius / 1000.0, 0.001), radius * 20.0),
        parent="/World",
        name="PreviewCamera",
    )
    render_product = rep.create.render_product(camera, resolution=(int(ARGS.width), int(ARGS.height)))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    annotator.attach(render_product)
    render_product.hydra_texture.set_updates_enabled(True)

    destination = output_dir / name / style
    destination.mkdir(parents=True, exist_ok=True)
    images: list[str] = []
    try:
        for view_name, azimuth, elevation in VIEW_SPECS:
            rep.functional.modify.pose(
                camera,
                position_value=_camera_eye(center, size, azimuth, elevation),
                look_at_value=tuple(float(value) for value in center),
                look_at_up_axis=(0, 0, 1),
            )
            rep.orchestrator.step(
                delta_time=0.0,
                pause_timeline=False,
                rt_subframes=int(ARGS.rt_subframes),
            )
            image = np.asarray(annotator.get_data())
            if image.ndim != 3 or image.shape[-1] < 3:
                raise RuntimeError(f"no RGB frame returned for {name}/{style}/{view_name}")
            output_path = destination / f"{view_name}.png"
            write_image(path=str(output_path), data=np.ascontiguousarray(image[..., :3]))
            images.append(output_path.resolve().relative_to(ROOT).as_posix())
    finally:
        render_product.hydra_texture.set_updates_enabled(False)
        annotator.detach()
        render_product.destroy()

    return {"style": style, "images": images, "rigid_body_legend": legend}


def main() -> None:
    output_dir = ARGS.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = ARGS.asset or list(DEFAULT_ASSETS)
    rep.orchestrator.set_capture_on_play(False)
    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)

    manifest: dict[str, object] = {
        "renderer": "Isaac Sim RTX RaytracedLighting",
        "resolution": [int(ARGS.width), int(ARGS.height)],
        "rt_subframes": int(ARGS.rt_subframes),
        "assets": [],
    }
    for name in selected:
        source = DEFAULT_ASSETS[name]
        record = {
            "asset": name,
            "source": source.resolve().relative_to(ROOT).as_posix(),
            "styles": [],
        }
        for style in ("input_gray", "physics_bodies"):
            print(f"[workflow-render] {name}: {style}", flush=True)
            record["styles"].append(_render_style(name, source, style, output_dir))
        manifest["assets"].append(record)

    manifest_path = output_dir / "workflow_render_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[workflow-render] wrote {manifest_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        error_path = ARGS.output_dir.resolve() / "render_error.txt"
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close()
