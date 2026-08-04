"""Render deterministic multi-view asset evidence with native Isaac Sim RTX.

Run this script with Isaac Sim's Python launcher, not system Python::

    python.bat tools\\assets\\render\\isaac_material_views.py

The source assets are referenced into anonymous stages. Cameras, lights, and the
neutral floor exist only in memory, so rendering cannot modify the USD files.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from collections import Counter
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the public SimReady assets through Isaac Sim RTX.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ASSET_MEDIA_ROOT / "isaac",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--rt-subframes", type=int, default=16)
    parser.add_argument(
        "--asset",
        action="append",
        choices=tuple(DEFAULT_ASSETS),
        help="Render only this asset; repeat to select multiple assets.",
    )
    args, _ = parser.parse_known_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if args.rt_subframes <= 0:
        parser.error("--rt-subframes must be positive")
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
    if np.any(maximum <= minimum):
        raise RuntimeError(f"empty bounds for {prim.GetPath()}: {minimum}, {maximum}")
    return minimum, maximum


def _bind_floor_material(stage: Usd.Stage, floor_prim: Usd.Prim) -> None:
    material = UsdShade.Material.Define(stage, "/World/PreviewMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/PreviewMaterial/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.20, 0.22))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.82)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(floor_prim).Bind(material)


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
    floor_width = max(float(size[0]), float(size[1]), 1.0) * 2.4
    xform.AddScaleOp().Set(Gf.Vec3f(floor_width, floor_width, thickness))
    _bind_floor_material(stage, floor.GetPrim())


def _attribute_value(prim: Usd.Prim, name: str) -> object | None:
    attribute = prim.GetAttribute(name)
    if not attribute or not attribute.HasAuthoredValueOpinion():
        return None
    value = attribute.Get()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _collect_facts(source_path: Path) -> dict[str, object]:
    stage = Usd.Stage.Open(str(source_path.resolve()), load=Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError(f"could not open source USD for facts: {source_path}")
    asset_prim = stage.GetDefaultPrim()
    if not asset_prim.IsValid():
        asset_prim = stage.GetPseudoRoot()
    counts = {
        "prims": 0,
        "meshes": 0,
        "materials": 0,
        "rigid_bodies": 0,
        "colliders": 0,
        "articulation_roots": 0,
        "joints": 0,
    }
    joint_types = (
        UsdPhysics.FixedJoint,
        UsdPhysics.RevoluteJoint,
        UsdPhysics.PrismaticJoint,
        UsdPhysics.SphericalJoint,
    )
    material_paths: list[str] = []
    physics_materials: list[dict[str, object]] = []
    authored_masses: list[dict[str, object]] = []
    joint_details: list[dict[str, object]] = []
    collider_types: Counter[str] = Counter()
    collision_approximations: Counter[str] = Counter()
    robot_types: list[dict[str, str]] = []
    for prim in Usd.PrimRange(asset_prim, Usd.TraverseInstanceProxies()):
        counts["prims"] += 1
        if prim.IsA(UsdGeom.Mesh):
            counts["meshes"] += 1
        if prim.IsA(UsdShade.Material):
            counts["materials"] += 1
            material_paths.append(str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            counts["rigid_bodies"] += 1
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            counts["colliders"] += 1
            collider_types[str(prim.GetTypeName())] += 1
            approximation = _attribute_value(prim, "physics:approximation")
            approximation_name = str(approximation) if approximation is not None else f"primitive:{prim.GetTypeName()}"
            collision_approximations[approximation_name] += 1
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            counts["articulation_roots"] += 1
        if any(prim.IsA(joint_type) for joint_type in joint_types):
            counts["joints"] += 1
            joint = UsdPhysics.Joint(prim)
            detail: dict[str, object] = {
                "path": str(prim.GetPath()),
                "type": str(prim.GetTypeName()),
                "body0": [str(path) for path in joint.GetBody0Rel().GetTargets()],
                "body1": [str(path) for path in joint.GetBody1Rel().GetTargets()],
            }
            for attribute_name in (
                "physics:axis",
                "physics:lowerLimit",
                "physics:upperLimit",
                "physxJoint:maxJointVelocity",
            ):
                value = _attribute_value(prim, attribute_name)
                if value is not None:
                    detail[attribute_name] = value
            joint_details.append(detail)
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass = _attribute_value(prim, "physics:mass")
            density = _attribute_value(prim, "physics:density")
            if mass is not None or density is not None:
                authored_masses.append(
                    {
                        "path": str(prim.GetPath()),
                        "mass_kg": mass,
                        "density_kg_per_m3": density,
                    }
                )
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            physics_materials.append(
                {
                    "path": str(prim.GetPath()),
                    "density_kg_per_m3": _attribute_value(prim, "physics:density"),
                    "static_friction": _attribute_value(prim, "physics:staticFriction"),
                    "dynamic_friction": _attribute_value(prim, "physics:dynamicFriction"),
                    "restitution": _attribute_value(prim, "physics:restitution"),
                }
            )
        robot_type = _attribute_value(prim, "isaac:robotType")
        if robot_type is not None:
            robot_types.append({"path": str(prim.GetPath()), "type": str(robot_type)})
    numeric_masses = [
        float(item["mass_kg"]) for item in authored_masses if isinstance(item.get("mass_kg"), (int, float))
    ]
    return {
        **counts,
        "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim().IsValid() else None,
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "material_paths": material_paths,
        "physics_materials": physics_materials,
        "authored_masses": authored_masses,
        "total_authored_mass_kg": sum(numeric_masses) if numeric_masses else None,
        "collider_prim_types": dict(sorted(collider_types.items())),
        "collision_approximations": dict(sorted(collision_approximations.items())),
        "joint_details": joint_details,
        "isaac_robot_types": robot_types,
    }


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
        ],
        dtype=np.float64,
    )
    return tuple(float(value) for value in center + distance * direction)


def _render_asset(name: str, source_path: Path, output_dir: Path) -> dict[str, object]:
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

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
    facts = _collect_facts(source_path)
    facts.update(
        {
            "source": source_path.resolve().relative_to(ROOT).as_posix(),
            "bounds_min": [float(value) for value in minimum],
            "bounds_max": [float(value) for value in maximum],
            "dimensions": [float(value) for value in size],
        }
    )

    _add_floor(stage, minimum, maximum)
    rep.functional.create.dome_light(intensity=600, parent="/World", name="DomeLight")
    rep.functional.create.distant_light(
        intensity=2600,
        rotation=(-55, 20, -35),
        parent="/World",
        name="KeyLight",
    )
    rep.functional.create.distant_light(
        intensity=900,
        rotation=(-20, -35, 145),
        parent="/World",
        name="FillLight",
    )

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

    asset_output = output_dir / name
    asset_output.mkdir(parents=True, exist_ok=True)
    views: list[dict[str, object]] = []
    try:
        for view_name, azimuth, elevation in VIEW_SPECS:
            eye = _camera_eye(center, size, azimuth, elevation)
            rep.functional.modify.pose(
                camera,
                position_value=eye,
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
                raise RuntimeError(f"no RGB frame returned for {name}/{view_name}")
            rgb = np.ascontiguousarray(image[..., :3])
            if float(np.std(rgb)) < 1.0:
                raise RuntimeError(f"near-uniform RGB frame for {name}/{view_name}")
            output_path = asset_output / f"{view_name}.png"
            write_image(path=str(output_path), data=rgb)
            views.append(
                {
                    "name": view_name,
                    "image": output_path.resolve().relative_to(ROOT).as_posix(),
                    "camera_eye": list(eye),
                    "camera_target": [float(value) for value in center],
                    "azimuth_degrees": azimuth,
                    "elevation_degrees": elevation,
                }
            )
    finally:
        render_product.hydra_texture.set_updates_enabled(False)
        annotator.detach()
        render_product.destroy()

    return {"asset": name, "facts": facts, "views": views}


def main() -> None:
    output_dir = ARGS.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = ARGS.asset or list(DEFAULT_ASSETS)

    rep.orchestrator.set_capture_on_play(False)
    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)
    manifest = {
        "renderer": "Isaac Sim RTX RaytracedLighting",
        "resolution": [int(ARGS.width), int(ARGS.height)],
        "rt_subframes": int(ARGS.rt_subframes),
        "assets": [],
    }
    for name in selected:
        print(f"[isaac-render] rendering {name}", flush=True)
        manifest["assets"].append(_render_asset(name, DEFAULT_ASSETS[name], output_dir))

    manifest_path = output_dir / "render_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[isaac-render] wrote {manifest_path}", flush=True)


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
