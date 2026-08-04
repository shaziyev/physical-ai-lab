"""Configure and validate project-relative references in the runtime USD assets.

Run with Isaac Lab's Python because it provides the ``pxr`` modules::

    isaaclab.bat -p tools/assets/author/repath_usd.py --check
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXCAVATOR_ROOT = PROJECT_ROOT / "assets" / "mathscavator9000"
HAUL_TRUCK_ROOT = PROJECT_ROOT / "assets" / "komatsu_hd785"
UNITREE_G1_ROOT = PROJECT_ROOT / "assets" / "unitree_g1"

RUNTIME_ASSETS = (
    EXCAVATOR_ROOT / "mathscavator9000_runtime.usd",
    HAUL_TRUCK_ROOT / "haul_truck_kinematic.usd",
    HAUL_TRUCK_ROOT / "haul_truck_rigged.usda",
    UNITREE_G1_ROOT / "g1_gear_wbc.usda",
)

EXCAVATOR_LOGO_PRIMS = (
    "/MathScavator9000_flat_SLDASM/StyleLooks",
    "/MathScavator9000_flat_SLDASM/base_chassis_link/Logo_pos",
    "/MathScavator9000_flat_SLDASM/base_chassis_link/Logo_neg",
)

TRUCK_MODEL_ROOT = "/HaulTruck/geometry/Meshes/Sketchfab_model/Collada_visual_scene_group/Komatsu_hd785_7"
TRUCK_COLLIDER_MESHES = (
    f"{TRUCK_MODEL_ROOT}/Main/defaultMaterial/defaultMaterial",
    f"{TRUCK_MODEL_ROOT}/Ladle/defaultMaterial/defaultMaterial",
    f"{TRUCK_MODEL_ROOT}/Suspension/defaultMaterial/defaultMaterial",
    *(f"{TRUCK_MODEL_ROOT}/Wheels/Wheel{i}/defaultMaterial/defaultMaterial" for i in range(1, 7)),
)


def remove_excavator_logo() -> None:
    path = EXCAVATOR_ROOT / "mathscavator9000_runtime.usd"
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"Unable to compose USD stage: {path}")
    stage.SetEditTarget(stage.GetRootLayer())
    for prim_path in EXCAVATOR_LOGO_PRIMS:
        if stage.GetPrimAtPath(prim_path):
            stage.RemovePrim(prim_path)
    stage.GetRootLayer().Save()


def configure_truck_colliders() -> None:
    """Keep collision on the rendered load-bearing truck meshes only.

    The source wrapper once applied convex decomposition to every mesh in the
    model, including mirrors, dashboard switches, bolt heads, lamps, and wheel
    trim.  Those tiny shapes do not improve task contacts and substantially
    increase PhysX cooking and broad-phase work.  The retained colliders are
    the matching visual meshes for the dump body, chassis, suspension, and six
    tires, so their contact geometry stays registered to what is rendered.
    """

    path = HAUL_TRUCK_ROOT / "haul_truck_kinematic.usd"
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"Unable to compose USD stage: {path}")
    stage.SetEditTarget(stage.GetRootLayer())

    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)

    for prim_path in TRUCK_COLLIDER_MESHES:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
            raise RuntimeError(f"Truck collider mesh is missing: {prim_path}")
        UsdPhysics.CollisionAPI.Apply(prim)
        mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mesh_collision.CreateApproximationAttr("convexDecomposition")

    stage.GetRootLayer().Save()


def validate_branding_removed() -> None:
    path = EXCAVATOR_ROOT / "mathscavator9000_runtime.usd"
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"Unable to compose USD stage: {path}")
    remaining = [prim_path for prim_path in EXCAVATOR_LOGO_PRIMS if stage.GetPrimAtPath(prim_path)]
    if remaining:
        raise RuntimeError(f"Excavator logo prims remain in {path}: {remaining}")


def validate_truck_colliders() -> None:
    path = HAUL_TRUCK_ROOT / "haul_truck_kinematic.usd"
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"Unable to compose USD stage: {path}")
    actual = {str(prim.GetPath()) for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)}
    expected = set(TRUCK_COLLIDER_MESHES)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise RuntimeError(
            "Truck collider set does not match the load-bearing visual meshes: "
            f"missing={missing}, unexpected={unexpected}"
        )
    wrong_approximation = []
    for prim_path in TRUCK_COLLIDER_MESHES:
        approximation = UsdPhysics.MeshCollisionAPI(stage.GetPrimAtPath(prim_path)).GetApproximationAttr().Get()
        if approximation != "convexDecomposition":
            wrong_approximation.append(f"{prim_path}: {approximation!r}")
    if wrong_approximation:
        raise RuntimeError("Unexpected truck mesh approximation: " + ", ".join(wrong_approximation))


def validate_dependencies() -> None:
    project_root = PROJECT_ROOT.resolve()
    failures: list[str] = []
    for path in RUNTIME_ASSETS:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
        dependencies = [Path(str(layer.identifier)) for layer in layers]
        dependencies.extend(Path(str(asset)) for asset in assets if "[" not in str(asset))
        for dependency in dependencies:
            try:
                dependency.resolve().relative_to(project_root)
            except ValueError:
                failures.append(f"{path.name}: dependency escapes project root: {dependency}")
        non_material_unresolved = [item for item in unresolved if not str(item).endswith("OmniPBR.mdl")]
        for dependency in non_material_unresolved:
            failures.append(f"{path.name}: unresolved dependency: {dependency}")
    if failures:
        raise RuntimeError("USD dependency validation failed:\n" + "\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate without modifying USD files.")
    mode.add_argument("--write", action="store_true", help="Modify the tracked runtime USD files before validating.")
    args = parser.parse_args()
    if args.write:
        remove_excavator_logo()
        configure_truck_colliders()
    validate_branding_removed()
    validate_truck_colliders()
    validate_dependencies()
    print("USD runtime assets are self-contained and project-relative.", flush=True)


if __name__ == "__main__":
    main()
