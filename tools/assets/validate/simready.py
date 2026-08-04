"""Validate the repository's authored SimReady contracts.

The checks in this file complement NVIDIA's generic and profile validators by
asserting project-specific invariants that must not change: public prim paths,
robot relationship order, joint state/velocity metadata, and the stone physics
values used by the training recipe.

For full Isaac schema checks, run inside Isaac Sim Python with
``--start-isaac --require-isaac-schemas``. Plain OpenUSD Python can run the
portable checks without those flags.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _bootstrap_isaac_if_requested() -> object | None:
    if "--start-isaac" not in sys.argv:
        return None
    from isaacsim import SimulationApp

    return SimulationApp({"headless": True})


SIMULATION_APP = _bootstrap_isaac_if_requested()

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

try:  # noqa: E402
    from pxr import PhysxSchema
except ImportError:  # pragma: no cover - depends on the selected USD runtime
    PhysxSchema = None

try:  # noqa: E402
    from usd.schema.isaac import robot_schema
except ImportError:  # pragma: no cover - depends on the selected USD runtime
    robot_schema = None

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.assets.author.make_simready import (  # noqa: E402
    ENTRY_POINTS,
    EXCAVATOR_JOINTS,
    EXCAVATOR_LINKS,
    EXCAVATOR_ROOT,
    REFERENCE_REWRITES,
    STONE_GRASP_POINTS,
    TRUCK_JOINT_NAMES,
    TRUCK_JOINTS,
    TRUCK_LINKS,
    TRUCK_MAX_VELOCITY_DEG_S,
    TRUCK_ROOT,
)


class Validation:
    def __init__(self) -> None:
        self.checks = 0
        self.errors: list[str] = []

    def require(self, condition: bool, message: str) -> None:
        self.checks += 1
        if not condition:
            self.errors.append(message)


def _open(path: Path, result: Validation) -> Usd.Stage | None:
    stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadAll)
    result.require(stage is not None, f"Could not open {path}")
    return stage


def _check_entry_points(assets_root: Path, result: Validation) -> None:
    for entry in ENTRY_POINTS:
        path = assets_root / entry.relative_path
        stage = _open(path, result)
        if stage is None:
            continue
        result.require(bool(stage.GetDefaultPrim()), f"Missing defaultPrim: {path}")
        metadata = stage.GetRootLayer().customLayerData
        for key in ("SimReady_Metadata", "asset_name", "asset_type", "source_file", "usd_date_generated"):
            result.require(key in metadata, f"Missing customLayerData[{key!r}]: {path}")

    for relative_path, rewrites in REFERENCE_REWRITES.items():
        layer = Sdf.Layer.FindOrOpen(str(assets_root / relative_path))
        result.require(layer is not None, f"Could not open layer for path checks: {relative_path}")
        if layer is None:
            continue
        references = set(layer.GetExternalReferences())
        for anchored in rewrites.values():
            result.require(
                anchored in references,
                f"Composition path is not explicitly anchored in {relative_path}: {anchored}",
            )


def _check_material_bindings(stage: Usd.Stage, label: str, result: Validation) -> None:
    missing = []
    for prim in stage.Traverse():
        if any(rel.GetName().startswith("material:binding") for rel in prim.GetRelationships()):
            if not prim.HasAPI(UsdShade.MaterialBindingAPI):
                missing.append(str(prim.GetPath()))
    result.require(not missing, f"{label} has bindings without MaterialBindingAPI: {missing[:10]}")


def _check_robot(
    stage: Usd.Stage,
    root_path: str,
    links: tuple[str, ...],
    joints: tuple[str, ...],
    robot_type: str,
    result: Validation,
) -> None:
    root = stage.GetPrimAtPath(root_path)
    result.require(bool(root), f"Missing robot root: {root_path}")
    if not root:
        return
    result.require(root.GetAttribute("isaac:robotType").Get() == robot_type, f"Wrong robot type on {root_path}")
    result.require(
        tuple(map(str, root.GetRelationship("isaac:physics:robotLinks").GetTargets())) == links,
        f"Robot link order changed on {root_path}",
    )
    result.require(
        tuple(map(str, root.GetRelationship("isaac:physics:robotJoints").GetTargets())) == joints,
        f"Robot joint order changed on {root_path}",
    )

    if robot_schema is None:
        return
    result.require(root.HasAPI(robot_schema.Classes.ROBOT_API.value), f"IsaacRobotAPI missing on {root_path}")
    for path in links:
        prim = stage.GetPrimAtPath(path)
        result.require(prim.HasAPI(robot_schema.Classes.LINK_API.value), f"IsaacLinkAPI missing on {path}")
    for path in joints:
        prim = stage.GetPrimAtPath(path)
        result.require(prim.HasAPI(robot_schema.Classes.JOINT_API.value), f"IsaacJointAPI missing on {path}")


def _check_assets(assets_root: Path, require_isaac_schemas: bool) -> Validation:
    result = Validation()
    _check_entry_points(assets_root, result)
    if require_isaac_schemas:
        result.require(PhysxSchema is not None, "PhysxSchema is unavailable")
        result.require(robot_schema is not None, "Isaac robot schema is unavailable")

    excavator = _open(assets_root / "mathscavator9000/mathscavator9000_runtime.usd", result)
    if excavator:
        _check_material_bindings(excavator, "excavator", result)
        _check_robot(excavator, EXCAVATOR_ROOT, EXCAVATOR_LINKS, EXCAVATOR_JOINTS, "Manipulator", result)
        mdl_paths = [
            str(prim.GetAttribute("info:mdl:sourceAsset").Get())
            for prim in excavator.Traverse()
            if prim.GetAttribute("info:mdl:sourceAsset")
            and prim.GetAttribute("info:mdl:sourceAsset").HasAuthoredValueOpinion()
        ]
        result.require(not mdl_paths, f"Excavator still depends on non-portable MDL assets: {mdl_paths}")

    truck = _open(assets_root / "komatsu_hd785/haul_truck_rigged.usda", result)
    if truck:
        _check_material_bindings(truck, "rigged truck", result)
        _check_robot(truck, TRUCK_ROOT, TRUCK_LINKS, TRUCK_JOINTS, "Wheeled", result)
        for name, path in zip(TRUCK_JOINT_NAMES, TRUCK_JOINTS):
            prim = truck.GetPrimAtPath(path)
            expected = TRUCK_MAX_VELOCITY_DEG_S[name]
            actual = prim.GetAttribute("physxJoint:maxJointVelocity").Get()
            result.require(
                actual is not None and math.isclose(actual, expected, rel_tol=1e-5),
                f"Bad max velocity: {path}",
            )
            result.require(
                prim.GetAttribute("state:angular:physics:position").Get() == 0.0,
                f"Non-zero authored joint position: {path}",
            )
            result.require(
                prim.GetAttribute("state:angular:physics:velocity").Get() == 0.0,
                f"Non-zero authored joint velocity: {path}",
            )
            drive = UsdPhysics.DriveAPI(prim, "angular")
            max_force = drive.GetMaxForceAttr().Get()
            result.require(max_force is not None and 0.0 < max_force < float("inf"), f"Bad drive max force: {path}")
            if PhysxSchema is not None:
                result.require(bool(PhysxSchema.PhysxJointAPI(prim)), f"PhysxJointAPI missing on {path}")
                result.require(bool(PhysxSchema.JointStateAPI(prim, "angular")), f"JointStateAPI missing on {path}")

    kinematic = _open(assets_root / "komatsu_hd785/haul_truck_kinematic.usd", result)
    if kinematic:
        _check_material_bindings(kinematic, "kinematic truck", result)
        result.require(
            not any(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in kinematic.Traverse()),
            "The compatibility truck unexpectedly became a rigid body",
        )

    stone = _open(assets_root / "props/stone_unit.usda", result)
    if stone:
        mesh = UsdGeom.Mesh(stone.GetPrimAtPath("/Stone/mesh"))
        result.require(bool(mesh), "Stone mesh is missing")
        if mesh:
            result.require(bool(mesh.GetNormalsAttr().Get()), "Stone normals are missing")
            result.require(
                mesh.GetPrim().GetAttribute("physics:approximation").Get() == "convexHull",
                "Stone collider changed",
            )
            result.require(
                bool(UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0]),
                "Stone material is missing",
            )
            physics_targets = mesh.GetPrim().GetRelationship("material:binding:physics").GetTargets()
            result.require(
                tuple(map(str, physics_targets)) == ("/Stone/PhysicsMaterial",),
                "Stone physics material is missing",
            )
        grasp = UsdGeom.BasisCurves(stone.GetPrimAtPath("/Stone/grasp_identifier_01"))
        result.require(bool(grasp), "Stone grasp line is missing")
        if grasp:
            actual_points = tuple(tuple(float(v) for v in point) for point in grasp.GetPointsAttr().Get())
            expected_points = tuple(tuple(float(v) for v in point) for point in STONE_GRASP_POINTS)
            result.require(actual_points == expected_points, "Stone grasp line changed")

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=ROOT / "assets")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start-isaac", action="store_true", help="Start SimulationApp before loading USD schemas")
    parser.add_argument("--require-isaac-schemas", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = _check_assets(args.assets_root.resolve(), args.require_isaac_schemas)
    payload = {
        "assets_root": str(args.assets_root.resolve()),
        "checks": result.checks,
        "errors": result.errors,
        "isaac_robot_schema": robot_schema is not None,
        "passed": not result.errors,
        "physx_schema": PhysxSchema is not None,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if SIMULATION_APP is not None:
        SIMULATION_APP.close()
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
