"""Apply deterministic, runtime-safe SimReady authoring to the public assets.

This script intentionally preserves the physics choices used for training.  In
particular, ``stone_unit.usda`` remains a convex-hull collider and
``haul_truck_kinematic.usd`` remains a non-rigid compatibility wrapper.  The
script adds portable materials, metadata, robot relationships, authored joint
state, grasp metadata, and validator-required USD APIs without changing prim
paths or joint names.

Run this with an OpenUSD Python environment::

    python -m tools.assets.author.make_simready --in-place
    python -m tools.assets.author.make_simready --assets-root /path/to/staged/assets --in-place

The second form is the recommended review workflow: author and validate a
staged copy before integrating the resulting USD layers into the repository.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ASSETS_ROOT = ROOT / "assets"


@dataclass(frozen=True)
class EntryPoint:
    relative_path: str
    asset_type: str
    source_file: str
    root_kind: str = Kind.Tokens.component


ENTRY_POINTS = (
    EntryPoint("mathscavator9000/mathscavator9000.usd", "robot", "configuration/mathscavator9000_base.usd"),
    EntryPoint("mathscavator9000/mathscavator9000_runtime.usd", "robot", "mathscavator9000.usd"),
    EntryPoint("komatsu_hd785/haul_truck_kinematic.usd", "asset", "haul_truck.usdz"),
    EntryPoint("komatsu_hd785/haul_truck_rigged.usda", "robot", "haul_truck.usdz"),
    EntryPoint("props/stone_unit.usda", "prop", "stone_unit.usda"),
)

REFERENCE_REWRITES = {
    "mathscavator9000/mathscavator9000_runtime.usd": {"mathscavator9000.usd": "./mathscavator9000.usd"},
    "mathscavator9000/mathscavator9000.usd": {
        "configuration/mathscavator9000_base.usd": "./configuration/mathscavator9000_base.usd",
        "configuration/mathscavator9000_physics.usd": "./configuration/mathscavator9000_physics.usd",
        "configuration/mathscavator9000_sensor.usd": "./configuration/mathscavator9000_sensor.usd",
    },
    "mathscavator9000/configuration/mathscavator9000_physics.usd": {
        "mathscavator9000_base.usd": "./mathscavator9000_base.usd"
    },
    "komatsu_hd785/haul_truck_kinematic.usd": {"haul_truck.usdz": "./haul_truck.usdz"},
    "komatsu_hd785/haul_truck_rigged.usda": {"haul_truck.usdz": "./haul_truck.usdz"},
}

EXCAVATOR_ROOT = "/MathScavator9000_flat_SLDASM"
EXCAVATOR_LINKS = (
    f"{EXCAVATOR_ROOT}/base_link",
    f"{EXCAVATOR_ROOT}/base_chassis_link",
    f"{EXCAVATOR_ROOT}/chassis_boom_link",
    f"{EXCAVATOR_ROOT}/boom_stick_link",
    f"{EXCAVATOR_ROOT}/stick_bucket_link",
)
EXCAVATOR_JOINTS = (
    f"{EXCAVATOR_ROOT}/root_joint",
    f"{EXCAVATOR_ROOT}/joints/base_chassis_joint",
    f"{EXCAVATOR_ROOT}/joints/chassis_boom_joint",
    f"{EXCAVATOR_ROOT}/joints/boom_stick_joint",
    f"{EXCAVATOR_ROOT}/joints/stick_bucket_joint",
)

TRUCK_ROOT = "/HaulTruckRigged"
TRUCK_LINKS = (
    f"{TRUCK_ROOT}/chassis",
    f"{TRUCK_ROOT}/knuckle_l",
    f"{TRUCK_ROOT}/wheel_fl",
    f"{TRUCK_ROOT}/knuckle_r",
    f"{TRUCK_ROOT}/wheel_fr",
    f"{TRUCK_ROOT}/wheel_rl",
    f"{TRUCK_ROOT}/wheel_rr",
    f"{TRUCK_ROOT}/bed",
)
TRUCK_JOINT_NAMES = ("steer_l", "roll_fl", "steer_r", "roll_fr", "roll_rl", "roll_rr", "bed_tilt")
TRUCK_JOINTS = tuple(f"{TRUCK_ROOT}/joints/{name}" for name in TRUCK_JOINT_NAMES)

# UsdPhysics angular joint values are expressed in degrees.
TRUCK_MAX_VELOCITY_DEG_S = {
    "steer_l": 57.29578,
    "steer_r": 57.29578,
    "roll_fl": 802.1409,
    "roll_fr": 802.1409,
    "roll_rl": 802.1409,
    "roll_rr": 802.1409,
    "bed_tilt": 28.64789,
}

STONE_GRASP_POINTS = (
    Gf.Vec3f(-0.39625659, 0.0, 0.0),
    Gf.Vec3f(0.40823954, 0.0, 0.0),
)


def _open_stage(path: Path, *, load=Usd.Stage.LoadAll) -> Usd.Stage:
    stage = Usd.Stage.Open(str(path), load=load)
    if stage is None:
        raise RuntimeError(f"Could not open USD stage: {path}")
    return stage


def _anchor_layer_paths(path: Path, rewrites: dict[str, str]) -> list[str]:
    """Anchor known local composition arcs without changing list-op semantics."""

    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        raise RuntimeError(f"Could not open USD layer: {path}")
    text = layer.ExportToString()
    changed: list[str] = []
    for old, new in rewrites.items():
        old_token = f"@{old}@"
        new_token = f"@{new}@"
        if new_token in text:
            continue
        if old_token not in text:
            raise RuntimeError(f"Expected composition path {old_token!r} was not found in {path}")
        text = text.replace(old_token, new_token)
        changed.append(f"{old} -> {new}")
    if changed:
        with path.open("rb") as stream:
            is_binary_usdc = stream.read(8) == b"PXR-USDC"
        if is_binary_usdc:
            # USDC canonicalizes ``./foo.usd`` to ``foo.usd`` when saved. Small
            # public wrapper/config layers are more useful as reviewable ASCII
            # anyway, and generic ``.usd`` supports either encoding.
            temporary = path.with_name(path.name + ".simready.usda")
            if temporary.exists():
                raise RuntimeError(f"Refusing to replace existing temporary layer: {temporary}")
            ascii_layer = Sdf.Layer.CreateNew(str(temporary))
            if ascii_layer is None or not ascii_layer.ImportFromString(text):
                raise RuntimeError(f"Could not create ASCII replacement layer for {path}")
            ascii_layer.Save()
            temporary.replace(path)
        else:
            if not layer.ImportFromString(text):
                raise RuntimeError(f"Could not import rewritten layer text for {path}")
            layer.Save()
    return changed


def _set_entry_metadata(path: Path, entry: EntryPoint, generated_on: str) -> None:
    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        raise RuntimeError(f"Could not open USD layer: {path}")
    metadata = dict(layer.customLayerData)
    metadata.update(
        {
            "SimReady_Metadata": {},
            "asset_name": path.stem,
            "asset_type": entry.asset_type,
            "source_file": entry.source_file,
            "usd_date_generated": generated_on,
        }
    )
    layer.customLayerData = metadata
    layer.Save()

    stage = _open_stage(path, load=Usd.Stage.LoadNone)
    default_prim = stage.GetDefaultPrim()
    if not default_prim:
        raise RuntimeError(f"Entry point has no default prim: {path}")
    Usd.ModelAPI(default_prim).SetKind(entry.root_kind)
    stage.GetRootLayer().Save()


def _apply_material_binding_apis(stage: Usd.Stage) -> int:
    """Apply MaterialBindingAPI wherever a material-binding relationship exists."""

    authored = 0
    for prim in stage.Traverse():
        has_binding = any(rel.GetName().startswith("material:binding") for rel in prim.GetRelationships())
        if has_binding and not prim.HasAPI(UsdShade.MaterialBindingAPI):
            UsdShade.MaterialBindingAPI.Apply(prim)
            authored += 1
    return authored


def _convert_excavator_materials_to_preview(base_path: Path) -> int:
    """Replace three built-in OmniPBR references with portable PreviewSurface shaders."""

    stage = _open_stage(base_path)
    shader_specs: list[tuple[Sdf.Path, Gf.Vec3f]] = []
    for prim in stage.Traverse():
        source_asset = prim.GetAttribute("info:mdl:sourceAsset")
        if not source_asset or not source_asset.HasAuthoredValueOpinion():
            continue
        if str(source_asset.Get()) != "@OmniPBR.mdl@":
            continue
        color_attr = prim.GetAttribute("inputs:diffuse_color_constant")
        color = color_attr.Get() if color_attr and color_attr.HasAuthoredValueOpinion() else Gf.Vec3f(0.5)
        shader_specs.append((prim.GetPath(), Gf.Vec3f(color)))

    for shader_path, color in shader_specs:
        material_prim = stage.GetPrimAtPath(shader_path.GetParentPath())
        if not material_prim.IsA(UsdShade.Material):
            raise RuntimeError(f"Expected material parent for excavator shader {shader_path}")
        material = UsdShade.Material(material_prim)
        for prop_name in ("outputs:mdl:surface", "outputs:mdl:volume", "outputs:mdl:displacement"):
            material_prim.RemoveProperty(prop_name)
        stage.RemovePrim(shader_path)
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    # These are the source prims behind the instance proxies in the runtime asset.
    for name in ("base_link", "base_chassis_link", "chassis_boom_link", "boom_stick_link", "stick_bucket_link"):
        prim = stage.GetPrimAtPath(f"/visuals/{name}/{name}")
        if not prim or not prim.HasRelationship("material:binding"):
            raise RuntimeError(f"Expected excavator visual material binding at /visuals/{name}/{name}")
        UsdShade.MaterialBindingAPI.Apply(prim)

    stage.GetRootLayer().Save()
    return len(shader_specs)


def _add_applied_schema(prim: Usd.Prim, schema_name: str) -> None:
    """Author a schema token even when the lightweight USD build lacks that plugin."""

    if schema_name not in prim.GetAppliedSchemas():
        prim.AddAppliedSchema(schema_name)


def _set_prepend_targets(prim: Usd.Prim, name: str, targets: tuple[str, ...]) -> None:
    rel = prim.CreateRelationship(name, custom=False)
    rel.ClearTargets(True)
    for target in targets:
        rel.AddTarget(Sdf.Path(target), Usd.ListPositionBackOfPrependList)


def _author_robot_schema(
    stage: Usd.Stage,
    root_path: str,
    links: tuple[str, ...],
    joints: tuple[str, ...],
    robot_type: str,
) -> None:
    root = stage.GetPrimAtPath(root_path)
    if not root:
        raise RuntimeError(f"Robot root does not exist: {root_path}")
    _add_applied_schema(root, "IsaacRobotAPI")
    root.CreateAttribute("isaac:robotType", Sdf.ValueTypeNames.Token, custom=False).Set(robot_type)
    _set_prepend_targets(root, "isaac:physics:robotLinks", links)
    _set_prepend_targets(root, "isaac:physics:robotJoints", joints)

    for path in links:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"Robot link is missing RigidBodyAPI: {path}")
        _add_applied_schema(prim, "IsaacLinkAPI")
    for path in joints:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdPhysics.Joint):
            raise RuntimeError(f"Robot joint is not a UsdPhysics joint: {path}")
        _add_applied_schema(prim, "IsaacJointAPI")


def _make_excavator_simready(runtime_path: Path) -> int:
    stage = _open_stage(runtime_path)
    _author_robot_schema(stage, EXCAVATOR_ROOT, EXCAVATOR_LINKS, EXCAVATOR_JOINTS, "Manipulator")
    count = _apply_material_binding_apis(stage)
    stage.GetRootLayer().Save()
    return count


def _make_rigged_truck_simready(path: Path) -> int:
    stage = _open_stage(path)
    _author_robot_schema(stage, TRUCK_ROOT, TRUCK_LINKS, TRUCK_JOINTS, "Wheeled")
    Usd.ModelAPI(stage.GetPrimAtPath(f"{TRUCK_ROOT}/chassis/source/scene")).SetKind(Kind.Tokens.subcomponent)

    for name, path_string in zip(TRUCK_JOINT_NAMES, TRUCK_JOINTS):
        prim = stage.GetPrimAtPath(path_string)
        _add_applied_schema(prim, "PhysxJointAPI")
        _add_applied_schema(prim, "PhysicsJointStateAPI:angular")
        prim.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
        prim.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
        prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, custom=False).Set(
            TRUCK_MAX_VELOCITY_DEG_S[name]
        )

    count = _apply_material_binding_apis(stage)
    stage.GetRootLayer().Save()
    return count


def _make_kinematic_truck_portable(path: Path) -> int:
    stage = _open_stage(path)
    Usd.ModelAPI(stage.GetPrimAtPath("/HaulTruck/geometry")).SetKind(Kind.Tokens.subcomponent)
    count = _apply_material_binding_apis(stage)
    stage.GetRootLayer().Save()
    return count


def _face_normals(mesh: UsdGeom.Mesh) -> Vt.Vec3fArray:
    points = list(mesh.GetPointsAttr().Get())
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    normals: list[Gf.Vec3f] = []
    offset = 0
    for count in counts:
        face = indices[offset : offset + count]
        offset += count
        if count < 3:
            raise RuntimeError(f"Degenerate face on {mesh.GetPath()}")
        a, b, c = (Gf.Vec3f(points[face[i]]) for i in range(3))
        ab = b - a
        ac = c - a
        normal = Gf.Vec3f(
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        normal.Normalize()
        normals.append(normal)
    return Vt.Vec3fArray(normals)


def _make_stone_simready(path: Path) -> None:
    stage = _open_stage(path)
    root = stage.GetPrimAtPath("/Stone")
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Stone/mesh"))
    if not mesh:
        raise RuntimeError("Stone mesh is missing")

    points = mesh.GetPointsAttr().Get()
    mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
    mesh.GetNormalsAttr().Set(_face_normals(mesh))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(0.32, 0.24, 0.18)]))

    # The source asset explicitly represents stone, and the training recipe uses
    # rock density/friction values.  Author those same values as portable defaults;
    # Isaac Lab can continue to override them per scene.
    UsdPhysics.MassAPI.Apply(root).CreateDensityAttr(2500.0)
    physics_material = UsdShade.Material.Define(stage, "/Stone/PhysicsMaterial")
    physics_api = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    physics_api.CreateStaticFrictionAttr(0.90)
    physics_api.CreateDynamicFrictionAttr(0.82)
    physics_api.CreateRestitutionAttr(0.0)

    looks = UsdGeom.Scope.Define(stage, "/Stone/Looks")
    material = UsdShade.Material.Define(stage, looks.GetPath().AppendChild("StoneMaterial"))
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("PreviewSurface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.32, 0.24, 0.18))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.88)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    binding_api = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding_api.Bind(material)
    physics_binding = mesh.GetPrim().CreateRelationship("material:binding:physics", custom=False)
    physics_binding.SetTargets([physics_material.GetPath()])

    grasp = UsdGeom.BasisCurves.Define(stage, "/Stone/grasp_identifier_01")
    grasp.CreateTypeAttr(UsdGeom.Tokens.linear)
    grasp.CreateCurveVertexCountsAttr(Vt.IntArray([2]))
    grasp.CreatePointsAttr(Vt.Vec3fArray(STONE_GRASP_POINTS))
    grasp.CreateWidthsAttr(Vt.FloatArray([0.015]))
    grasp.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    grasp.CreatePurposeAttr(UsdGeom.Tokens.guide)
    grasp.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(0.1, 0.85, 0.2)]))
    grasp.GetExtentAttr().Set(UsdGeom.Boundable.ComputeExtentFromPlugins(grasp, Usd.TimeCode.Default()))

    # Convex hull is retained deliberately: it is the collision representation
    # used by the published training recipe and changing it would alter roll/pile
    # dynamics. This is recorded as a profile exception in
    # assets/simready/VALIDATION.md.
    approximation = mesh.GetPrim().GetAttribute("physics:approximation").Get()
    if approximation != "convexHull":
        raise RuntimeError(f"Expected training-compatible stone collider, found {approximation!r}")
    stage.GetRootLayer().Save()


def author_assets(assets_root: Path, generated_on: str) -> dict[str, object]:
    assets_root = assets_root.resolve()
    missing = [entry.relative_path for entry in ENTRY_POINTS if not (assets_root / entry.relative_path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing expected asset entry points below {assets_root}: {missing}")

    for entry in ENTRY_POINTS:
        _set_entry_metadata(assets_root / entry.relative_path, entry, generated_on)

    preview_materials = _convert_excavator_materials_to_preview(
        assets_root / "mathscavator9000/configuration/mathscavator9000_base.usd"
    )
    excavator_binding_apis = _make_excavator_simready(assets_root / "mathscavator9000/mathscavator9000_runtime.usd")
    kinematic_binding_apis = _make_kinematic_truck_portable(assets_root / "komatsu_hd785/haul_truck_kinematic.usd")
    rigged_binding_apis = _make_rigged_truck_simready(assets_root / "komatsu_hd785/haul_truck_rigged.usda")
    _make_stone_simready(assets_root / "props/stone_unit.usda")

    # Keep this last. Re-saving a binary USDC layer through some OpenUSD builds
    # canonicalizes ``./foo.usd`` back to ``foo.usd`` even though the paths are
    # equivalent. The Foundation AA.001 validator requires the explicit prefix.
    repathed: dict[str, list[str]] = {}
    for relative_path, rewrites in REFERENCE_REWRITES.items():
        repathed[relative_path] = _anchor_layer_paths(assets_root / relative_path, rewrites)

    return {
        "assets_root": str(assets_root),
        "generated_on": generated_on,
        "repathed": repathed,
        "excavator_preview_materials": preview_materials,
        "material_binding_apis": {
            "excavator_runtime_overrides": excavator_binding_apis,
            "haul_truck_kinematic": kinematic_binding_apis,
            "haul_truck_rigged": rigged_binding_apis,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--generated-on", default=date.today().isoformat(), help="ISO date stored in SimReady metadata")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Acknowledge that the selected asset tree will be modified.",
    )
    args = parser.parse_args()
    if not args.in_place:
        parser.error("SimReady authoring modifies USD files; pass --in-place to continue")
    return args


def main() -> int:
    args = parse_args()
    result = author_assets(args.assets_root, args.generated_on)
    print("SimReady authoring completed")
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
