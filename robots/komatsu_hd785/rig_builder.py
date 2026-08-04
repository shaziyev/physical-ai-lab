"""Author an articulated haul truck from the read-only visual haul-truck asset.

The shipped ``assets/komatsu_hd785/haul_truck_kinematic.usd`` is a single
kinematic body: the six tyres and the dump body are collision shapes welded to
one root, so the truck can neither drive nor dump. This tool writes a *new* asset,
``assets/komatsu_hd785/haul_truck_rigged.usda``, that re-composes the same source
geometry into a PhysX articulation:

    chassis --steer_l--> knuckle_l --roll_l--> wheel_fl   (1 tyre)
            --steer_r--> knuckle_r --roll_r--> wheel_fr   (1 tyre)
            --roll_rl-----------------------> wheel_rl    (2 tyres, dual)
            --roll_rr-----------------------> wheel_rr    (2 tyres, dual)
            --bed_tilt----------------------> bed

Neither ``assets/komatsu_hd785/haul_truck.usdz`` nor
``assets/komatsu_hd785/haul_truck_kinematic.usd`` is modified. The source
``.usdz`` stays the single copy of the geometry; this
asset only adds composition arcs, so it is a few tens of kilobytes.

Every dimension (axle positions, rolling radius, hinge location, link extents)
is measured from the source asset at build time rather than hard-coded, and the
build finishes by asserting that each re-parented subtree still lands in
exactly the same place it occupies in the original asset.

Runs on plain Python with ``usd-core`` -- Isaac is not required::

    python -m tools.assets.author.build_komatsu_hd785_rig --publish
    python -m tools.assets.author.build_komatsu_hd785_rig --check
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[2]
SOURCE_WRAPPER = ROOT / "assets" / "komatsu_hd785" / "haul_truck_kinematic.usd"
SOURCE_GEOMETRY = ROOT / "assets" / "komatsu_hd785" / "haul_truck.usdz"
DEFAULT_OUTPUT = ROOT / "assets" / "komatsu_hd785" / "haul_truck_rigged.usda"

# Prim paths inside the two source layers.  ``WRAPPER_MODEL_ROOT`` is the path
# in the composed ``haul_truck_kinematic.usd`` stage that all measurements are
# taken in;
# ``GEOMETRY_MODEL_ROOT`` is the equivalent path inside the raw ``.usdz``, which
# is what the new asset's reference arcs target.
WRAPPER_GEOMETRY = "/HaulTruck/geometry"
WRAPPER_MODEL_ROOT = f"{WRAPPER_GEOMETRY}/Meshes/Sketchfab_model/Collada_visual_scene_group/Komatsu_hd785_7"
GEOMETRY_DEFAULT_PRIM = "/scene"
GEOMETRY_MODEL_ROOT = f"{GEOMETRY_DEFAULT_PRIM}/Meshes/Sketchfab_model/Collada_visual_scene_group/Komatsu_hd785_7"
GEOMETRY_MATERIALS = f"{GEOMETRY_DEFAULT_PRIM}/Materials"

ROOT_PRIM = "HaulTruckRigged"

# Source groups that move with the dump body and the tyres.  Everything else in
# the model stays on the chassis.
BED_GROUP = "Ladle"
TYRE_GROUP = "Wheels"
WHEEL_TRIM_GROUP = "Wheels_details"

# Collision inputs, kept identical to the shipped asset's choice of load-bearing
# meshes.  Tyres switch to a convex hull: the hull of a tyre mesh is a smooth
# barrel that rolls, whereas a decomposition of the same mesh yields dozens of
# facets that make rolling lumpy and cost far more to cook.
CHASSIS_COLLIDER_GROUPS = ("Main", "Suspension")
CHASSIS_COLLIDER_APPROXIMATION = "convexDecomposition"
BED_COLLIDER_APPROXIMATION = "convexDecomposition"
TYRE_COLLIDER_APPROXIMATION = "convexHull"

# Tyre collider style. A convex hull of the tyre mesh is *not* round: PhysX cooks
# it down to a vertex budget, leaving a polygon that the truck rides over, which
# excites its bounce mode. An analytic cylinder aligned with the axle is exactly
# round, so it rolls without periodic excitation.
TYRE_COLLIDER_STYLES = ("cylinder", "hull")

# How much of the visual model gets collision.
#   "full"        - every visible mesh, so collision matches what is rendered.
#   "loadbearing" - only the dump body, chassis and suspension, matching the
#                   shipped haul_truck_kinematic.usd. Cheaper to cook and simulate, but the
#                   cab, engine deck, stairs, mirrors and lamps are then things
#                   you can see and drive straight through.
COLLISION_COVERAGE_MODES = ("full", "loadbearing")

# Approximation for the mesh colliders (the tyres always use analytic cylinders).
# A convex decomposition fills concavities: it makes the open dump body a solid
# block and the cab a lump, so collision sits far outside the rendered surface.
# "sdf" builds a signed distance field from the triangles instead, which PhysX 5
# supports for dynamic bodies and which follows concave geometry.
MESH_APPROXIMATIONS = ("sdf", "convexDecomposition", "convexHull")

# A wheel trim piece (hub cap, wheel nut, rim rib) belongs to the wheel station
# it sits next to.  The pieces on the vehicle centreline are the axle/differential
# housing and stay with the chassis.
WHEEL_TRIM_SIDE_THRESHOLD_M = 0.8

# --- Mass properties ------------------------------------------------------
# Komatsu HD785-7: ~51 t empty operating mass, 91 t rated payload.  The split
# below sums to 51.7 t.  The chassis and dump-body inertias are box estimates
# from the measured extents, and the chassis centre of mass is placed to give a
# 48 % front / 52 % rear unladen axle split (the published figure for this
# class).  Without an explicit centre of mass PhysX would derive one from the
# ``Main`` + ``Suspension`` hulls alone, which sit far forward and would leave
# the drive axle almost unloaded.
CHASSIS_MASS_KG = 34_000.0
BED_MASS_KG = 11_000.0
FRONT_STATION_MASS_KG = 1_100.0
REAR_STATION_MASS_KG = 2_200.0
KNUCKLE_MASS_KG = 60.0
KNUCKLE_INERTIA = (8.0, 8.0, 8.0)
CHASSIS_FRONT_AXLE_LOAD_FRACTION = 0.48
CHASSIS_COM_HEIGHT_M = 2.0

# --- Joint travel ---------------------------------------------------------
STEER_LIMIT_DEG = 35.0
BED_TILT_LIMIT_DEG = 48.0

# --- Drive gains ----------------------------------------------------------
# UsdPhysics angular drives are specified per *degree*, while Isaac Lab actuator
# configs are per radian.  The values below are authored in the USD convention
# so the raw asset behaves sensibly when opened directly in Isaac Sim;
# ``robots.komatsu_hd785.truck_rig`` restates them per radian for Isaac Lab, which
# overrides them at spawn.  All three are first-pass estimates sized from the
# machine's mass and expected to need tuning against real behaviour.
DEG_PER_RAD = 180.0 / math.pi

# Torque-limited velocity servo: stiffness 0, so the wheel follows a commanded
# speed.  1.5e5 N.m per station is ~0.35 g of tractive effort at 51.7 t.
WHEEL_DRIVE_STIFFNESS_PER_RAD = 0.0
WHEEL_DRIVE_DAMPING_PER_RAD = 2.0e5
WHEEL_DRIVE_MAX_TORQUE_NM = 1.5e5

# Position servo strong enough to hold a steer angle against tyre scrub.
STEER_DRIVE_STIFFNESS_PER_RAD = 4.0e6
STEER_DRIVE_DAMPING_PER_RAD = 4.0e5
STEER_DRIVE_MAX_TORQUE_NM = 2.0e6

# The bed at rest is carried by the joint's lower limit, not by the drive, so
# the drive only has to *lift* a loaded body: ~3e6 N.m with a full payload.
BED_DRIVE_STIFFNESS_PER_RAD = 2.0e7
BED_DRIVE_DAMPING_PER_RAD = 2.0e6
BED_DRIVE_MAX_TORQUE_NM = 1.5e7

WORLD_PLACEMENT_TOLERANCE_M = 1.0e-6


def _matrix(xformable: UsdGeom.Xformable) -> Gf.Matrix4d:
    return xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def _translate(offset) -> Gf.Matrix4d:
    return Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(*(float(value) for value in offset)))


def _aligned_range(cache: UsdGeom.BBoxCache, prim: Usd.Prim) -> Gf.Range3d:
    return cache.ComputeWorldBound(prim).ComputeAlignedRange()


def _center(bounds: Gf.Range3d) -> Gf.Vec3d:
    return (bounds.GetMin() + bounds.GetMax()) / 2.0


def _box_inertia(mass: float, size) -> tuple[float, float, float]:
    x, y, z = (float(value) for value in size)
    factor = float(mass) / 12.0
    return (
        round(factor * (y * y + z * z), 1),
        round(factor * (x * x + z * z), 1),
        round(factor * (x * x + y * y), 1),
    )


def _mesh_points_world(prim: Usd.Prim) -> np.ndarray:
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    matrix = np.asarray(_matrix(UsdGeom.Xformable(prim)), dtype=np.float64).reshape(4, 4)
    return (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]


@dataclass
class WheelStation:
    """One wheel hub: a single tyre up front, a bolted dual pair at the rear."""

    name: str
    axle: str  # "front" or "rear"
    side: str  # "l" or "r"
    origin: Gf.Vec3d
    radius_m: float
    tyres: list[str] = field(default_factory=list)
    trim: list[str] = field(default_factory=list)
    # name / centre / radius / width per tyre, for placing analytic colliders.
    tyre_shapes: list[dict] = field(default_factory=list)

    @property
    def steers(self) -> bool:
        return self.axle == "front"

    @property
    def mass_kg(self) -> float:
        return FRONT_STATION_MASS_KG if self.axle == "front" else REAR_STATION_MASS_KG

    @property
    def knuckle_name(self) -> str:
        return f"knuckle_{self.side}"


@dataclass
class Measurements:
    """Everything the builder needs, derived from the source asset."""

    geometry_world: Gf.Matrix4d
    model_world: Gf.Matrix4d
    tyre_group_world: Gf.Matrix4d
    trim_group_world: Gf.Matrix4d
    stations: list[WheelStation]
    chassis_trim: list[str]
    bed_hinge: Gf.Vec3d
    bed_extent: Gf.Vec3d
    bed_com: Gf.Vec3d
    chassis_extent: Gf.Vec3d
    chassis_com: Gf.Vec3d
    front_axle_y: float
    rear_axle_y: float
    chassis_groups: list[str]
    material_of_prim: dict[str, str]

    @property
    def wheelbase_m(self) -> float:
        return float(self.rear_axle_y - self.front_axle_y)

    @property
    def rolling_radius_m(self) -> float:
        return float(self.stations[0].radius_m)


def measure() -> Measurements:
    """Derive the rig layout from the shipped visual asset (read-only)."""

    stage = Usd.Stage.Open(str(SOURCE_WRAPPER))
    if stage is None:
        raise RuntimeError(f"Unable to open source asset: {SOURCE_WRAPPER}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

    model = stage.GetPrimAtPath(WRAPPER_MODEL_ROOT)
    if not model.IsValid():
        raise RuntimeError(f"Source model root is missing: {WRAPPER_MODEL_ROOT}")

    geometry_world = _matrix(UsdGeom.Xformable(stage.GetPrimAtPath(WRAPPER_GEOMETRY)))
    model_world = _matrix(UsdGeom.Xformable(model))
    tyre_group = stage.GetPrimAtPath(f"{WRAPPER_MODEL_ROOT}/{TYRE_GROUP}")
    trim_group = stage.GetPrimAtPath(f"{WRAPPER_MODEL_ROOT}/{WHEEL_TRIM_GROUP}")
    tyre_group_world = _matrix(UsdGeom.Xformable(tyre_group))
    trim_group_world = _matrix(UsdGeom.Xformable(trim_group))

    # --- wheel stations, grouped by axle and side -------------------------
    tyres = {}
    tyre_sizes = {}
    for prim in tyre_group.GetChildren():
        bounds = _aligned_range(cache, prim)
        tyres[prim.GetName()] = _center(bounds)
        tyre_sizes[prim.GetName()] = bounds.GetMax() - bounds.GetMin()
    if len(tyres) != 6:
        raise RuntimeError(f"Expected 6 tyre meshes under {TYRE_GROUP}, found {len(tyres)}")

    # The truck's forward direction is -Y and up is +Z, so left is +X (which
    # also puts the cab on the left, as on the real machine).
    front_ys = [c[1] for c in tyres.values() if c[1] < 0.0]
    rear_ys = [c[1] for c in tyres.values() if c[1] >= 0.0]
    front_axle_y = float(np.mean(front_ys))
    rear_axle_y = float(np.mean(rear_ys))

    grouped: dict[tuple[str, str], list[str]] = {}
    for name, center in tyres.items():
        axle = "front" if center[1] < 0.0 else "rear"
        side = "l" if center[0] > 0.0 else "r"
        grouped.setdefault((axle, side), []).append(name)

    stations: list[WheelStation] = []
    for axle in ("front", "rear"):
        for side in ("l", "r"):
            members = grouped.get((axle, side))
            if not members:
                raise RuntimeError(f"No tyre found for the {axle}-{side} wheel station")
            # Order outer tyre first for readability.
            members.sort(key=lambda name: -abs(float(tyres[name][0])))
            centers = [tyres[name] for name in members]
            radius = float(np.mean([c[2] for c in centers]))
            axle_y = front_axle_y if axle == "front" else rear_axle_y
            origin = Gf.Vec3d(float(np.mean([c[0] for c in centers])), axle_y, radius)
            stations.append(
                WheelStation(
                    name=f"wheel_{axle[0]}{side}",
                    axle=axle,
                    side=side,
                    origin=origin,
                    radius_m=radius,
                    tyres=members,
                    tyre_shapes=[
                        {
                            "name": name,
                            "offset": Gf.Vec3d(tyres[name]) - origin,
                            # The tyre is a disc: its diameter is the vertical
                            # extent, its width the extent along the axle.
                            "radius_m": 0.5 * float(tyre_sizes[name][2]),
                            "width_m": float(tyre_sizes[name][0]),
                        }
                        for name in members
                    ],
                )
            )

    # --- wheel trim pieces ------------------------------------------------
    chassis_trim: list[str] = []
    for prim in trim_group.GetChildren():
        center = _center(_aligned_range(cache, prim))
        if abs(float(center[0])) <= WHEEL_TRIM_SIDE_THRESHOLD_M:
            chassis_trim.append(prim.GetName())
            continue
        side = "l" if center[0] > 0.0 else "r"
        axle = "front" if abs(center[1] - front_axle_y) < abs(center[1] - rear_axle_y) else "rear"
        station = next(s for s in stations if s.axle == axle and s.side == side)
        station.trim.append(prim.GetName())

    # --- dump-body hinge --------------------------------------------------
    # The asset has no hinge lug geometry, so the hinge is derived: it sits on
    # the centreline at the rear-most extent of the chassis, tucked up against
    # the underside of the bed at that station -- which is where the trunnion
    # is on the real machine.
    bed = stage.GetPrimAtPath(f"{WRAPPER_MODEL_ROOT}/{BED_GROUP}")
    bed_bounds = _aligned_range(cache, bed)
    chassis_groups = [
        child.GetName()
        for child in model.GetChildren()
        if child.GetName() not in {BED_GROUP, TYRE_GROUP, WHEEL_TRIM_GROUP}
    ]
    chassis_bounds = Gf.Range3d()
    for name in chassis_groups:
        chassis_bounds.UnionWith(_aligned_range(cache, stage.GetPrimAtPath(f"{WRAPPER_MODEL_ROOT}/{name}")))
    hinge_y = float(chassis_bounds.GetMax()[1])

    bed_points = _mesh_points_world(
        stage.GetPrimAtPath(f"{WRAPPER_MODEL_ROOT}/{BED_GROUP}/defaultMaterial/defaultMaterial")
    )
    near_hinge = bed_points[np.abs(bed_points[:, 1] - hinge_y) < 0.25]
    if not len(near_hinge):
        raise RuntimeError(f"No dump-body geometry near the derived hinge station y={hinge_y:.3f}")
    hinge = Gf.Vec3d(0.0, hinge_y, float(near_hinge[:, 2].min()))

    bed_com_world = bed_points.mean(axis=0)
    bed_com = Gf.Vec3d(0.0, float(bed_com_world[1] - hinge[1]), float(bed_com_world[2] - hinge[2]))

    chassis_com = Gf.Vec3d(
        0.0,
        round(rear_axle_y - CHASSIS_FRONT_AXLE_LOAD_FRACTION * (rear_axle_y - front_axle_y), 4),
        CHASSIS_COM_HEIGHT_M,
    )

    # --- material bindings of every subtree that gets re-parented ---------
    # Referencing a prim from deep inside the .usdz drops bindings that point
    # outside the referenced subtree, so each re-parented mesh is rebound by
    # name against the material scope this asset pulls in at /Looks.
    material_of_prim: dict[str, str] = {}
    reparented = [f"{WRAPPER_MODEL_ROOT}/{BED_GROUP}"]
    reparented += [f"{WRAPPER_MODEL_ROOT}/{TYRE_GROUP}/{name}" for name in tyres]
    reparented += [f"{WRAPPER_MODEL_ROOT}/{WHEEL_TRIM_GROUP}/{p.GetName()}" for p in trim_group.GetChildren()]
    for subtree in reparented:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(subtree)):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            targets = UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel().GetTargets()
            if len(targets) != 1:
                raise RuntimeError(f"Expected exactly one material binding on {prim.GetPath()}")
            material_of_prim[str(prim.GetPath())[len(WRAPPER_MODEL_ROOT) + 1 :]] = targets[0].name

    return Measurements(
        geometry_world=geometry_world,
        model_world=model_world,
        tyre_group_world=tyre_group_world,
        trim_group_world=trim_group_world,
        stations=stations,
        chassis_trim=chassis_trim,
        bed_hinge=hinge,
        bed_extent=bed_bounds.GetMax() - bed_bounds.GetMin(),
        bed_com=bed_com,
        chassis_extent=chassis_bounds.GetMax() - chassis_bounds.GetMin(),
        chassis_com=chassis_com,
        front_axle_y=front_axle_y,
        rear_axle_y=rear_axle_y,
        chassis_groups=chassis_groups,
        material_of_prim=material_of_prim,
    )


def _geometry_reference_path(output: Path) -> str:
    """Path to the source geometry relative to the generated asset."""

    return Path(os.path.relpath(SOURCE_GEOMETRY, output.parent)).as_posix()


def _reference(stage: Usd.Stage, path: str, source_prim: str, geometry_asset: str) -> Usd.Prim:
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    prim.GetReferences().AddReference(geometry_asset, Sdf.Path(source_prim))
    if not prim.GetChildren() and not prim.GetAuthoredPropertyNames():
        raise RuntimeError(f"Reference to {source_prim} in {SOURCE_GEOMETRY.name} composed nothing at {path}")
    return prim


def _bake(stage: Usd.Stage, path: str, source_parent_world: Gf.Matrix4d, link_origin) -> str:
    """Author the transform that carries a re-parented subtree back into place.

    ``link_origin`` is the link's pure-translation frame.  A subtree referenced
    from the ``.usdz`` brings only its own local transform, so the accumulated
    transform of everything that used to sit above it is restored here.
    """

    prim = UsdGeom.Xform.Define(stage, path)
    matrix = source_parent_world * _translate(link_origin).GetInverse()
    prim.AddTransformOp().Set(matrix)
    return path


def _rigid_body(
    stage: Usd.Stage,
    path: str,
    origin,
    mass_kg: float,
    *,
    center_of_mass=None,
    diagonal_inertia=None,
) -> Usd.Prim:
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*(float(value) for value in origin)))
    prim = xform.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(float(mass_kg))
    if center_of_mass is not None:
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*(float(value) for value in center_of_mass)))
    if diagonal_inertia is not None:
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(value) for value in diagonal_inertia)))
        mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    return prim


def _cylinder_collider(stage: Usd.Stage, path: str, shape: dict) -> None:
    """Author an exactly round, invisible tyre collider aligned with the axle.

    A convex hull of the tyre mesh is cooked down to a vertex budget and ends up
    a polygon; the truck then rides over its flats and rings its own bounce mode.
    A cylinder has no flats at all.
    """

    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateAxisAttr("X")
    cylinder.CreateRadiusAttr(float(shape["radius_m"]))
    cylinder.CreateHeightAttr(float(shape["width_m"]))
    radius, half = float(shape["radius_m"]), 0.5 * float(shape["width_m"])
    cylinder.CreateExtentAttr([Gf.Vec3f(-half, -radius, -radius), Gf.Vec3f(half, radius, radius)])
    cylinder.AddTranslateOp().Set(Gf.Vec3d(shape["offset"]))
    # Collision-only: PhysX still uses an invisible prim, the renderer does not.
    UsdGeom.Imageable(cylinder).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())


def _collider(stage: Usd.Stage, mesh_path: str, approximation: str) -> None:
    prim = stage.OverridePrim(mesh_path)
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)


def _rebind_materials(stage: Usd.Stage, subtree_root: str, source_key_prefix: str, materials: dict[str, str]) -> None:
    """Restore bindings on a re-parented subtree against this asset's /Looks."""

    looks = f"/{ROOT_PRIM}/Looks"
    matched = 0
    for key, material_name in materials.items():
        # Match on a whole path component, so "WheelDetail1" does not also claim
        # the meshes under "WheelDetail10".
        if key != source_key_prefix and not key.startswith(source_key_prefix + "/"):
            continue
        matched += 1
        relative = key[len(source_key_prefix) :].lstrip("/")
        mesh_path = f"{subtree_root}/{relative}" if relative else subtree_root
        material = UsdShade.Material(stage.GetPrimAtPath(f"{looks}/{material_name}"))
        if not material:
            raise RuntimeError(f"Material {looks}/{material_name} is missing for {mesh_path}")
        UsdShade.MaterialBindingAPI.Apply(stage.OverridePrim(mesh_path)).Bind(material)
    if not matched:
        raise RuntimeError(f"No source mesh bindings found under {source_key_prefix!r}")


def _revolute_joint(
    stage: Usd.Stage,
    path: str,
    body0: str,
    body1: str,
    axis: str,
    local_pos0,
    local_pos1=(0.0, 0.0, 0.0),
    *,
    limits: tuple[float, float] | None = None,
    frame_rotation: Gf.Quatf | None = None,
) -> UsdPhysics.RevoluteJoint:
    joint = UsdPhysics.RevoluteJoint.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
    joint.CreateAxisAttr(axis)
    joint.CreateLocalPos0Attr(Gf.Vec3f(*(float(value) for value in local_pos0)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(*(float(value) for value in local_pos1)))
    # Rotating both joint frames identically leaves the rest pose untouched and
    # only relabels which way the axis points.
    rotation = frame_rotation if frame_rotation is not None else Gf.Quatf(1.0, 0.0, 0.0, 0.0)
    joint.CreateLocalRot0Attr(rotation)
    joint.CreateLocalRot1Attr(rotation)
    if limits is not None:
        joint.CreateLowerLimitAttr(float(limits[0]))
        joint.CreateUpperLimitAttr(float(limits[1]))
    return joint


def _angular_drive(
    joint: UsdPhysics.RevoluteJoint,
    stiffness_per_rad: float,
    damping_per_rad: float,
    max_torque_nm: float,
) -> None:
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    # UsdPhysics angular drive gains are per degree; the constants are per radian.
    drive.CreateStiffnessAttr(float(stiffness_per_rad) / DEG_PER_RAD)
    drive.CreateDampingAttr(float(damping_per_rad) / DEG_PER_RAD)
    drive.CreateMaxForceAttr(float(max_torque_nm))
    drive.CreateTargetPositionAttr(0.0)
    drive.CreateTargetVelocityAttr(0.0)


def _filter_pair(stage: Usd.Stage, prim_path: str, other_path: str) -> None:
    api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(prim_path))
    relationship = api.CreateFilteredPairsRel()
    targets = list(relationship.GetTargets())
    targets.append(Sdf.Path(other_path))
    relationship.SetTargets(targets)


def build(
    measurements: Measurements,
    output: Path,
    tyre_collider: str = "cylinder",
    collision_coverage: str = "full",
    mesh_approximation: str = "sdf",
) -> Usd.Stage:
    if tyre_collider not in TYRE_COLLIDER_STYLES:
        raise ValueError(f"tyre_collider must be one of {TYRE_COLLIDER_STYLES}, got {tyre_collider!r}")
    if mesh_approximation not in MESH_APPROXIMATIONS:
        raise ValueError(f"mesh_approximation must be one of {MESH_APPROXIMATIONS}, got {mesh_approximation!r}")
    if collision_coverage not in COLLISION_COVERAGE_MODES:
        raise ValueError(f"collision_coverage must be one of {COLLISION_COVERAGE_MODES}, got {collision_coverage!r}")
    geometry_asset = _geometry_reference_path(output)
    stage = Usd.Stage.CreateNew(str(output))
    stage.SetMetadata("metersPerUnit", 1.0)
    stage.SetMetadata("kilogramsPerUnit", 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, f"/{ROOT_PRIM}").GetPrim()
    stage.SetDefaultPrim(root)
    # A floating-base articulation: the root carries no body of its own, so the
    # chassis becomes the free base link.
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.SetDocumentation(
        "Articulated Komatsu HD785-class haul truck. 7 DOF: 4 wheel roll, "
        "2 front steer, 1 dump-body tilt. Generated by robots/komatsu_hd785/rig_builder.py "
        "from assets/komatsu_hd785/haul_truck_kinematic.usd; geometry is referenced, not copied."
    )

    # Material scope for every subtree that gets re-parented out of the model.
    _reference(stage, f"/{ROOT_PRIM}/Looks", GEOMETRY_MATERIALS, geometry_asset)

    chassis_path = f"/{ROOT_PRIM}/chassis"
    bed_path = f"/{ROOT_PRIM}/bed"

    # --- chassis ----------------------------------------------------------
    # The chassis references the whole source scene and deactivates the three
    # groups that become their own bodies.  Keeping the reference whole means
    # every chassis mesh keeps its original material binding untouched.
    _rigid_body(
        stage,
        chassis_path,
        (0.0, 0.0, 0.0),
        CHASSIS_MASS_KG,
        center_of_mass=measurements.chassis_com,
        diagonal_inertia=_box_inertia(CHASSIS_MASS_KG, measurements.chassis_extent),
    )
    chassis_source = _bake(stage, f"{chassis_path}/source", measurements.geometry_world, (0.0, 0.0, 0.0))
    _reference(stage, f"{chassis_source}/scene", GEOMETRY_DEFAULT_PRIM, geometry_asset)
    chassis_model = f"{chassis_source}/scene" + GEOMETRY_MODEL_ROOT[len(GEOMETRY_DEFAULT_PRIM) :]
    for group in (BED_GROUP, TYRE_GROUP, WHEEL_TRIM_GROUP):
        stage.OverridePrim(f"{chassis_model}/{group}").SetActive(False)
    approximation = mesh_approximation
    if collision_coverage == "full":
        # Every visible chassis mesh, so nothing renders without collision behind
        # it. The Ladle / Wheels / Wheels_details subtrees are deactivated above,
        # so traversal cannot reach them here.
        for prim in Usd.PrimRange(stage.GetPrimAtPath(chassis_model)):
            if prim.IsA(UsdGeom.Mesh):
                _collider(stage, str(prim.GetPath()), approximation)
    else:
        for group in CHASSIS_COLLIDER_GROUPS:
            _collider(stage, f"{chassis_model}/{group}/defaultMaterial/defaultMaterial", approximation)

    # Axle/differential trim sits on the centreline and stays with the chassis.
    if measurements.chassis_trim:
        chassis_trim_root = _bake(stage, f"{chassis_path}/axle_trim", measurements.trim_group_world, (0.0, 0.0, 0.0))
        for name in measurements.chassis_trim:
            _reference(
                stage,
                f"{chassis_trim_root}/{name}",
                f"{GEOMETRY_MODEL_ROOT}/{WHEEL_TRIM_GROUP}/{name}",
                geometry_asset,
            )
            _rebind_materials(
                stage,
                f"{chassis_trim_root}/{name}",
                f"{WHEEL_TRIM_GROUP}/{name}",
                measurements.material_of_prim,
            )
            approximation = mesh_approximation
    if collision_coverage == "full":
        for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{chassis_trim_root}/{name}")):
            if prim.IsA(UsdGeom.Mesh):
                _collider(stage, str(prim.GetPath()), approximation)

    # --- dump body --------------------------------------------------------
    _rigid_body(
        stage,
        bed_path,
        measurements.bed_hinge,
        BED_MASS_KG,
        center_of_mass=measurements.bed_com,
        diagonal_inertia=_box_inertia(BED_MASS_KG, measurements.bed_extent),
    )
    bed_source = _bake(stage, f"{bed_path}/source", measurements.model_world, measurements.bed_hinge)
    _reference(stage, f"{bed_source}/{BED_GROUP}", f"{GEOMETRY_MODEL_ROOT}/{BED_GROUP}", geometry_asset)
    _rebind_materials(stage, f"{bed_source}/{BED_GROUP}", BED_GROUP, measurements.material_of_prim)
    _collider(stage, f"{bed_source}/{BED_GROUP}/defaultMaterial/defaultMaterial", mesh_approximation)

    # --- wheel stations ---------------------------------------------------
    for station in measurements.stations:
        station_path = f"/{ROOT_PRIM}/{station.name}"
        _rigid_body(stage, station_path, station.origin, station.mass_kg)

        tyre_root = _bake(stage, f"{station_path}/tyres", measurements.tyre_group_world, station.origin)
        for tyre in station.tyres:
            _reference(stage, f"{tyre_root}/{tyre}", f"{GEOMETRY_MODEL_ROOT}/{TYRE_GROUP}/{tyre}", geometry_asset)
            _rebind_materials(stage, f"{tyre_root}/{tyre}", f"{TYRE_GROUP}/{tyre}", measurements.material_of_prim)
            if tyre_collider == "hull":
                _collider(stage, f"{tyre_root}/{tyre}/defaultMaterial/defaultMaterial", TYRE_COLLIDER_APPROXIMATION)
        if tyre_collider == "cylinder":
            for shape in station.tyre_shapes:
                _cylinder_collider(stage, f"{station_path}/collision_{shape['name']}", shape)

        if station.trim:
            trim_root = _bake(stage, f"{station_path}/trim", measurements.trim_group_world, station.origin)
            for name in station.trim:
                _reference(
                    stage,
                    f"{trim_root}/{name}",
                    f"{GEOMETRY_MODEL_ROOT}/{WHEEL_TRIM_GROUP}/{name}",
                    geometry_asset,
                )
                _rebind_materials(
                    stage,
                    f"{trim_root}/{name}",
                    f"{WHEEL_TRIM_GROUP}/{name}",
                    measurements.material_of_prim,
                )

        if station.steers:
            _rigid_body(
                stage,
                f"/{ROOT_PRIM}/{station.knuckle_name}",
                station.origin,
                KNUCKLE_MASS_KG,
                center_of_mass=(0.0, 0.0, 0.0),
                diagonal_inertia=KNUCKLE_INERTIA,
            )

    # --- joints -----------------------------------------------------------
    joints_scope = f"/{ROOT_PRIM}/joints"
    UsdGeom.Scope.Define(stage, joints_scope)

    for station in measurements.stations:
        station_path = f"/{ROOT_PRIM}/{station.name}"
        if station.steers:
            knuckle_path = f"/{ROOT_PRIM}/{station.knuckle_name}"
            # Steer about +Z: a positive angle turns the wheel toward +X, which
            # is the truck's left, so positive steer is a left turn.
            steer = _revolute_joint(
                stage,
                f"{joints_scope}/steer_{station.side}",
                chassis_path,
                knuckle_path,
                "Z",
                station.origin,
                limits=(-STEER_LIMIT_DEG, STEER_LIMIT_DEG),
            )
            _angular_drive(steer, STEER_DRIVE_STIFFNESS_PER_RAD, STEER_DRIVE_DAMPING_PER_RAD, STEER_DRIVE_MAX_TORQUE_NM)
            roll_parent, roll_local_pos0 = knuckle_path, (0.0, 0.0, 0.0)
        else:
            roll_parent, roll_local_pos0 = chassis_path, station.origin

        # Roll about +X: positive wheel speed drives the truck along its -Y
        # forward direction.
        roll = _revolute_joint(
            stage,
            f"{joints_scope}/roll_{station.axle[0]}{station.side}",
            roll_parent,
            station_path,
            "X",
            roll_local_pos0,
        )
        _angular_drive(roll, WHEEL_DRIVE_STIFFNESS_PER_RAD, WHEEL_DRIVE_DAMPING_PER_RAD, WHEEL_DRIVE_MAX_TORQUE_NM)

    # The hinge axis runs along the truck's -X so that a positive tilt raises
    # the front of the body and tips the load out over the tail.
    bed_joint = _revolute_joint(
        stage,
        f"{joints_scope}/bed_tilt",
        chassis_path,
        bed_path,
        "X",
        measurements.bed_hinge,
        limits=(0.0, BED_TILT_LIMIT_DEG),
        frame_rotation=Gf.Quatf(0.0, 0.0, 0.0, 1.0),
    )
    _angular_drive(bed_joint, BED_DRIVE_STIFFNESS_PER_RAD, BED_DRIVE_DAMPING_PER_RAD, BED_DRIVE_MAX_TORQUE_NM)

    # --- collision filtering ---------------------------------------------
    # Explicit pairs rather than relying on articulation self-collision flags,
    # so the asset behaves the same opened directly in Isaac Sim.
    _filter_pair(stage, bed_path, chassis_path)
    for station in measurements.stations:
        station_path = f"/{ROOT_PRIM}/{station.name}"
        _filter_pair(stage, station_path, chassis_path)
        _filter_pair(stage, station_path, bed_path)

    stage.GetRootLayer().Save()
    return stage


def verify(output: Path) -> dict:
    """Assert the rig is structurally sound and geometrically unmoved."""

    original = Usd.Stage.Open(str(SOURCE_WRAPPER))
    rigged = Usd.Stage.Open(str(output))
    if rigged is None:
        raise RuntimeError(f"Unable to open generated asset: {output}")
    time = Usd.TimeCode.Default()
    original_cache = UsdGeom.BBoxCache(time, ["default", "render"])
    rigged_cache = UsdGeom.BBoxCache(time, ["default", "render"])

    root = rigged.GetPrimAtPath(f"/{ROOT_PRIM}")
    if not root.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise RuntimeError("Generated asset has no articulation root")

    bodies = [p for p in rigged.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    joints = [p for p in rigged.Traverse() if p.IsA(UsdPhysics.Joint)]
    colliders = [p for p in rigged.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]

    # PhysX forbids one rigid body inside another.
    body_paths = {str(p.GetPath()) for p in bodies}
    for path in body_paths:
        for other in body_paths:
            if path != other and path.startswith(other + "/"):
                raise RuntimeError(f"Rigid body {path} is nested inside rigid body {other}")

    # Every collider must resolve to exactly one owning body.
    for collider in colliders:
        owners = [p for p in body_paths if str(collider.GetPath()).startswith(p + "/")]
        if len(owners) != 1:
            raise RuntimeError(f"Collider {collider.GetPath()} has {len(owners)} owning rigid bodies")

    # Joint endpoints must exist and be bodies.
    for joint in joints:
        for relationship in ("physics:body0", "physics:body1"):
            targets = joint.GetRelationship(relationship).GetTargets()
            if len(targets) != 1 or str(targets[0]) not in body_paths:
                raise RuntimeError(f"{joint.GetPath()}.{relationship} does not target a rigid body")

    # Geometric parity: every re-parented mesh must still occupy the same world
    # space it does in the shipped asset.
    # A re-parented subtree loses the source group component from its path
    # ("Wheels/Wheel1/..." becomes "<station>/tyres/Wheel1/..."), so each source
    # mesh is registered both with and without its leading group name and the
    # longest matching suffix wins.
    source_lookup: dict[str, list[Usd.Prim]] = {}
    source_count = 0
    for prim in Usd.PrimRange(original.GetPrimAtPath(WRAPPER_MODEL_ROOT)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        source_count += 1
        relative = str(prim.GetPath())[len(WRAPPER_MODEL_ROOT) + 1 :]
        _, _, without_group = relative.partition("/")
        for variant in {relative, without_group} - {""}:
            source_lookup.setdefault(variant, []).append(prim)

    rigged_meshes = [p for p in rigged.Traverse() if p.IsA(UsdGeom.Mesh)]
    if not rigged_meshes:
        raise RuntimeError("Generated asset contains no meshes")
    if len(rigged_meshes) != source_count:
        raise RuntimeError(f"Generated asset has {len(rigged_meshes)} meshes, source has {source_count}")

    worst_error, worst_path = 0.0, ""
    unmatched_materials = []
    for prim in rigged_meshes:
        path = str(prim.GetPath())
        candidates = sorted((k for k in source_lookup if path.endswith("/" + k)), key=len, reverse=True)
        if not candidates:
            raise RuntimeError(f"Generated mesh {path} does not map back to the source asset")
        source_prims = source_lookup[candidates[0]]
        if len(source_prims) != 1:
            raise RuntimeError(f"Generated mesh {path} matches {len(source_prims)} source meshes ambiguously")
        a = _aligned_range(rigged_cache, prim)
        b = _aligned_range(original_cache, source_prims[0])
        error = max(
            max(abs(a.GetMin()[i] - b.GetMin()[i]) for i in range(3)),
            max(abs(a.GetMax()[i] - b.GetMax()[i]) for i in range(3)),
        )
        if error > worst_error:
            worst_error, worst_path = float(error), path
        # Chassis meshes keep the source bindings untouched; only the
        # re-parented subtrees were rebound and can therefore have lost one.
        if "/chassis/source/scene/" not in path:
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if not bound or not bound.GetPrim().IsValid():
                unmatched_materials.append(path)

    if worst_error > WORLD_PLACEMENT_TOLERANCE_M:
        raise RuntimeError(f"Mesh moved by {worst_error:.3e} m at {worst_path} (limit {WORLD_PLACEMENT_TOLERANCE_M})")
    if unmatched_materials:
        raise RuntimeError(
            f"{len(unmatched_materials)} meshes lost their material binding, e.g. {unmatched_materials[0]}"
        )

    total_mass = sum(float(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.0) for p in bodies)
    return {
        "asset": str(output.relative_to(ROOT)).replace("\\", "/"),
        "rigid_bodies": len(bodies),
        "joints": len(joints),
        "dof": len(joints),
        "colliders": len(colliders),
        "meshes": len(rigged_meshes),
        "total_mass_kg": round(total_mass, 1),
        "max_world_placement_error_m": worst_error,
        "size_kb": round(output.stat().st_size / 1024.0, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--publish", action="store_true", help="Replace the tracked public rig asset.")
    parser.add_argument(
        "--tyre-collider",
        "--tyre_collider",
        dest="tyre_collider",
        type=str,
        default="cylinder",
        choices=list(TYRE_COLLIDER_STYLES),
    )
    parser.add_argument(
        "--collision-coverage",
        "--collision_coverage",
        dest="collision_coverage",
        type=str,
        default="full",
        choices=list(COLLISION_COVERAGE_MODES),
    )
    parser.add_argument(
        "--mesh-approximation",
        "--mesh_approximation",
        dest="mesh_approximation",
        type=str,
        default="sdf",
        choices=list(MESH_APPROXIMATIONS),
    )
    parser.add_argument("--check", action="store_true", help="Verify the existing asset without rebuilding.")
    args = parser.parse_args()

    if args.publish and args.output is not None:
        parser.error("--publish and --output are mutually exclusive")
    if not args.check and not args.publish and args.output is None:
        parser.error("choose --check, --publish, or an explicit --output path")

    output = (DEFAULT_OUTPUT if args.publish or args.output is None else args.output).resolve()
    if not args.check:
        measurements = measure()
        print("[rig] measured from", SOURCE_WRAPPER.name)
        print(f"      wheelbase        {measurements.wheelbase_m:.3f} m")
        print(f"      rolling radius   {measurements.rolling_radius_m:.3f} m")
        hinge_x, hinge_y, hinge_z = measurements.bed_hinge
        print(f"      bed hinge        ({hinge_x:.2f}, {hinge_y:.3f}, {hinge_z:.3f})")
        for station in measurements.stations:
            origin_x, origin_y, origin_z = station.origin
            print(
                f"      {station.name:9s} origin=({origin_x:6.3f},{origin_y:6.3f},{origin_z:5.3f}) "
                f"tyres={station.tyres} trim={len(station.trim)}"
            )
        print(f"      chassis trim     {measurements.chassis_trim}")
        if output.exists():
            output.unlink()
        build(measurements, output, args.tyre_collider, args.collision_coverage, args.mesh_approximation)
        print("[rig] wrote", output)

    report = verify(output)
    width = max(len(key) for key in report)
    for key, value in report.items():
        print(f"[rig] {key:<{width}} : {value}")
    print("[rig] PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
