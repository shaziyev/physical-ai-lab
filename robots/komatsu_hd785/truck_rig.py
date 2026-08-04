"""Link names, measured geometry, and drives for the articulated haul truck.

The asset this module describes is ``assets/komatsu_hd785/haul_truck_rigged.usda``, built
by ``tools/assets/author/build_komatsu_hd785_rig.py`` from the same source geometry as the original
kinematic ``haul_truck_kinematic.usd``.  Neither the original asset nor
``robots.komatsu_hd785.truck_motion`` is affected; this is a parallel, drivable
version.

Articulation layout (7 DOF)::

    chassis
      +-- steer_l -> knuckle_l -> roll_fl -> wheel_fl (1 tyre)
      +-- steer_r -> knuckle_r -> roll_fr -> wheel_fr (1 tyre)
      +-- roll_rl -> wheel_rl (2 tyres, bolted dual)
      +-- roll_rr -> wheel_rr (2 tyres, bolted dual)
      +-- bed_tilt -> bed

Sign conventions, all consistent with the truck's -Y forward direction:

* positive wheel joint velocity drives the truck forward;
* positive steer angle turns left (toward +X, the cab side);
* positive bed tilt raises the front of the body and tips the load out the tail.

Everything at module scope is pure Python and NumPy so this module and its tests
import without Isaac; :func:`articulation_cfg` imports Isaac Lab lazily.
"""

from __future__ import annotations

import math

import numpy as np

from robots.mathscavator9000.constants import ASSETS_ROOT, TRUCK_FORWARD_DIRECTION_XY

RIGGED_TRUCK_USD = ASSETS_ROOT / "komatsu_hd785" / "haul_truck_rigged.usda"
RIGGED_TRUCK_ROOT_PRIM = "HaulTruckRigged"

# --- Links ----------------------------------------------------------------
CHASSIS_LINK = "chassis"
BED_LINK = "bed"
KNUCKLE_LINKS = ("knuckle_l", "knuckle_r")
WHEEL_LINKS = ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")
LINK_NAMES = (CHASSIS_LINK, BED_LINK, *KNUCKLE_LINKS, *WHEEL_LINKS)

# --- Joints ---------------------------------------------------------------
STEER_JOINTS = ("steer_l", "steer_r")
WHEEL_JOINTS = ("roll_fl", "roll_fr", "roll_rl", "roll_rr")
BED_JOINT = "bed_tilt"
JOINT_NAMES = (*STEER_JOINTS, *WHEEL_JOINTS, BED_JOINT)

# The two front stations steer; both rear stations are fixed and driven.
STEERED_WHEEL_JOINTS = ("roll_fl", "roll_fr")
DRIVEN_WHEEL_JOINTS = WHEEL_JOINTS

# --- Geometry, measured from the source asset at build time ---------------
# tests/integration/usd/test_truck_rig.py re-derives these from the shipped USD, so they
# cannot drift away from the asset unnoticed.
WHEEL_RADIUS_M = 1.328
WHEELBASE_M = 5.078
FRONT_TRACK_M = 4.138
REAR_TRACK_M = 3.428
BED_HINGE_LOCAL_M = np.array([0.0, 3.306, 2.985], dtype=np.float32)
# Front-top corner of the dump body, in the bed link frame (whose origin is the
# hinge). The hinge itself barely moves when the body tips, so this is the point
# to watch to see a dump actually happen.
BED_FRONT_TOP_LOCAL_M = np.array([0.0, -7.404, 2.922], dtype=np.float32)
FORWARD_DIRECTION_XY = TRUCK_FORWARD_DIRECTION_XY

STEER_LIMIT_RAD = math.radians(35.0)
BED_TILT_LIMIT_RAD = math.radians(48.0)

# --- Mass ----------------------------------------------------------------
# Authored by robots/komatsu_hd785/rig_builder.py; the USD integration tests check these
# against the asset. Komatsu HD785-7 is ~51 t empty, 91 t rated payload.
CHASSIS_MASS_KG = 34_000.0
BED_MASS_KG = 11_000.0
FRONT_STATION_MASS_KG = 1_100.0
REAR_STATION_MASS_KG = 2_200.0
KNUCKLE_MASS_KG = 60.0
KNUCKLE_INERTIA = (8.0, 8.0, 8.0)
LINK_MASS_KG = {
    CHASSIS_LINK: CHASSIS_MASS_KG,
    BED_LINK: BED_MASS_KG,
    "wheel_fl": FRONT_STATION_MASS_KG,
    "wheel_fr": FRONT_STATION_MASS_KG,
    "wheel_rl": REAR_STATION_MASS_KG,
    "wheel_rr": REAR_STATION_MASS_KG,
    KNUCKLE_LINKS[0]: KNUCKLE_MASS_KG,
    KNUCKLE_LINKS[1]: KNUCKLE_MASS_KG,
}
TOTAL_MASS_KG = float(sum(LINK_MASS_KG.values()))

# --- Drive gains, per radian --------------------------------------------
# The USD authors these per degree (the UsdPhysics convention); Isaac Lab
# actuators take them per radian and overwrite the USD values at spawn.  All are
# first-pass estimates sized from the machine's mass and need tuning against
# observed behaviour -- see the notes in robots/komatsu_hd785/rig_builder.py.
WHEEL_DRIVE_STIFFNESS = 0.0
WHEEL_DRIVE_DAMPING = 2.0e5
WHEEL_DRIVE_EFFORT_LIMIT_NM = 1.5e5
WHEEL_MAX_SPEED_RAD_S = 14.0  # ~67 km/h at the measured rolling radius
# Reflected inertia added to the wheel DOFs.  A few percent of the wheel's own
# inertia measurably steadies a heavy articulation without changing its response.
WHEEL_ARMATURE = 100.0

STEER_DRIVE_STIFFNESS = 4.0e6
STEER_DRIVE_DAMPING = 4.0e5
STEER_DRIVE_EFFORT_LIMIT_NM = 2.0e6

BED_DRIVE_STIFFNESS = 2.0e7
BED_DRIVE_DAMPING = 2.0e6
BED_DRIVE_EFFORT_LIMIT_NM = 1.5e7

SOLVER_POSITION_ITERATIONS = 32
SOLVER_VELOCITY_ITERATIONS = 1

# --- Contact properties ---------------------------------------------------
# The generated asset deliberately carries no physics material or collision
# offsets, so that the scene owns them. Left at PhysX defaults the tyres get
# friction 0.5 and auto-sized offsets, and a 51.7 t truck then rests ~30 mm
# inside the ground; these values give it a firm, predictable contact.
TYRE_STATIC_FRICTION = 0.9
TYRE_DYNAMIC_FRICTION = 0.85
TYRE_RESTITUTION = 0.0
CONTACT_OFFSET_M = 0.02
REST_OFFSET_M = 0.0
MAX_DEPENETRATION_VELOCITY_MPS = 5.0

# Undriven wheels still need a little bearing drag, or they freewheel forever.
FREE_WHEEL_DAMPING = 50.0
FREE_WHEEL_EFFORT_LIMIT_NM = 1.0e4

# The real HD785 is a 4x2: only the rear axle drives. Driving all four through
# velocity servos with no differential makes the wheels fight each other.
DRIVEN_AXLES = ("rear", "all")
REAR_WHEEL_JOINTS = ("roll_rl", "roll_rr")
FRONT_WHEEL_JOINTS = ("roll_fl", "roll_fr")


SDF_RESOLUTION = 256

# Convex-decomposition cooking, for the parts that stay convex-approximated.
# shrink_wrap pulls each hull back onto the source surface, which is the single
# biggest reduction in over-fill; the defaults (32 hulls, coarse voxels) leave a
# dump body ~0.25 m shallower than it looks.
DECOMPOSITION_MAX_HULLS = 64
DECOMPOSITION_VOXEL_RESOLUTION = 500_000
DECOMPOSITION_ERROR_PERCENTAGE = 1.0
DECOMPOSITION_SHRINK_WRAP = True


def mesh_collider_paths(prim_path: str) -> list[str]:
    """Exact paths of every mesh collider under ``prim_path`` on a spawned truck.

    The re-cooking writers must be pointed at the mesh prim itself. Isaac Lab's
    ``apply_nested`` decorator only recurses when the writer *fails*, and the
    writer succeeds on any prim -- so handing it a link path silently authors the
    approximation token onto that Xform and never reaches the collider.
    """

    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(prim_path)
    return [
        str(prim.GetPath())
        for prim in Usd.PrimRange(root)
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)
    ]


def bed_collider_path(prim_path: str) -> str:
    """Link path of the dump body under a spawned truck at ``prim_path``."""

    return f"{prim_path}/{BED_LINK}"


def tune_convex_decomposition(
    prim_path: str,
    *,
    max_hulls: int = DECOMPOSITION_MAX_HULLS,
    voxel_resolution: int = DECOMPOSITION_VOXEL_RESOLUTION,
    error_percentage: float = DECOMPOSITION_ERROR_PERCENTAGE,
    shrink_wrap: bool = DECOMPOSITION_SHRINK_WRAP,
) -> list[str]:
    """Cook the mesh colliders under ``prim_path`` to a tighter decomposition.

    Applies to every prim below ``prim_path`` carrying ``MeshCollisionAPI``, so
    pass a link path to target one body. Call after spawning, before physics
    starts.
    """

    import isaaclab.sim as sim_utils
    from isaaclab.sim.schemas import modify_mesh_collision_properties

    cfg = sim_utils.PhysxConvexDecompositionPropertiesCfg(
        max_convex_hulls=int(max_hulls),
        voxel_resolution=int(voxel_resolution),
        error_percentage=float(error_percentage),
        shrink_wrap=bool(shrink_wrap),
    )
    targets = mesh_collider_paths(prim_path)
    for target in targets:
        modify_mesh_collision_properties(target, cfg)
    return targets


def apply_sdf_mesh_colliders(prim_path: str, resolution: int = SDF_RESOLUTION) -> list[str]:
    """Switch the truck's *mesh* colliders to PhysX SDF collision, after spawning.

    Convex approximations fill concavities: a convex decomposition turns the open
    dump body into a solid block and the cab into a lump, so the collision surface
    sits well outside the rendered one. An SDF follows the triangles instead.

    Two things make this a post-spawn call rather than something baked into the
    asset. PhysX only honours ``physics:approximation = "sdf"`` when
    ``PhysxSDFMeshCollisionAPI`` is also applied -- the bare token silently falls
    back to a convex hull -- and that schema is not available to the offline
    builder, which runs on plain ``usd-core``. Isaac Lab has it, so it is applied
    here. Call after the asset is spawned and before physics starts.

    The tyre cylinders are analytic, carry no ``MeshCollisionAPI``, and are left
    alone: they are already exact and roll better than any mesh.
    """

    import isaaclab.sim as sim_utils
    from isaaclab.sim.schemas import modify_mesh_collision_properties

    # sdf_resolution must be set for Isaac Lab to apply the PhysX SDF schema at
    # all; the writer gates the schema on a namespaced field being authored.
    cfg = sim_utils.PhysxSDFMeshPropertiesCfg(sdf_resolution=int(resolution))
    targets = mesh_collider_paths(prim_path)
    for target in targets:
        modify_mesh_collision_properties(target, cfg)
    return targets


def finalize_colliders(prim_path: str, bed: str = "sdf", chassis: str = "tuned") -> dict[str, list[str]]:
    """Re-cook the truck's mesh colliders so they follow the rendered surface.

    Call once after spawning and before physics starts::

        truck = Articulation(truck_rig.articulation_cfg("/World/envs/env_.*/HaulTruck"))
        truck_rig.finalize_colliders("/World/envs/env_0/HaulTruck")

    This cannot live in the asset. PhysX only honours ``approximation = "sdf"``
    when ``PhysxSDFMeshCollisionAPI`` is applied too, and that schema is not
    available to the offline builder, which runs on plain ``usd-core``.

    ``bed="sdf"`` is what makes the dump body a real open container: measured
    top-down, it takes the median depth error from -237 mm to 0 mm. The chassis
    stays a convex decomposition -- ``chassis="tuned"`` just cooks it tighter --
    because SDF over ~60 chassis meshes is far slower to cook for little gain on
    mostly-convex exterior panels.

    Returns the collider paths touched, per group.
    """

    if bed not in {"sdf", "tuned", "asis"} or chassis not in {"sdf", "tuned", "asis"}:
        raise ValueError("bed and chassis must each be 'sdf', 'tuned' or 'asis'")

    touched: dict[str, list[str]] = {}
    for group, mode, path in (
        ("bed", bed, f"{prim_path}/{BED_LINK}"),
        ("chassis", chassis, f"{prim_path}/{CHASSIS_LINK}"),
    ):
        if mode == "sdf":
            touched[group] = apply_sdf_mesh_colliders(path)
        elif mode == "tuned":
            touched[group] = tune_convex_decomposition(path)
        else:
            touched[group] = []
    return touched


def wheel_speed_for_ground_speed(ground_speed_mps: float) -> float:
    """Wheel joint velocity (rad/s) that rolls the truck at ``ground_speed_mps``."""

    return float(ground_speed_mps) / WHEEL_RADIUS_M


def ground_speed_for_wheel_speed(wheel_speed_rad_s: float) -> float:
    """Ground speed (m/s) implied by a wheel joint velocity, without slip."""

    return float(wheel_speed_rad_s) * WHEEL_RADIUS_M


def ackermann_steer_angles(steer_angle_rad: float) -> tuple[float, float]:
    """Per-wheel steer angles for a commanded centre-of-axle steer angle.

    ``steer_angle_rad`` is the bicycle-model angle at the middle of the front
    axle, positive to the left.  The inside wheel of a turn has to swing further
    than the outside one; returning both angles keeps the tyres from scrubbing.
    Both results are clamped to the joint limit authored in the asset.
    """

    angle = float(np.clip(steer_angle_rad, -STEER_LIMIT_RAD, STEER_LIMIT_RAD))
    curvature = math.tan(angle) / WHEELBASE_M
    half_track = 0.5 * FRONT_TRACK_M
    left = math.atan2(WHEELBASE_M * curvature, 1.0 - curvature * half_track)
    right = math.atan2(WHEELBASE_M * curvature, 1.0 + curvature * half_track)
    return (
        float(np.clip(left, -STEER_LIMIT_RAD, STEER_LIMIT_RAD)),
        float(np.clip(right, -STEER_LIMIT_RAD, STEER_LIMIT_RAD)),
    )


def turn_radius_m(steer_angle_rad: float) -> float:
    """Path radius of the rear axle centre for a centre-of-axle steer angle.

    Returns ``inf`` when the wheels are straight.
    """

    angle = float(np.clip(steer_angle_rad, -STEER_LIMIT_RAD, STEER_LIMIT_RAD))
    tangent = math.tan(angle)
    if abs(tangent) < 1.0e-9:
        return math.inf
    return float(WHEELBASE_M / tangent)


def bed_tilt_angle_rad(fraction: float) -> float:
    """Bed hinge angle for a normalized dump command in ``[0, 1]``."""

    return float(np.clip(fraction, 0.0, 1.0)) * BED_TILT_LIMIT_RAD


def joint_position_targets(
    steer_angle_rad: float = 0.0,
    bed_fraction: float = 0.0,
) -> dict[str, float]:
    """Position targets for the steer and bed DOFs, keyed by joint name."""

    left, right = ackermann_steer_angles(steer_angle_rad)
    return {
        STEER_JOINTS[0]: left,
        STEER_JOINTS[1]: right,
        BED_JOINT: bed_tilt_angle_rad(bed_fraction),
    }


def wheel_velocity_targets(ground_speed_mps: float) -> dict[str, float]:
    """Velocity targets for the four driven wheel DOFs, keyed by joint name."""

    speed = wheel_speed_for_ground_speed(ground_speed_mps)
    return {name: speed for name in DRIVEN_WHEEL_JOINTS}


def articulation_cfg(
    prim_path: str = "/World/envs/env_.*/HaulTruck",
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    fix_root_link: bool = False,
    driven_axle: str = "rear",
    tune_contacts: bool = True,
):
    """Isaac Lab :class:`ArticulationCfg` for the rigged truck.

    ``driven_axle`` selects which wheels produce torque. ``"rear"`` matches the
    real 4x2 machine and leaves the front wheels free-rolling; ``"all"`` drives
    every station, which fights itself because there is no differential.

    ``tune_contacts=False`` leaves friction and collision offsets at PhysX
    defaults, for reproducing the untuned behaviour.

    Imports Isaac Lab lazily so this module stays usable without a Kit runtime.
    """

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    if driven_axle not in DRIVEN_AXLES:
        raise ValueError(f"driven_axle must be one of {DRIVEN_AXLES}, got {driven_axle!r}")

    root_props: dict = {"fix_root_link": fix_root_link}
    root_cfg_type = getattr(sim_utils, "PhysxArticulationRootPropertiesCfg", None)
    if root_cfg_type is not None:
        # PhysX-only knobs live on the PhysX subclass. Explicit filtered pairs are
        # already authored in the asset, so self-collision only needs disabling as
        # a second line of defence.
        root_props.update(
            enabled_self_collisions=False,
            solver_position_iteration_count=SOLVER_POSITION_ITERATIONS,
            solver_velocity_iteration_count=SOLVER_VELOCITY_ITERATIONS,
        )
    else:
        root_cfg_type = sim_utils.ArticulationRootPropertiesCfg

    spawn_kwargs: dict = {"usd_path": str(RIGGED_TRUCK_USD), "articulation_props": root_cfg_type(**root_props)}
    if tune_contacts:
        rigid_cfg_type = getattr(sim_utils, "PhysxRigidBodyPropertiesCfg", sim_utils.RigidBodyPropertiesCfg)
        rigid_kwargs: dict = {}
        if rigid_cfg_type is not sim_utils.RigidBodyPropertiesCfg:
            rigid_kwargs["max_depenetration_velocity"] = MAX_DEPENETRATION_VELOCITY_MPS
        spawn_kwargs.update(
            rigid_props=rigid_cfg_type(**rigid_kwargs),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=CONTACT_OFFSET_M,
                rest_offset=REST_OFFSET_M,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=TYRE_STATIC_FRICTION,
                dynamic_friction=TYRE_DYNAMIC_FRICTION,
                restitution=TYRE_RESTITUTION,
            ),
        )

    if driven_axle == "rear":
        wheel_actuators = {
            "drive_wheels": ImplicitActuatorCfg(
                joint_names_expr=list(REAR_WHEEL_JOINTS),
                stiffness=WHEEL_DRIVE_STIFFNESS,
                damping=WHEEL_DRIVE_DAMPING,
                effort_limit_sim=WHEEL_DRIVE_EFFORT_LIMIT_NM,
                velocity_limit_sim=WHEEL_MAX_SPEED_RAD_S,
                armature=WHEEL_ARMATURE,
            ),
            "free_wheels": ImplicitActuatorCfg(
                joint_names_expr=list(FRONT_WHEEL_JOINTS),
                stiffness=0.0,
                damping=FREE_WHEEL_DAMPING,
                effort_limit_sim=FREE_WHEEL_EFFORT_LIMIT_NM,
                velocity_limit_sim=WHEEL_MAX_SPEED_RAD_S,
                armature=WHEEL_ARMATURE,
            ),
        }
    else:
        wheel_actuators = {
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=list(WHEEL_JOINTS),
                stiffness=WHEEL_DRIVE_STIFFNESS,
                damping=WHEEL_DRIVE_DAMPING,
                effort_limit_sim=WHEEL_DRIVE_EFFORT_LIMIT_NM,
                velocity_limit_sim=WHEEL_MAX_SPEED_RAD_S,
                armature=WHEEL_ARMATURE,
            )
        }

    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(**spawn_kwargs),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(float(value) for value in translation),
            joint_pos={name: 0.0 for name in JOINT_NAMES},
            joint_vel={name: 0.0 for name in JOINT_NAMES},
        ),
        actuators={
            **wheel_actuators,
            "steering": ImplicitActuatorCfg(
                joint_names_expr=list(STEER_JOINTS),
                stiffness=STEER_DRIVE_STIFFNESS,
                damping=STEER_DRIVE_DAMPING,
                effort_limit_sim=STEER_DRIVE_EFFORT_LIMIT_NM,
            ),
            "bed": ImplicitActuatorCfg(
                joint_names_expr=[BED_JOINT],
                stiffness=BED_DRIVE_STIFFNESS,
                damping=BED_DRIVE_DAMPING,
                effort_limit_sim=BED_DRIVE_EFFORT_LIMIT_NM,
            ),
        },
    )
