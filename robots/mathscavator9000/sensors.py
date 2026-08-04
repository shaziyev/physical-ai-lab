"""Cab-mounted RGB-D camera and LiDAR derived from the Cosmos3 Nano experiment.

The camera and LiDAR are rigidly parented to ``base_chassis_link`` and therefore
follow the excavator swing joint. They remain out-of-band image observations;
the lightweight cab IMU is configured separately as part of the 50-dimensional
low-dimensional policy observation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import isaaclab.sim as sim_utils
import torch
from isaaclab.sensors import CameraCfg, MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.patterns import LidarPatternCfg

MOUNT_PATH = Path(__file__).with_name("sensor_mount.json")
CAB_LINK = "base_chassis_link"
CAB_CAMERA_PRIM_TEMPLATE = f"/World/envs/env_.*/Robot/{CAB_LINK}/cab_cam"
CAB_CAMERA_PRIM_ENV0 = f"/World/envs/env_0/Robot/{CAB_LINK}/cab_cam"
CAB_LEFT_CAMERA_PRIM_TEMPLATE = f"/World/envs/env_.*/Robot/{CAB_LINK}/cab_left_cam"
CAB_RIGHT_CAMERA_PRIM_TEMPLATE = f"/World/envs/env_.*/Robot/{CAB_LINK}/cab_right_cam"
BROWSER_CAMERA_PRIM_TEMPLATE = f"/World/envs/env_.*/Robot/{CAB_LINK}/cab_web_cam"
BROWSER_LEFT_CAMERA_PRIM_TEMPLATE = (
    f"/World/envs/env_.*/Robot/{CAB_LINK}/cab_web_left_cam"
)
BROWSER_RIGHT_CAMERA_PRIM_TEMPLATE = (
    f"/World/envs/env_.*/Robot/{CAB_LINK}/cab_web_right_cam"
)
TWIN_SIDE_CAMERA_PRIM_TEMPLATE = f"/World/envs/env_.*/Robot/{CAB_LINK}/twin_side_cam"
TWIN_TOP_CAMERA_PRIM_TEMPLATE = f"/World/envs/env_.*/Robot/{CAB_LINK}/twin_top_cam"
CAB_CAMERA_MODEL_ROOT_ENV0 = f"/World/envs/env_0/Robot/{CAB_LINK}/cab_camera_model"
CAB_CAMERA_MODEL_HOUSING_ENV0 = f"{CAB_CAMERA_MODEL_ROOT_ENV0}_housing"
CAB_CAMERA_MODEL_LENS_ENV0 = f"{CAB_CAMERA_MODEL_ROOT_ENV0}_lens"
CAB_CAMERA_MODEL_MAST_ENV0 = f"{CAB_CAMERA_MODEL_ROOT_ENV0}_mast"
CAB_CAMERA_MODEL_BASE_ENV0 = f"{CAB_CAMERA_MODEL_ROOT_ENV0}_base"
FRONT_CAMERA_PRIM = "/OmniverseKit_Persp"

CAM_WIDTH = 128
CAM_HEIGHT = 128
BROWSER_CAM_WIDTH = 960
BROWSER_CAM_HEIGHT = 540
BROWSER_SIDE_CAM_WIDTH = 960
BROWSER_SIDE_CAM_HEIGHT = 540
TWIN_CAM_WIDTH = 640
TWIN_CAM_HEIGHT = 360
TWIN_SIDE_DISTANCE_M = 28.0
TWIN_TOP_HEIGHT_M = 32.0
BROWSER_FOCAL_LENGTH_MM = 8.0
DEPTH_MAX_M = 40.0
LIDAR_CHANNELS = 24
LIDAR_VERTICAL_FOV_DEG = (-70.0, 5.0)
LIDAR_HORIZONTAL_RES_DEG = 2.0
LIDAR_MAX_M = 40.0
LIDAR_RAY_COUNT = LIDAR_CHANNELS * int(360.0 / LIDAR_HORIZONTAL_RES_DEG)

# The rendered model sits behind the RGB-D optical center along the camera's
# local -X axis.  In the configured ``world`` convention the camera looks
# along local +X, so this geometry cannot occlude its own image.
CAMERA_HOUSING_SIZE = (0.28, 0.46, 0.20)
CAMERA_HOUSING_CENTER_X = -0.15
CAMERA_LENS_RADIUS = 0.060
CAMERA_LENS_LENGTH = 0.06
CAMERA_LENS_CENTER_X = -0.03
# The optical center is 0.50 m farther toward cab-front (+Y) than the source
# mount. The roof slopes upward there; these heights come from vertical mesh
# intersections at the optical center and mast base respectively.
CAMERA_MOUNT_XY = (-1.8, 1.1)
CAMERA_ROOF_Z_AT_OPTICAL_CENTER = 2.43
CAMERA_MOUNT_ROOF_Z = 2.416
CAMERA_OPTICAL_HEIGHT_ABOVE_ROOF = 0.30
CAMERA_MOUNT_MAST_SIZE_XY = (0.08, 0.08)
CAMERA_MOUNT_BASE_SIZE = (0.22, 0.18, 0.04)
CAMERA_DEPTH_LENS_RADIUS = 0.040
CAMERA_DEPTH_LENS_SPACING = 0.145
CAMERA_HOOD_SIZE = (0.20, 0.54, 0.035)
CAMERA_RAIL_SIZE = (0.30, 0.035, 0.24)
CAMERA_RAIL_OFFSET_Y = 0.247
CAMERA_STATUS_LIGHT_RADIUS = 0.018


def load_mount() -> dict:
    mount = json.loads(MOUNT_PATH.read_text(encoding="utf-8"))
    if not bool(mount.get("source_validated", False)):
        raise ValueError(f"Cab sensor mount is not validated: {MOUNT_PATH}")
    camera_xy = tuple(float(value) for value in mount["camera"]["pos"][:2])
    if camera_xy != CAMERA_MOUNT_XY:
        raise ValueError(f"Cab camera X/Y must be {CAMERA_MOUNT_XY}; configured position is {camera_xy}")
    camera_height = float(mount["camera"]["pos"][2]) - CAMERA_ROOF_Z_AT_OPTICAL_CENTER
    if not math.isclose(camera_height, CAMERA_OPTICAL_HEIGHT_ABOVE_ROOF, abs_tol=1.0e-6):
        raise ValueError(
            f"Cab camera optical center must be {CAMERA_OPTICAL_HEIGHT_ABOVE_ROOF:.2f} m above the roof; "
            f"configured height is {camera_height:.6f} m"
        )
    return mount


def _qmul_xyzw(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def camera_quat_xyzw(yaw_deg: float, pitch_down_deg: float) -> tuple[float, float, float, float]:
    """Return the camera offset quaternion for Isaac Lab's world convention."""

    yaw = math.radians(float(yaw_deg)) * 0.5
    pitch = math.radians(float(pitch_down_deg)) * 0.5
    q_yaw = (0.0, 0.0, math.sin(yaw), math.cos(yaw))
    q_pitch = (0.0, math.sin(pitch), 0.0, math.cos(pitch))
    return _qmul_xyzw(q_yaw, q_pitch)


def _rotate_vector_xyzw(quaternion, vector) -> tuple[float, float, float]:
    """Rotate a three-vector by an ``(x, y, z, w)`` quaternion."""

    qx, qy, qz, qw = (float(value) for value in quaternion)
    vx, vy, vz = (float(value) for value in vector)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + qy * tz - qz * ty,
        vy + qw * ty + qz * tx - qx * tz,
        vz + qw * tz + qx * ty - qy * tx,
    )


def camera_model_part_transforms(mount: dict | None = None) -> dict[str, tuple[float, ...]]:
    """Return model transforms derived from the authoritative camera mount."""

    camera = (mount or load_mount())["camera"]
    optical_center = tuple(float(value) for value in camera["pos"])
    orientation = camera_quat_xyzw(camera["yaw_deg"], camera["pitch_down_deg"])

    def from_camera(local_offset) -> tuple[float, float, float]:
        offset = _rotate_vector_xyzw(orientation, local_offset)
        return tuple(center + delta for center, delta in zip(optical_center, offset))

    return {
        "optical_center": optical_center,
        "orientation": orientation,
        "housing_center": from_camera((CAMERA_HOUSING_CENTER_X, 0.0, 0.0)),
        "lens_center": from_camera((CAMERA_LENS_CENTER_X, 0.0, 0.0)),
        "left_depth_lens_center": from_camera((CAMERA_LENS_CENTER_X, CAMERA_DEPTH_LENS_SPACING, 0.0)),
        "right_depth_lens_center": from_camera((CAMERA_LENS_CENTER_X, -CAMERA_DEPTH_LENS_SPACING, 0.0)),
        "hood_center": from_camera((-0.13, 0.0, 0.12)),
        "left_rail_center": from_camera((-0.15, CAMERA_RAIL_OFFSET_Y, 0.0)),
        "right_rail_center": from_camera((-0.15, -CAMERA_RAIL_OFFSET_Y, 0.0)),
        "status_light_center": from_camera((-0.012, -0.205, 0.065)),
    }


def camera_mount_mast_transform(
    transforms: dict[str, tuple[float, ...]],
) -> tuple[tuple[float, float, float], float]:
    """Return a vertical mast that joins the cab roof to the housing."""

    orientation = transforms["orientation"]
    projected_half_height = 0.0
    for axis, size in zip(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), CAMERA_HOUSING_SIZE):
        projected_half_height += 0.5 * float(size) * abs(_rotate_vector_xyzw(orientation, axis)[2])

    housing_center = transforms["housing_center"]
    housing_bottom_z = float(housing_center[2]) - projected_half_height
    mast_height = max(housing_bottom_z - CAMERA_MOUNT_ROOF_Z, 0.01)
    mast_center = (
        float(housing_center[0]),
        float(housing_center[1]),
        CAMERA_MOUNT_ROOF_Z + 0.5 * mast_height,
    )
    return mast_center, mast_height


def spawn_visible_cab_camera_model(env_prim_expr: str, mount: dict | None = None) -> None:
    """Spawn a rugged visual-only autonomy camera pod on every excavator cab.

    The housing, RGB and depth apertures, sun hood, rails, and indicator share
    the sensor's configured orientation and are children of
    ``base_chassis_link``. They follow cab swing but do not add collision
    shapes, mass, or contact load to the articulation.
    """

    transforms = camera_model_part_transforms(mount)
    orientation = transforms["orientation"]
    model_root = f"{env_prim_expr}/Robot/{CAB_LINK}/cab_camera_model"

    housing_cfg = sim_utils.CuboidCfg(
        size=CAMERA_HOUSING_SIZE,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.055, 0.075, 0.095),
            metallic=0.72,
            roughness=0.24,
        ),
        semantic_tags=[("class", "cab_camera")],
    )
    housing_cfg.func(
        f"{model_root}_housing",
        housing_cfg,
        translation=transforms["housing_center"],
        orientation=orientation,
    )

    lens_cfg = sim_utils.CylinderCfg(
        radius=CAMERA_LENS_RADIUS,
        height=CAMERA_LENS_LENGTH,
        axis="X",
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.015, 0.055, 0.11),
            metallic=0.75,
            roughness=0.12,
        ),
        semantic_tags=[("class", "cab_camera")],
    )
    lens_cfg.func(
        f"{model_root}_lens",
        lens_cfg,
        translation=transforms["lens_center"],
        orientation=orientation,
    )

    depth_lens_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.035, 0.015, 0.12),
        metallic=0.82,
        roughness=0.10,
    )
    for side in ("left", "right"):
        depth_lens_cfg = sim_utils.CylinderCfg(
            radius=CAMERA_DEPTH_LENS_RADIUS,
            height=CAMERA_LENS_LENGTH,
            axis="X",
            visual_material=depth_lens_material,
            semantic_tags=[("class", "cab_depth_camera")],
        )
        depth_lens_cfg.func(
            f"{model_root}_{side}_depth_lens",
            depth_lens_cfg,
            translation=transforms[f"{side}_depth_lens_center"],
            orientation=orientation,
        )

    protection_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.78, 0.22, 0.035),
        metallic=0.58,
        roughness=0.30,
    )
    hood_cfg = sim_utils.CuboidCfg(
        size=CAMERA_HOOD_SIZE,
        visual_material=protection_material,
        semantic_tags=[("class", "cab_camera_protection")],
    )
    hood_cfg.func(
        f"{model_root}_sun_hood",
        hood_cfg,
        translation=transforms["hood_center"],
        orientation=orientation,
    )
    for side in ("left", "right"):
        rail_cfg = sim_utils.CuboidCfg(
            size=CAMERA_RAIL_SIZE,
            visual_material=protection_material,
            semantic_tags=[("class", "cab_camera_protection")],
        )
        rail_cfg.func(
            f"{model_root}_{side}_rail",
            rail_cfg,
            translation=transforms[f"{side}_rail_center"],
            orientation=orientation,
        )

    status_cfg = sim_utils.SphereCfg(
        radius=CAMERA_STATUS_LIGHT_RADIUS,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.03, 0.55, 0.10),
            emissive_color=(0.05, 1.0, 0.18),
            metallic=0.05,
            roughness=0.16,
        ),
        semantic_tags=[("class", "cab_camera_status")],
    )
    status_cfg.func(
        f"{model_root}_status_light",
        status_cfg,
        translation=transforms["status_light_center"],
    )

    mount_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.12, 0.13, 0.15),
        metallic=0.65,
        roughness=0.34,
    )
    mast_center, mast_height = camera_mount_mast_transform(transforms)
    mast_cfg = sim_utils.CuboidCfg(
        size=(*CAMERA_MOUNT_MAST_SIZE_XY, mast_height),
        visual_material=mount_material,
        semantic_tags=[("class", "cab_camera_mount")],
    )
    mast_cfg.func(
        f"{model_root}_mast",
        mast_cfg,
        translation=mast_center,
    )

    base_cfg = sim_utils.CuboidCfg(
        size=CAMERA_MOUNT_BASE_SIZE,
        visual_material=mount_material,
        semantic_tags=[("class", "cab_camera_mount")],
    )
    base_cfg.func(
        f"{model_root}_base",
        base_cfg,
        translation=(mast_center[0], mast_center[1], CAMERA_MOUNT_ROOF_Z),
    )


def camera_cfg_from_mount(mount: dict | None = None) -> CameraCfg:
    camera = (mount or load_mount())["camera"]
    return CameraCfg(
        prim_path=CAB_CAMERA_PRIM_TEMPLATE,
        update_period=0.0,
        height=CAM_HEIGHT,
        width=CAM_WIDTH,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=float(camera["focal_length"]),
            clipping_range=(0.2, 120.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(value) for value in camera["pos"]),
            rot=camera_quat_xyzw(camera["yaw_deg"], camera["pitch_down_deg"]),
            convention="world",
        ),
    )


def side_camera_cfg_from_mount(side: str, mount: dict | None = None) -> CameraCfg:
    """Return one cab-rigid RGB-only side camera from the versioned mount."""

    normalized_side = str(side).strip().lower()
    if normalized_side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right'; got {side!r}")
    resolved_mount = mount or load_mount()
    side_mounts = resolved_mount.get("side_cameras")
    if not isinstance(side_mounts, dict):
        raise ValueError(f"Side-camera mounts are missing from {MOUNT_PATH}")
    camera = side_mounts.get(normalized_side)
    if not isinstance(camera, dict):
        raise ValueError(
            f"{normalized_side!r} side-camera mount is missing from {MOUNT_PATH}"
        )
    prim_path = (
        CAB_LEFT_CAMERA_PRIM_TEMPLATE
        if normalized_side == "left"
        else CAB_RIGHT_CAMERA_PRIM_TEMPLATE
    )
    return CameraCfg(
        prim_path=prim_path,
        update_period=0.0,
        height=CAM_HEIGHT,
        width=CAM_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=float(camera["focal_length"]),
            clipping_range=(0.2, 120.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(value) for value in camera["pos"]),
            rot=camera_quat_xyzw(camera["yaw_deg"], camera["pitch_down_deg"]),
            convention="world",
        ),
    )


def browser_side_camera_cfg_from_mount(
    side: str,
    mount: dict | None = None,
) -> CameraCfg:
    """Return a display-only high-resolution twin of one cab side camera.

    Shares the mount and focal length of :func:`side_camera_cfg_from_mount`, so
    the framing is identical to the 128x128 stream the policy consumes and only
    the sampling density differs. The front browser camera deliberately widens
    its lens; these do not, because their purpose is to show what the side
    observations contain rather than to look good.
    """

    normalized_side = str(side).strip().lower()
    if normalized_side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right'; got {side!r}")
    resolved_mount = mount or load_mount()
    side_mounts = resolved_mount.get("side_cameras")
    if not isinstance(side_mounts, dict):
        raise ValueError(f"Side-camera mounts are missing from {MOUNT_PATH}")
    camera = side_mounts.get(normalized_side)
    if not isinstance(camera, dict):
        raise ValueError(
            f"{normalized_side!r} side-camera mount is missing from {MOUNT_PATH}"
        )
    prim_path = (
        BROWSER_LEFT_CAMERA_PRIM_TEMPLATE
        if normalized_side == "left"
        else BROWSER_RIGHT_CAMERA_PRIM_TEMPLATE
    )
    return CameraCfg(
        prim_path=prim_path,
        update_period=0.0,
        height=BROWSER_SIDE_CAM_HEIGHT,
        width=BROWSER_SIDE_CAM_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=float(camera["focal_length"]),
            clipping_range=(0.2, 120.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(value) for value in camera["pos"]),
            rot=camera_quat_xyzw(camera["yaw_deg"], camera["pitch_down_deg"]),
            convention="world",
        ),
    )


def browser_camera_cfg_from_mount(mount: dict | None = None) -> CameraCfg:
    """Return a dedicated high-resolution RGB camera for the browser HUD.

    The policy-facing RGB-D camera intentionally remains 128 x 128 so existing
    perception datasets retain their validated shape. The browser camera shares
    the same optical mount without paying the cost of depth rendering.
    """

    camera = (mount or load_mount())["camera"]
    return CameraCfg(
        prim_path=BROWSER_CAMERA_PRIM_TEMPLATE,
        update_period=0.0,
        height=BROWSER_CAM_HEIGHT,
        width=BROWSER_CAM_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            # Wider than the policy RGB-D lens; this camera is display-only.
            focal_length=BROWSER_FOCAL_LENGTH_MM,
            clipping_range=(0.2, 120.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(value) for value in camera["pos"]),
            rot=camera_quat_xyzw(camera["yaw_deg"], camera["pitch_down_deg"]),
            convention="world",
        ),
    )


def twin_side_camera_cfg() -> CameraCfg:
    """Render the full live excavator from a fixed, zoomed-out +X side view."""

    return CameraCfg(
        prim_path=TWIN_SIDE_CAMERA_PRIM_TEMPLATE,
        update_period=0.0,
        height=TWIN_CAM_HEIGHT,
        width=TWIN_CAM_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=20.0, clipping_range=(0.2, 120.0)),
        offset=CameraCfg.OffsetCfg(
            pos=(TWIN_SIDE_DISTANCE_M, 2.0, 2.7),
            rot=camera_quat_xyzw(180.0, 0.0),
            convention="world",
        ),
    )


def twin_top_camera_cfg() -> CameraCfg:
    """Render the full live excavator from a fixed, zoomed-out overhead view."""

    return CameraCfg(
        prim_path=TWIN_TOP_CAMERA_PRIM_TEMPLATE,
        update_period=0.0,
        height=TWIN_CAM_HEIGHT,
        width=TWIN_CAM_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.2, 120.0)),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 2.0, TWIN_TOP_HEIGHT_M),
            rot=camera_quat_xyzw(90.0, 90.0),
            convention="world",
        ),
    )


def lidar_cfg_from_mount(mount: dict | None = None, *, include_grains: bool = True) -> MultiMeshRayCasterCfg:
    lidar = (mount or load_mount())["lidar"]
    target = MultiMeshRayCasterCfg.RaycastTargetCfg
    mesh_prim_paths = [
        target(prim_expr="/World/ground", track_mesh_transforms=False, is_shared=True),
        target(prim_expr="/World/envs/env_.*/HaulTruck", track_mesh_transforms=False),
    ]
    if include_grains:
        mesh_prim_paths.append(target(prim_expr="/World/envs/env_.*/grain_.*", track_mesh_transforms=True))
    return MultiMeshRayCasterCfg(
        prim_path=f"/World/envs/env_.*/Robot/{CAB_LINK}",
        update_period=0.0,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=tuple(float(value) for value in lidar["pos"])),
        ray_alignment="base",
        max_distance=120.0,
        mesh_prim_paths=mesh_prim_paths,
        pattern_cfg=LidarPatternCfg(
            channels=LIDAR_CHANNELS,
            vertical_fov_range=LIDAR_VERTICAL_FOV_DEG,
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=LIDAR_HORIZONTAL_RES_DEG,
        ),
        debug_vis=False,
    )


def _tensor(value) -> torch.Tensor:
    if hasattr(value, "torch"):
        tensor = value.torch
        return tensor() if callable(tensor) else tensor
    return torch.as_tensor(value)


def _quat_apply_xyzw(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    q_vector, q_scalar = quaternion[:, :3], quaternion[:, 3:4]
    cross = 2.0 * torch.cross(q_vector, vector, dim=-1)
    return vector + q_scalar * cross + torch.cross(q_vector, cross, dim=-1)


def lidar_origin(raw_env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the LiDAR mount world position and cab quaternion."""

    lidar = raw_env.scene.sensors["cab_lidar"]
    position = _tensor(lidar.data.pos_w).reshape(-1, 3)
    quaternion = _tensor(lidar.data.quat_w).reshape(-1, 4)
    offset = torch.tensor(lidar.cfg.offset.pos, device=position.device, dtype=position.dtype)
    return position + _quat_apply_xyzw(quaternion, offset.expand_as(position)), quaternion


def lidar_ranges(raw_env) -> torch.Tensor:
    """Return LiDAR ranges in metres with misses clipped to ``LIDAR_MAX_M``."""

    lidar = raw_env.scene.sensors["cab_lidar"]
    hits = _tensor(lidar.data.ray_hits_w)
    origin, _ = lidar_origin(raw_env)
    ranges = torch.linalg.vector_norm(hits - origin[:, None, :], dim=-1)
    return torch.nan_to_num(
        ranges,
        nan=LIDAR_MAX_M,
        posinf=LIDAR_MAX_M,
        neginf=LIDAR_MAX_M,
    ).clamp_(0.0, LIDAR_MAX_M)


def cab_sensor_observations(raw_env) -> dict[str, torch.Tensor]:
    """Return RGB, normalized depth, and normalized LiDAR scan tensors."""

    camera = raw_env.scene.sensors["cab_cam"]
    rgb = cab_rgb(raw_env)
    depth = _tensor(camera.data.output["distance_to_image_plane"]).float()
    if depth.ndim == 3:
        depth = depth.unsqueeze(-1)
    depth = torch.nan_to_num(depth, nan=DEPTH_MAX_M, posinf=DEPTH_MAX_M, neginf=0.0)
    depth = depth.clamp_(0.0, DEPTH_MAX_M) / DEPTH_MAX_M

    scan = (lidar_ranges(raw_env) / LIDAR_MAX_M).unsqueeze(1)
    return {"rgb": rgb, "depth": depth, "scan": scan}


def _camera_rgb(raw_env, sensor_name: str) -> torch.Tensor:
    camera = raw_env.scene.sensors[sensor_name]
    rgb = _tensor(camera.data.output["rgb"])
    if rgb.dtype != torch.uint8:
        rgb = (rgb.clamp(0.0, 1.0) * 255.0).to(torch.uint8) if rgb.is_floating_point() else rgb.to(torch.uint8)
    return rgb[..., :3]


def cab_rgb(raw_env) -> torch.Tensor:
    """Return the policy cab RGB frame without depth or LiDAR processing."""

    return _camera_rgb(raw_env, "cab_cam")


def side_camera_rgb(raw_env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the synchronized cab-left and cab-right RGB frames."""

    return (
        _camera_rgb(raw_env, "cab_left_cam"),
        _camera_rgb(raw_env, "cab_right_cam"),
    )


def browser_rgb(raw_env) -> torch.Tensor:
    """Return the high-resolution browser-only cab RGB frame."""

    return _camera_rgb(raw_env, "browser_cam")


def browser_side_rgb(raw_env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the display-only high-resolution left and right cab RGB frames."""

    return (
        _camera_rgb(raw_env, "browser_left_cam"),
        _camera_rgb(raw_env, "browser_right_cam"),
    )


def twin_rgb(raw_env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact live-model side and top RGB renders for the HUD twin."""

    return twin_side_rgb(raw_env), twin_top_rgb(raw_env)


def twin_side_rgb(raw_env) -> torch.Tensor:
    """Return the external side-view RGB render."""

    return _camera_rgb(raw_env, "twin_side_cam")


def twin_top_rgb(raw_env) -> torch.Tensor:
    """Return the external overhead RGB render."""

    return _camera_rgb(raw_env, "twin_top_cam")


def activate_cab_view() -> str:
    """Make the environment-zero cab camera active in the Kit viewport."""

    import omni.kit.viewport.utility as viewport_utils

    window = viewport_utils.get_active_viewport_window()
    if window is None:
        raise RuntimeError("No active Kit viewport is available for the cab camera")
    window.viewport_api.set_active_camera(CAB_CAMERA_PRIM_ENV0)
    active = str(window.viewport_api.get_active_camera())
    if active != CAB_CAMERA_PRIM_ENV0:
        raise RuntimeError(f"Unable to activate cab camera: active={active!r}")
    return active


def activate_front_view(raw_env) -> str:
    """Activate the free camera at the configured front-of-excavator pose."""

    import omni.kit.viewport.utility as viewport_utils

    window = viewport_utils.get_active_viewport_window()
    if window is None:
        raise RuntimeError("No active Kit viewport is available for the front camera")
    window.viewport_api.set_active_camera(FRONT_CAMERA_PRIM)
    raw_env.sim.set_camera_view(
        eye=tuple(float(value) for value in raw_env.cfg.viewer_eye),
        target=tuple(float(value) for value in raw_env.cfg.viewer_target),
    )
    active = str(window.viewport_api.get_active_camera())
    if active != FRONT_CAMERA_PRIM:
        raise RuntimeError(f"Unable to activate front camera: active={active!r}")
    return active
