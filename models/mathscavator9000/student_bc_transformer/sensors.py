"""Higher-resolution student sensor configuration and tensor extraction."""

from __future__ import annotations

from copy import deepcopy

import torch

from robots.mathscavator9000.sensors import (
    DEPTH_MAX_M,
    LIDAR_MAX_M,
    camera_cfg_from_mount,
    lidar_cfg_from_mount,
    lidar_origin,
    side_camera_cfg_from_mount,
)

from .contracts import (
    LIDAR_AZIMUTH_BINS,
    LIDAR_CHANNELS,
    RGB_HEIGHT,
    RGB_WIDTH,
)


def student_camera_cfg(
    *,
    width: int = RGB_WIDTH,
    height: int = RGB_HEIGHT,
):
    cfg = deepcopy(camera_cfg_from_mount())
    cfg.width = int(width)
    cfg.height = int(height)
    return cfg


def student_lidar_cfg(
    *,
    channels: int = LIDAR_CHANNELS,
    azimuth_bins: int = LIDAR_AZIMUTH_BINS,
):
    cfg = deepcopy(lidar_cfg_from_mount(include_grains=True))
    cfg.pattern_cfg.channels = int(channels)
    cfg.pattern_cfg.horizontal_res = 360.0 / float(azimuth_bins)
    return cfg


def student_side_camera_cfg(
    side: str,
    *,
    width: int = RGB_WIDTH,
    height: int = RGB_HEIGHT,
):
    cfg = deepcopy(side_camera_cfg_from_mount(side))
    cfg.width = int(width)
    cfg.height = int(height)
    return cfg


def configure_student_sensors(
    env_cfg,
    *,
    rgb_width: int = RGB_WIDTH,
    rgb_height: int = RGB_HEIGHT,
    lidar_channels: int = LIDAR_CHANNELS,
    lidar_azimuth_bins: int = LIDAR_AZIMUTH_BINS,
    enable_side_cameras: bool = True,
):
    """Enable sensors on an env config without changing its registered class."""

    env_cfg.enable_cab_sensors = True
    env_cfg.cab_cam = student_camera_cfg(width=rgb_width, height=rgb_height)
    env_cfg.cab_lidar = student_lidar_cfg(
        channels=lidar_channels,
        azimuth_bins=lidar_azimuth_bins,
    )
    env_cfg.enable_side_cameras = bool(enable_side_cameras)
    if env_cfg.enable_side_cameras:
        env_cfg.cab_left_cam = student_side_camera_cfg(
            "left",
            width=rgb_width,
            height=rgb_height,
        )
        env_cfg.cab_right_cam = student_side_camera_cfg(
            "right",
            width=rgb_width,
            height=rgb_height,
        )
    return env_cfg


def _tensor(value) -> torch.Tensor:
    if hasattr(value, "torch"):
        tensor = value.torch
        return tensor() if callable(tensor) else tensor
    return torch.as_tensor(value)


def _rgb(raw_env, sensor_name: str) -> torch.Tensor:
    camera = raw_env.scene.sensors[sensor_name]
    rgb = _tensor(camera.data.output["rgb"])
    if rgb.dtype != torch.uint8:
        if rgb.is_floating_point():
            rgb = (rgb.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        else:
            rgb = rgb.to(torch.uint8)
    return rgb[..., :3].contiguous()


def student_rgb_observations(raw_env) -> dict[str, torch.Tensor]:
    """Return the three synchronized RGB streams without range processing."""

    return {
        "rgb": _rgb(raw_env, "cab_cam"),
        "rgb_left": _rgb(raw_env, "cab_left_cam"),
        "rgb_right": _rgb(raw_env, "cab_right_cam"),
    }


def student_sensor_observations(
    raw_env,
    *,
    include_side_cameras: bool = True,
) -> dict[str, torch.Tensor]:
    """Return synchronized three-view RGB and range+validity CHW tensors.

    Range channels are normalized to the sensor's deployment maximum.  The
    validity channel prevents the network from confusing a maximum-range
    return with a missing return.
    """

    camera = raw_env.scene.sensors["cab_cam"]
    rgb = _rgb(raw_env, "cab_cam")

    depth_raw = _tensor(camera.data.output["distance_to_image_plane"]).float()
    if depth_raw.ndim == 4 and depth_raw.shape[-1] == 1:
        depth_raw = depth_raw[..., 0]
    depth_valid = torch.isfinite(depth_raw) & (depth_raw > 0.0) & (depth_raw <= DEPTH_MAX_M)
    depth_range = torch.nan_to_num(
        depth_raw,
        nan=DEPTH_MAX_M,
        posinf=DEPTH_MAX_M,
        neginf=0.0,
    ).clamp(0.0, DEPTH_MAX_M)
    depth = torch.stack(
        (depth_range / DEPTH_MAX_M, depth_valid.float()),
        dim=1,
    ).contiguous()

    lidar = raw_env.scene.sensors["cab_lidar"]
    hits = _tensor(lidar.data.ray_hits_w)
    origin, _ = lidar_origin(raw_env)
    ranges_raw = torch.linalg.vector_norm(hits - origin[:, None, :], dim=-1)
    scan_valid = torch.isfinite(ranges_raw) & (ranges_raw > 0.0) & (ranges_raw <= LIDAR_MAX_M)
    scan_range = torch.nan_to_num(
        ranges_raw,
        nan=LIDAR_MAX_M,
        posinf=LIDAR_MAX_M,
        neginf=0.0,
    ).clamp(0.0, LIDAR_MAX_M)
    channels = int(lidar.cfg.pattern_cfg.channels)
    azimuth_bins = scan_range.shape[-1] // channels
    scan_range = scan_range.reshape(scan_range.shape[0], channels, azimuth_bins)
    scan_valid = scan_valid.reshape(scan_valid.shape[0], channels, azimuth_bins)
    scan = torch.stack(
        (scan_range / LIDAR_MAX_M, scan_valid.float()),
        dim=1,
    ).contiguous()

    observations = {
        "rgb": rgb,
        "depth": depth,
        "scan": scan,
    }
    if include_side_cameras:
        observations["rgb_left"] = _rgb(raw_env, "cab_left_cam")
        observations["rgb_right"] = _rgb(raw_env, "cab_right_cam")
    return observations
