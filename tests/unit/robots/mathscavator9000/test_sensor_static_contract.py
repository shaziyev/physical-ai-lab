"""Static contracts for simulator-bound sensors, teleoperation, and replay."""

from __future__ import annotations

import json
from pathlib import Path


def test_sensor_mount_matches_the_validated_cab_pose(repo_root: Path) -> None:
    mount = json.loads((repo_root / "robots" / "mathscavator9000" / "sensor_mount.json").read_text(encoding="utf-8"))
    assert mount["source_validated"] is True
    assert mount["camera"] == {
        "pos": [-1.8, 1.1, 2.73],
        "yaw_deg": 90.0,
        "pitch_down_deg": 22.0,
        "focal_length": 11.4,
    }
    assert mount["lidar"]["pos"] == [0.0, 0.0, 2.95]


def test_sensor_module_preserves_camera_and_lidar_contract(repo_root: Path) -> None:
    source = (repo_root / "robots" / "mathscavator9000" / "sensors.py").read_text(encoding="utf-8")
    expected = (
        'CAB_LINK = "base_chassis_link"',
        'data_types=["rgb", "distance_to_image_plane"]',
        "BROWSER_CAM_WIDTH = 960",
        "BROWSER_CAM_HEIGHT = 540",
        "TWIN_CAM_WIDTH = 640",
        "TWIN_CAM_HEIGHT = 360",
        "TWIN_SIDE_DISTANCE_M = 28.0",
        "TWIN_TOP_HEIGHT_M = 32.0",
        "BROWSER_FOCAL_LENGTH_MM = 8.0",
        "def browser_rgb(raw_env)",
        "def twin_side_camera_cfg()",
        "def twin_top_camera_cfg()",
        "def twin_rgb(raw_env)",
        "LIDAR_CHANNELS = 24",
        "LIDAR_HORIZONTAL_RES_DEG = 2.0",
        "LIDAR_MAX_M = 40.0",
        "def activate_front_view(raw_env)",
        "def spawn_visible_cab_camera_model(env_prim_expr",
        "CAMERA_OPTICAL_HEIGHT_ABOVE_ROOF = 0.30",
        "CAMERA_MOUNT_XY = (-1.8, 1.1)",
        "CAMERA_ROOF_Z_AT_OPTICAL_CENTER = 2.43",
        "CAMERA_MOUNT_ROOF_Z = 2.416",
        'TWIN_SIDE_CAMERA_PRIM_TEMPLATE = f"/World/envs/env_.*/Robot/{CAB_LINK}/twin_side_cam"',
        'TWIN_TOP_CAMERA_PRIM_TEMPLATE = f"/World/envs/env_.*/Robot/{CAB_LINK}/twin_top_cam"',
        "focal_length=20.0",
        "focal_length=16.0",
        'data_types=["rgb"]',
        "pos=(TWIN_SIDE_DISTANCE_M, 2.0, 2.7)",
        "pos=(0.0, 2.0, TWIN_TOP_HEIGHT_M)",
        'FRONT_CAMERA_PRIM = "/OmniverseKit_Persp"',
        '"left_depth_lens_center"',
        '"right_depth_lens_center"',
        'f"{model_root}_sun_hood"',
        'f"{model_root}_status_light"',
        "camera_mount_mast_transform(transforms)",
        'axis="X"',
    )
    for fragment in expected:
        assert fragment in source


def test_teleop_entry_point_preserves_sensor_modes(repo_root: Path) -> None:
    source = (repo_root / "data_pipeline" / "mathscavator9000" / "teleop" / "teleop_collect.py").read_text(
        encoding="utf-8"
    )
    expected = (
        '"--no_pile"',
        '"--test_stones"',
        '"--enforce_hydraulic_limits"',
        '"env.mound_grain_count": 0',
        '"env.mound_grain_count": 100',
        "args_cli.enable_cameras = True",
        "env_cfg.enable_cab_sensors = not bool(args_cli.browser)",
        "env_cfg.enable_browser_camera = bool(args_cli.browser)",
        "env_cfg.enable_twin_side_camera = bool(args_cli.browser)",
        "teleop_actuator.stiffness = 5.0e8",
        "teleop_actuator.damping = 5.0e7",
        "frame_rgb = browser_rgb(raw_env)",
        'choices=("cab", "front")',
        'args_cli.view == "cab"',
        "activate_front_view(raw_env)",
        '"--verify_cab_view"',
    )
    for fragment in expected:
        assert fragment in source


def test_browser_hud_preserves_collision_and_spillage_contract(repo_root: Path) -> None:
    source = (repo_root / "data_pipeline" / "mathscavator9000" / "teleop" / "browser_teleop.html").read_text(
        encoding="utf-8"
    )
    expected = (
        'src="/twin_side.jpg"',
        'src="/twin_top.jpg"',
        "function startSnapshotLoop(image, path)",
        'id="latest-rejection"',
        'id="collision-gate-warning"',
        "state.attempt_collision_gate_failed",
        "!!state.collision_gate_enabled && !!state.recording && !!state.attempt_collision_gate_failed",
        "collisionGateWarning.textContent = 'TRUCK COLLISION \\u2014 ATTEMPT WILL BE REJECTED'",
        "collection_rejection_reasons",
        "collection_last_quality",
        "state.acceptance_spillage_ratio",
        "pending until carry",
        "function renderJointValues(rawJoints)",
        "renderJointValues(state.joint_pos_rad)",
    )
    for fragment in expected:
        assert fragment in source
    assert "LIVE TRUCK COLLISION" not in source


def test_environment_preserves_collision_and_sensor_signal_contract(repo_root: Path) -> None:
    source = (repo_root / "robots" / "mathscavator9000" / "env.py").read_text(encoding="utf-8")
    expected = (
        'spawn_visible_cab_camera_model("/World/envs/env_.*")',
        "if self._n_grains > 0:",
        "if self._grains is None:",
        "self.particles_per_env > 0",
        '"joint_pos_rad"',
        "_t(self._robot.data.joint_pos)[env_id, self._joint_idx]",
        "collision_samples = np.concatenate",
        "physical_truck_contact and (",
        "truck_signed_distance_m <= float(TRUCK_COLLISION_CLEARANCE_M)",
        "self._bucket_truck_contact.data.force_matrix_w_history",
        "contact_magnitudes.sum(dim=(2, 3)).amax(dim=1)",
        "joint.CreateLowerLimitAttr(0.0)",
        "joint.CreateUpperLimitAttr(0.0)",
        "write_joint_position_limit_to_sim_index",
        '"truck_collision_clearance_threshold_m"',
        '"truck_clearance_m"',
    )
    for fragment in expected:
        assert fragment in source


def test_replay_and_hud_share_pressure_warning_contract(repo_root: Path) -> None:
    replay_source = (
        repo_root / "data_pipeline" / "mathscavator9000" / "replay" / "capture_teleop_replay.py"
    ).read_text(encoding="utf-8")
    hud_source = (repo_root / "data_pipeline" / "mathscavator9000" / "replay" / "hud_video.py").read_text(
        encoding="utf-8"
    )
    for source in (replay_source, hud_source):
        assert '"PRESSURE PROXY AT LIMIT"' in source
        assert "0.99 * limit" in source
        assert "max(pressure) >= 345.0" not in source
    assert 'replay_title = "ISAACSIM/PHYSX REPLAY"' in replay_source
    assert "def _draw_digital_twin(" in replay_source
    assert "twin_side_rgb: np.ndarray" in replay_source
    assert "twin_top_rgb: np.ndarray" in replay_source
    assert 'float(row[f"actual_{joint}"])' in replay_source
    assert '"--video_capture_hz"' in replay_source
    assert '"--enforce_hydraulic_limits"' in replay_source
    assert "choices=(10, 60)" in replay_source
    assert "env_cfg.sim.render_interval = capture_stride" in replay_source
    assert "raw_env.scene.update = _update_scene_and_capture" in replay_source
    assert "video_samples_per_control" in replay_source
    assert "BUCKET_LOAD_GAUGE_MAX_KG = 5_000.0" in replay_source
    assert '"ACTUATOR SATURATED"' in replay_source
    assert "EXACT MODEL / SIDE" not in replay_source
    assert "EXACT MODEL / TOP" not in replay_source
