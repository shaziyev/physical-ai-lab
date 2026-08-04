"""Isaac Lab DirectRLEnv config for the BC excavator task."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from data_pipeline.mathscavator9000.contracts.reaction_signal import REACTION_WINDOW_SAMPLES
from data_pipeline.mathscavator9000.contracts.success_metrics import MIN_SUCCESS_DELIVERED_MASS_KG

from .constants import (
    ACTION_MODE_RATE_DIRECT,
    DEFAULT_EPISODE_S,
    EXCAVATOR_BASE_Z,
    EXCAVATOR_USD,
    FOLD,
    JOINT_NAMES,
    KINEMATIC_TRUCK_USD,
    MAX_JOINT_RATE_RAD_S,
    OBS_DIM,
)
from .hydraulics import (
    BUCKET_NOMINAL_PAYLOAD_KG,
    CYLINDER_PRESSURE_LIMIT_BAR,
    MATERIAL_DENSITY_KG_M3,
)
from .sensors import (
    browser_camera_cfg_from_mount,
    browser_side_camera_cfg_from_mount,
    camera_cfg_from_mount,
    lidar_cfg_from_mount,
    side_camera_cfg_from_mount,
    twin_side_camera_cfg,
    twin_top_camera_cfg,
)


@configclass
class ExcavatorDigEnvCfg(DirectRLEnvCfg):
    decimation = 6
    episode_length_s = DEFAULT_EPISODE_S
    action_space = 4
    observation_space = OBS_DIM
    state_space = 0
    seed = 42

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 60.0, render_interval=6)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=22.0, replicate_physics=True)

    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(EXCAVATOR_USD), activate_contact_sensors=False),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, float(EXCAVATOR_BASE_Z)),
            joint_pos={name: float(value) for name, value in zip(JOINT_NAMES, FOLD)},
        ),
        actuators={
            "all": ImplicitActuatorCfg(
                joint_names_expr=list(JOINT_NAMES),
                stiffness=5.0e7,
                damping=5.0e6,
                effort_limit_sim=5.0e6,
            ),
            "elevation": ImplicitActuatorCfg(
                joint_names_expr=["elevation_joint"],
                stiffness=5.0e9,
                damping=5.0e8,
                effort_limit_sim=5.0e8,
            ),
        },
    )

    # One bucket body filtered against all DEM grains. PhysX reports the
    # solver contact impulse divided by dt; six native-rate samples provide
    # the shared 100 ms soil-only RMS signal.
    bucket_soil_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/stick_bucket_link",
        update_period=0.0,
        history_length=REACTION_WINDOW_SAMPLES,
        filter_prim_paths_expr=["/World/envs/env_.*/grain_.*"],
        debug_vis=False,
    )
    # A separate one-to-one filtered view catches real contact with the truck,
    # including the bed floor and inner walls that must remain geometrically
    # open so material can be dumped into them.
    bucket_truck_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/stick_bucket_link",
        update_period=0.0,
        history_length=REACTION_WINDOW_SAMPLES,
        filter_prim_paths_expr=["/World/envs/env_.*/HaulTruck"],
        debug_vis=False,
    )

    # DEM soil.
    # Explicit debug grids use grain_diameter; the default mound samples the
    # full stone_min_diameter..stone_max_diameter range below.
    grain_diameter = 0.20
    grain_spacing_scale = 1.08
    grain_density = MATERIAL_DENSITY_KG_M3
    grain_static_friction = 0.90
    grain_dynamic_friction = 0.82
    grain_restitution = 0.0
    grain_contact_offset_scale = 0.20
    grain_linear_damping = 0.20
    grain_angular_damping = 0.20
    grain_max_depenetration_velocity = 0.5
    grain_solver_position_iterations = 8
    grain_solver_velocity_iterations = 1
    grain_sleep_threshold = 0.01
    grain_stabilization_threshold = 0.02
    # All-zero grid dimensions select the realistic 3,000-stone mound.
    dem_grid_nx = 0
    dem_grid_ny = 0
    dem_grid_layers = 0
    mound_grain_count = 3000
    mound_center_xy = (0.0, 6.0)
    mound_base_radii = (5.60, 3.40)
    mound_height = 6.60
    stone_min_diameter = 0.10
    stone_max_diameter = 1.00
    mound_seed = 0
    soil_lo = (-2.85, 3.45, 0.02)
    soil_hi = (2.85, 8.55, 2.22)

    # MDP action semantics.
    action_mode = ACTION_MODE_RATE_DIRECT
    max_joint_rate_rad_s = tuple(float(value) for value in MAX_JOINT_RATE_RAD_S)
    # Retained only for explicit ``legacy_delta`` v3a ablations and old
    # checkpoint replay. Rate mode is independent of control decimation.
    action_scale = 0.102
    action_filter_alpha = 0.0
    # Learned task time is independent of the simulator's safety timeout.
    # All new demonstrations and rollouts use a fixed 25 s / 250-step clock.
    episode_progress_horizon_s = 25.0
    # Teleoperation can opt into game-style controls that cancel any remaining
    # position-target error as soon as a key is released. Keep this disabled for
    # the policy MDP so existing demonstrations and checkpoints retain their
    # original action semantics.
    snap_target_to_actual_on_release = False
    # Default to the actuator behavior used to collect the supplied reference
    # trajectories. Enable only after validating MathWorks pin coordinates
    # against the imported USD joint frames.
    enforce_hydraulic_limits = False
    # Prevent an integrated position target from winding far past a joint that
    # is blocked by soil or the ground. A tighter, configuration-dependent
    # hydraulic pressure/flow envelope is optionally applied at every physics
    # substep when enforce_hydraulic_limits is true.
    max_target_tracking_error_rad = (0.20, 0.10, 0.10, 0.10)
    reset_joint_noise = 0.0
    terminate_on_success = False
    success_delivered_mass_kg = MIN_SUCCESS_DELIVERED_MASS_KG

    # Assets and contact materials.
    truck_usd = str(KINEMATIC_TRUCK_USD)
    # Opt-in articulated collision truck used by physical evaluation.  The
    # default remains the legacy kinematic asset so existing datasets and
    # checkpoint comparisons do not silently change.
    truck_rigged = False
    static_friction = 0.82

    # Optional Cosmos3 Nano cab perception suite. Teleop enables it by default;
    # state-only training/evaluation can leave it disabled to avoid RTX cost.
    enable_cab_sensors = False
    cab_cam = camera_cfg_from_mount()
    cab_lidar = lidar_cfg_from_mount()
    # Optional RGB-only views used by three-stream VLA data collection. They
    # default off, so state-only and existing front RGB-D pipelines pay no
    # rendering or memory cost.
    enable_side_cameras = False
    cab_left_cam = side_camera_cfg_from_mount("left")
    cab_right_cam = side_camera_cfg_from_mount("right")
    # Browser teleoperation uses a separate 960x540 RGB-only renderer. This
    # avoids stretching the 128x128 policy observation and avoids extra depth.
    enable_browser_camera = False
    browser_cam = browser_camera_cfg_from_mount()
    # Display-only high-resolution twins of the 128x128 policy side cameras,
    # for recorded rollouts. Same mount and lens, so the framing matches the
    # policy observation exactly; only the sampling density differs.
    enable_browser_side_cameras = False
    browser_left_cam = browser_side_camera_cfg_from_mount("left")
    browser_right_cam = browser_side_camera_cfg_from_mount("right")
    # Exact-model side/top renders for the browser and replay digital twin.
    # enable_twin_cameras is retained as the both-views compatibility switch;
    # interactive teleop can enable the side and top renderers independently.
    enable_twin_cameras = False
    enable_twin_side_camera = False
    enable_twin_top_camera = False
    twin_side_cam = twin_side_camera_cfg()
    twin_top_cam = twin_top_camera_cfg()

    # Observation/load normalization.
    bucket_mass_ref_kg = BUCKET_NOMINAL_PAYLOAD_KG
    bucket_force_ref_n = 1_000_000.0
    pressure_proxy_max_bar = CYLINDER_PRESSURE_LIMIT_BAR
    load_signal_filter_tau_s = 0.10
    cab_imu_offset_b = (0.0, 0.0, 2.95)

    # Viewer convenience.
    # Centered on the excavator's +Y longitudinal axis for a true head-on view.
    # The elevation keeps the enlarged stone pile from obscuring the machine.
    viewer_eye = (0.0, 24.0, 8.5)
    viewer_target = (0.0, 0.0, 3.8)
