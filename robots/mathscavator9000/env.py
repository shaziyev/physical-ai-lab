"""PhysX DEM excavator environment for BC replay and evaluation."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg, RigidObjectCollection, RigidObjectCollectionCfg
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import Camera, ContactSensor, MultiMeshRayCaster
from isaaclab.sim.schemas.schemas import activate_contact_sensors, define_rigid_body_properties
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from robots.komatsu_hd785.truck_layout import TruckLayout
from robots.komatsu_hd785.truck_rig import JOINT_NAMES as TRUCK_JOINT_NAMES
from robots.komatsu_hd785.truck_rig import LINK_NAMES as TRUCK_LINK_NAMES
from robots.komatsu_hd785.truck_rig import articulation_cfg as truck_articulation_cfg
from robots.komatsu_hd785.truck_rig import finalize_colliders as finalize_truck_colliders

from .constants import (
    ACTION_MODE_RATE,
    ACTION_MODE_RATE_DIRECT,
    ACTION_MODES,
    BED_COUNT_HI,
    BED_COUNT_LO,
    BED_RIM_Z,
    BED_Z_HI,
    BED_Z_LO,
    BUCKET_LINK,
    BUCKET_LOCAL_BOX_MAX,
    BUCKET_LOCAL_BOX_MIN,
    BUCKET_LOCAL_CORNERS,
    FOLD,
    JOINT_LOWER,
    JOINT_NAMES,
    JOINT_UPPER,
    PIT_CENTER,
    PLATFORM_ELEVATION,
    POD_CENTER,
    POD_SIZE,
    RAMP_CENTER,
    RAMP_LENGTH,
    RAMP_ORIENTATION_XYZW,
    RAMP_THICKNESS,
    RAMP_WIDTH,
    STONE_USD,
    TRUCK_COLLISION_CLEARANCE_M,
    TRUCK_CONTACT_FORCE_THRESHOLD_N,
    TRUCK_TRANSLATION,
)
from .env_cfg import ExcavatorDigEnvCfg
from .hydraulics import (
    JOINT_DAMPING_NM_S_RAD,
    JOINT_EFFORT_LIMIT_NM,
    JOINT_STIFFNESS_NM_RAD,
    JOINT_VELOCITY_LIMIT_RAD_S,
    cylinder_pressure_bar,
    hydraulic_effort_bounds,
    hydraulic_velocity_bounds,
)
from .logging_utils import install_grain_log_filter
from .pile import realistic_stone_pile, regular_grid_positions
from .ramp_layout import validate_ramp_elevation_range
from .rl_logic import EnvState, build_observations
from .sensors import lidar_cfg_from_mount, spawn_visible_cab_camera_model

install_grain_log_filter()


def _t(value):
    return value.torch if hasattr(value, "torch") else value


class ExcavatorDigEnv(DirectRLEnv):
    cfg: ExcavatorDigEnvCfg

    def __init__(self, cfg: ExcavatorDigEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        joint_ids, _ = self._robot.find_joints(JOINT_NAMES, preserve_order=True)
        elevation_joint_ids, _ = self._robot.find_joints(["elevation_joint"], preserve_order=True)
        bucket_ids, _ = self._robot.find_bodies(BUCKET_LINK)
        cab_ids, _ = self._robot.find_bodies("base_chassis_link")
        self._joint_ids = [int(i) for i in joint_ids]
        self._joint_idx = torch.as_tensor(self._joint_ids, device=self.device, dtype=torch.long)
        self._elevation_joint_id = int(elevation_joint_ids[0])
        self._bucket_id = int(bucket_ids[0])
        self._cab_body_id = int(cab_ids[0])

        self.j_lower = torch.as_tensor(JOINT_LOWER, device=self.device, dtype=torch.float32)
        self.j_upper = torch.as_tensor(JOINT_UPPER, device=self.device, dtype=torch.float32)
        self._max_target_error = torch.as_tensor(
            self.cfg.max_target_tracking_error_rad, device=self.device, dtype=torch.float32
        )
        self._action_mode = str(self.cfg.action_mode).strip().lower()
        if self._action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}; got {self.cfg.action_mode!r}")
        if not np.isfinite(float(self.cfg.episode_progress_horizon_s)) or float(
            self.cfg.episode_progress_horizon_s
        ) <= 0.0:
            raise ValueError(
                "episode_progress_horizon_s must be finite and positive; "
                f"got {self.cfg.episode_progress_horizon_s!r}"
            )
        configured_rates = np.asarray(self.cfg.max_joint_rate_rad_s, dtype=np.float32)
        if (
            configured_rates.shape != (4,)
            or not np.all(np.isfinite(configured_rates))
            or np.any(configured_rates <= 0.0)
        ):
            raise ValueError(
                "max_joint_rate_rad_s must contain four finite positive rates; "
                f"got {self.cfg.max_joint_rate_rad_s!r}"
            )
        self._max_joint_rate = torch.as_tensor(configured_rates, device=self.device, dtype=torch.float32)
        self._bbox_min = torch.as_tensor(BUCKET_LOCAL_BOX_MIN, device=self.device, dtype=torch.float32)
        self._bbox_max = torch.as_tensor(BUCKET_LOCAL_BOX_MAX, device=self.device, dtype=torch.float32)
        self._bucket_corners = torch.as_tensor(BUCKET_LOCAL_CORNERS, device=self.device, dtype=torch.float32)

        self.actions = torch.zeros((self.num_envs, 4), device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        self._action_reanchored = torch.zeros_like(self.actions, dtype=torch.bool)
        self._action_target_clipped = torch.zeros_like(self.actions, dtype=torch.bool)
        self._cmd_target = _t(self._robot.data.default_joint_pos)[:, self._joint_idx].clone()
        self._obs_buf = torch.zeros((self.num_envs, self.cfg.observation_space), device=self.device)
        self._rew_buf = torch.zeros(self.num_envs, device=self.device)
        self.states = [EnvState() for _ in range(self.num_envs)]
        self._truck_layouts = [TruckLayout() for _ in range(self.num_envs)]
        self._ramp_elevations = np.full(self.num_envs, float(PLATFORM_ELEVATION), dtype=np.float32)
        self.bucket_mass_ref_kg = max(float(self.cfg.bucket_mass_ref_kg), 1.0)
        self.bucket_force_ref_n = max(float(self.cfg.bucket_force_ref_n), 1.0)
        self._pressure_max_bar = torch.as_tensor(
            self.cfg.pressure_proxy_max_bar, device=self.device, dtype=torch.float32
        )
        self._joint_stiffness = torch.as_tensor(JOINT_STIFFNESS_NM_RAD, device=self.device, dtype=torch.float32)
        self._joint_damping = torch.as_tensor(JOINT_DAMPING_NM_S_RAD, device=self.device, dtype=torch.float32)
        self._states_fresh = False
        self._sync_states_from_sim(reset_episode=True)
        self._set_camera()

    @property
    def particles_per_env(self) -> int:
        return int(getattr(self, "_n_grains", 0))

    def load_telemetry(self, env_id: int = 0) -> dict[str, object]:
        """Return browser-safe, explicitly labeled estimated load telemetry."""

        env_id = int(env_id)
        state = self.states[env_id]
        joint_pos = _t(self._robot.data.joint_pos)[env_id, self._joint_idx].detach().cpu().tolist()
        joint_target = self._cmd_target[env_id].detach().cpu().tolist()
        return {
            "bucket_mass_kg": float(state.bucket_mass_kg),
            "bucket_mass_ref_kg": float(self.bucket_mass_ref_kg),
            "delivered_mass_kg": float(state.delivered_mass_kg),
            "bucket_reaction_force_n": float(state.bucket_reaction_force_n),
            "bucket_force_ref_n": float(self.bucket_force_ref_n),
            "bucket_pos_m": [float(value) for value in state.bucket_pos],
            "bucket_low_z_m": float(state.bucket_low[2]),
            "grain_count": int(state.load),
            "pressure_proxy_bar": [float(value) for value in state.pressure_proxy_bar],
            "pressure_proxy_max_bar": [float(value) for value in self._pressure_max_bar.detach().cpu().tolist()],
            "hydraulic_limits_enforced": bool(self.cfg.enforce_hydraulic_limits),
            "action_mode": self._action_mode,
            "max_joint_rate_rad_s": [float(value) for value in self._max_joint_rate.detach().cpu().tolist()],
            "cylinder_load_proxy": [float(value) for value in state.cylinder_load_proxy],
            "imu_lin_acc_b": [float(value) for value in state.imu_lin_acc_b],
            "imu_ang_vel_b": [float(value) for value in state.imu_ang_vel_b],
            "ground_or_soil_contact": bool(state.in_material or float(state.bucket_low[2]) <= 0.02),
            "truck_collision": bool(state.truck_collision),
            "collision_steps": int(state.collision_steps),
            "truck_contact_force_n": float(state.truck_contact_force_n),
            "truck_clearance_m": float(state.truck_signed_distance_m),
            "truck_collision_clearance_threshold_m": float(TRUCK_COLLISION_CLEARANCE_M),
            # Actual simulated articulation state drives the HUD digital twin;
            # the target is included only as a compact tracking reference.
            "joint_pos_rad": [float(value) for value in joint_pos],
            "joint_target_rad": [float(value) for value in joint_target],
            "joint_names": ["swing", "boom", "stick", "bucket"],
            "truck_layout": self._truck_layouts[env_id].to_dict(),
            "ramp_elevation_m": float(self._ramp_elevations[env_id]),
            "ramp_elevation_delta_m": float(self._ramp_elevations[env_id] - PLATFORM_ELEVATION),
        }

    def _setup_scene(self) -> None:
        if bool(self.cfg.enforce_hydraulic_limits):
            actuator = self.cfg.robot_cfg.actuators["all"]
            actuator.stiffness = {name: value for name, value in zip(JOINT_NAMES, JOINT_STIFFNESS_NM_RAD)}
            actuator.damping = {name: value for name, value in zip(JOINT_NAMES, JOINT_DAMPING_NM_S_RAD)}
            actuator.effort_limit_sim = {name: value for name, value in zip(JOINT_NAMES, JOINT_EFFORT_LIMIT_NM)}
            actuator.velocity_limit_sim = {name: value for name, value in zip(JOINT_NAMES, JOINT_VELOCITY_LIMIT_RAD_S)}
        self._robot = Articulation(self.cfg.robot_cfg)
        self._configure_elevation_joint("/World/envs/env_0/Robot/root_joint")
        # Author the reporter only on the bucket rigid body. Asset-wide
        # activation also touches an identically named collision child in this
        # USD and confuses the PhysX filtered-contact view.
        activate_contact_sensors("/World/envs/env_0/Robot/stick_bucket_link")
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self._robot

        self._spawn_static_scene("/World/envs/env_.*")
        self._deck = RigidObject(
            RigidObjectCfg(
                prim_path="/World/envs/env_.*/pod_deck",
                spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(pos=POD_CENTER),
            )
        )
        self.scene.rigid_objects["deck"] = self._deck
        self._ramp = RigidObject(
            RigidObjectCfg(
                prim_path="/World/envs/env_.*/pod_ramp",
                spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=RAMP_CENTER,
                    rot=RAMP_ORIENTATION_XYZW,
                ),
            )
        )
        self.scene.rigid_objects["ramp"] = self._ramp
        self._truck = None
        self._truck_is_articulation = False
        if self.cfg.truck_usd:
            if bool(getattr(self.cfg, "truck_rigged", False)):
                self._truck = Articulation(
                    truck_articulation_cfg(
                        "/World/envs/env_.*/HaulTruck",
                        TRUCK_TRANSLATION,
                        fix_root_link=False,
                    )
                )
                self._truck_is_articulation = True
                self.scene.articulations["truck"] = self._truck
                for env_id in range(int(self.cfg.scene.num_envs)):
                    finalize_truck_colliders(f"/World/envs/env_{env_id}/HaulTruck")
                self.cfg.bucket_truck_contact.filter_prim_paths_expr = [
                    f"/World/envs/env_.*/HaulTruck/{link}" for link in TRUCK_LINK_NAMES
                ]
            else:
                truck_cfg = RigidObjectCfg(
                    prim_path="/World/envs/env_.*/HaulTruck",
                    spawn=None,
                    init_state=RigidObjectCfg.InitialStateCfg(pos=TRUCK_TRANSLATION),
                )
                self._truck = RigidObject(truck_cfg)
                self.scene.rigid_objects["truck"] = self._truck
        spawn_visible_cab_camera_model("/World/envs/env_.*")
        self._grain_pos0 = self._grain_grid()
        self._n_grains = int(self._grain_pos0.shape[0])
        self._grains = None
        self._bucket_soil_contact = None
        if self._n_grains > 0:
            self._grains = RigidObjectCollection(self._grain_collection_cfg(self._grain_pos0))
            self.scene.rigid_object_collections["grains"] = self._grains
            # PhysX requires one filter expression per partner body; a single
            # wildcard cannot aggregate 3,000 contacts into one filter slot.
            self.cfg.bucket_soil_contact.filter_prim_paths_expr = [
                f"/World/envs/env_.*/grain_{index}" for index in range(self._n_grains)
            ]
            self._bucket_soil_contact = ContactSensor(self.cfg.bucket_soil_contact)
            self.scene.sensors["bucket_soil_contact"] = self._bucket_soil_contact
        self._bucket_truck_contact = None
        if self._truck is not None:
            self._bucket_truck_contact = ContactSensor(self.cfg.bucket_truck_contact)
            self.scene.sensors["bucket_truck_contact"] = self._bucket_truck_contact

        if bool(self.cfg.enable_cab_sensors):
            self.scene.sensors["cab_cam"] = Camera(self.cfg.cab_cam)
            lidar_cfg = self.cfg.cab_lidar if self._n_grains > 0 else lidar_cfg_from_mount(include_grains=False)
            self.scene.sensors["cab_lidar"] = MultiMeshRayCaster(lidar_cfg)
        if bool(self.cfg.enable_side_cameras):
            self.scene.sensors["cab_left_cam"] = Camera(self.cfg.cab_left_cam)
            self.scene.sensors["cab_right_cam"] = Camera(self.cfg.cab_right_cam)
        if bool(self.cfg.enable_browser_camera):
            self.scene.sensors["browser_cam"] = Camera(self.cfg.browser_cam)
        if bool(getattr(self.cfg, "enable_browser_side_cameras", False)):
            self.scene.sensors["browser_left_cam"] = Camera(self.cfg.browser_left_cam)
            self.scene.sensors["browser_right_cam"] = Camera(self.cfg.browser_right_cam)
        if bool(self.cfg.enable_twin_cameras) or bool(self.cfg.enable_twin_side_camera):
            self.scene.sensors["twin_side_cam"] = Camera(self.cfg.twin_side_cam)
        if bool(self.cfg.enable_twin_cameras) or bool(self.cfg.enable_twin_top_camera):
            self.scene.sensors["twin_top_cam"] = Camera(self.cfg.twin_top_cam)

        light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9))
        light_cfg.func("/World/Light", light_cfg)

    @staticmethod
    def _configure_elevation_joint(prim_path: str) -> None:
        """Insert a bounded vertical joint below a world-fixed anchor link."""

        import omni.usd
        from pxr import Sdf, UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid() or not prim.IsA(UsdPhysics.FixedJoint):
            raise RuntimeError(f"Expected a fixed excavator root joint at {prim_path}")
        robot_path = prim_path.rsplit("/", 1)[0]
        anchor_path = f"{robot_path}/elevation_anchor"
        base_path = f"{robot_path}/base_link"
        anchor = UsdGeom.Xform.Define(stage, anchor_path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(anchor)
        UsdPhysics.MassAPI.Apply(anchor).CreateMassAttr(1.0)
        UsdPhysics.FixedJoint(prim).GetBody1Rel().SetTargets([Sdf.Path(anchor_path)])

        joint = UsdPhysics.PrismaticJoint.Define(stage, f"{robot_path}/elevation_joint")
        joint.GetBody0Rel().SetTargets([Sdf.Path(anchor_path)])
        joint.GetBody1Rel().SetTargets([Sdf.Path(base_path)])
        joint.CreateAxisAttr("Z")
        # Episode randomization moves this joint explicitly, then installs
        # equal runtime limits at the sampled height. Starting locked prevents
        # bucket reaction forces from lifting the complete excavator.
        joint.CreateLowerLimitAttr(0.0)
        joint.CreateUpperLimitAttr(0.0)

    def _spawn_static_scene(self, base: str) -> None:
        material = sim_utils.RigidBodyMaterialCfg(
            static_friction=float(self.cfg.static_friction),
            dynamic_friction=float(self.cfg.static_friction),
            restitution=0.0,
        )

        def box(name: str, center, size, color=(0.45, 0.43, 0.38), orientation=None) -> None:
            cfg = sim_utils.CuboidCfg(
                size=tuple(float(v) for v in size),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=material,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=1.0),
            )
            kwargs = {"orientation": orientation} if orientation is not None else {}
            cfg.func(f"{base}/{name}", cfg, translation=tuple(float(v) for v in center), **kwargs)

        # The soil is an open pile, matching the pi05_vla_2 scene. No
        # artificial containment walls participate in rendering or contact.
        box("pod_deck", POD_CENTER, POD_SIZE, (0.39, 0.39, 0.37))
        box(
            "pod_ramp",
            RAMP_CENTER,
            (RAMP_WIDTH, RAMP_LENGTH, RAMP_THICKNESS),
            (0.36, 0.36, 0.34),
            RAMP_ORIENTATION_XYZW,
        )
        for env_id in range(int(self.cfg.scene.num_envs)):
            for name in ("pod_deck", "pod_ramp"):
                define_rigid_body_properties(
                    f"/World/envs/env_{env_id}/{name}",
                    sim_utils.RigidBodyPropertiesCfg(
                        kinematic_enabled=True,
                        disable_gravity=True,
                    ),
                )

        if self.cfg.truck_usd and not bool(getattr(self.cfg, "truck_rigged", False)):
            truck_cfg = sim_utils.UsdFileCfg(
                usd_path=str(self.cfg.truck_usd),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                physics_material=material,
            )
            truck_cfg.func(f"{base}/HaulTruck", truck_cfg, translation=TRUCK_TRANSLATION)
            # UsdFileCfg only modifies an already-authored rigid-body schema.
            # This visual asset has collision meshes but no root RigidBodyAPI,
            # so explicitly define a kinematic root after the reference exists.
            for env_id in range(int(self.cfg.scene.num_envs)):
                define_rigid_body_properties(
                    f"/World/envs/env_{env_id}/HaulTruck",
                    sim_utils.RigidBodyPropertiesCfg(
                        kinematic_enabled=True,
                        disable_gravity=True,
                    ),
                )

    def set_truck_layout(self, layout: TruckLayout, env_id: int = 0) -> None:
        """Move the truck and update all task-space geometry."""

        env_id = int(env_id)
        if not 0 <= env_id < self.num_envs:
            raise IndexError(f"environment index out of range: {env_id}")
        if self._truck is None:
            raise RuntimeError("the environment has no haul-truck asset")
        self._truck_layouts[env_id] = layout
        self._write_truck_layout_to_sim(layout, env_id)
        self._states_fresh = False

    def _write_truck_layout_to_sim(self, layout: TruckLayout, env_id: int) -> None:
        """Write a stored truck pose and a clean articulation state to PhysX."""

        pose = torch.zeros((1, 7), device=self.device, dtype=torch.float32)
        pose[0, :3] = torch.as_tensor(layout.translation, device=self.device) + self.scene.env_origins[env_id]
        pose[0, 3:7] = torch.as_tensor(layout.quaternion_xyzw, device=self.device)
        env_ids = torch.as_tensor([env_id], device=self.device, dtype=torch.int32)
        self._truck.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        if self._truck_is_articulation:
            root_velocity = torch.zeros((1, 6), device=self.device, dtype=torch.float32)
            joint_position = torch.zeros((1, len(TRUCK_JOINT_NAMES)), device=self.device, dtype=torch.float32)
            joint_velocity = torch.zeros_like(joint_position)
            self._truck.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
            self._truck.write_joint_position_to_sim_index(position=joint_position, env_ids=env_ids)
            self._truck.write_joint_velocity_to_sim_index(velocity=joint_velocity, env_ids=env_ids)
            self._truck.set_joint_position_target_index(target=joint_position, env_ids=env_ids)
            self._truck.set_joint_velocity_target_index(target=joint_velocity, env_ids=env_ids)

    def truck_layout(self, env_id: int = 0) -> TruckLayout:
        return self._truck_layouts[int(env_id)]

    def _write_ramp_elevation_to_sim(self, env_ids: torch.Tensor) -> None:
        """Install stored kinematic deck/ramp poses for the selected environments."""

        ids_long = env_ids.to(device=self.device, dtype=torch.long)
        origins = self.scene.env_origins[ids_long]
        delta = torch.as_tensor(
            self._ramp_elevations[ids_long.detach().cpu().numpy()] - float(PLATFORM_ELEVATION),
            device=self.device,
            dtype=torch.float32,
        )

        deck_pose = _t(self._deck.data.default_root_pose)[ids_long].clone()
        deck_pose[:, :3] += origins
        deck_pose[:, 2] += delta
        self._deck.write_root_pose_to_sim_index(root_pose=deck_pose, env_ids=env_ids)

        ramp_pose = _t(self._ramp.data.default_root_pose)[ids_long].clone()
        ramp_pose[:, :3] += origins
        ramp_pose[:, 2] += delta
        self._ramp.write_root_pose_to_sim_index(root_pose=ramp_pose, env_ids=env_ids)

    def _lock_elevation_joint(self, elevation_delta: torch.Tensor, env_ids: torch.Tensor) -> None:
        """Lock each excavator at its sampled episode elevation."""

        position = elevation_delta.reshape(-1, 1)
        limits = torch.stack((position, position), dim=-1)
        self._robot.write_joint_position_limit_to_sim_index(
            limits=limits,
            joint_ids=[self._elevation_joint_id],
            env_ids=env_ids,
            warn_limit_violation=False,
        )

    def set_ramp_elevation(self, elevation_m: float, env_id: int = 0) -> None:
        """Vertically translate the deck, ramp, and excavator as one assembly."""

        env_id = int(env_id)
        if not 0 <= env_id < self.num_envs:
            raise IndexError(f"environment index out of range: {env_id}")
        elevation = float(elevation_m)
        if not np.isfinite(elevation) or elevation < 0.0:
            raise ValueError(f"ramp elevation must be finite and non-negative, got {elevation_m!r}")
        validate_ramp_elevation_range(elevation - float(PLATFORM_ELEVATION))
        self._ramp_elevations[env_id] = elevation
        env_ids = torch.as_tensor([env_id], device=self.device, dtype=torch.int32)
        self._write_ramp_elevation_to_sim(env_ids)
        delta = torch.as_tensor(
            [[elevation - float(PLATFORM_ELEVATION)]],
            device=self.device,
            dtype=torch.float32,
        )
        self._lock_elevation_joint(delta, env_ids)
        joint_pos = _t(self._robot.data.joint_pos)[env_id : env_id + 1].clone()
        joint_vel = _t(self._robot.data.joint_vel)[env_id : env_id + 1].clone()
        joint_pos[:, self._elevation_joint_id] = delta[:, 0]
        joint_vel[:, self._elevation_joint_id] = 0.0
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
        self._robot.set_joint_position_target_index(
            target=delta,
            joint_ids=[self._elevation_joint_id],
            env_ids=env_ids,
        )
        self._states_fresh = False

    def ramp_elevation(self, env_id: int = 0) -> float:
        return float(self._ramp_elevations[int(env_id)])

    def _grain_grid(self) -> torch.Tensor:
        explicit_grid = any(
            int(value) > 0 for value in (self.cfg.dem_grid_nx, self.cfg.dem_grid_ny, self.cfg.dem_grid_layers)
        )
        mound_count = int(self.cfg.mound_grain_count)
        if mound_count < 0:
            raise ValueError(f"mound_grain_count must be non-negative, got {mound_count}")
        if explicit_grid:
            lo = np.asarray(self.cfg.soil_lo, dtype=np.float64)
            hi = np.asarray(self.cfg.soil_hi, dtype=np.float64)
            grain = float(self.cfg.grain_diameter)
            spacing = max(grain * float(self.cfg.grain_spacing_scale), grain)
            auto = np.floor(np.maximum(hi - lo - grain, 0.0) / spacing).astype(int) + 1
            counts = tuple(
                int(configured) if int(configured) > 0 else int(max(automatic, 1))
                for configured, automatic in zip(
                    (self.cfg.dem_grid_nx, self.cfg.dem_grid_ny, self.cfg.dem_grid_layers), auto
                )
            )
            points = regular_grid_positions(
                self.cfg.soil_lo,
                self.cfg.soil_hi,
                counts,
                grain,
                self.cfg.grain_spacing_scale,
                seed=int(self.cfg.mound_seed),
            )
            self._grain_diameters = np.full(points.shape[0], grain, dtype=np.float32)
            self._grain_scales = np.full((points.shape[0], 3), grain, dtype=np.float32)
            self._grain_rotations = np.tile(np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float32), (points.shape[0], 1))
            self._grain_color_indices = np.arange(points.shape[0], dtype=np.int16) % 6
        elif mound_count > 0:
            stone_pile = realistic_stone_pile(
                count=mound_count,
                center_xy=self.cfg.mound_center_xy,
                base_z=float(self.cfg.soil_lo[2]),
                base_radii=self.cfg.mound_base_radii,
                height=float(self.cfg.mound_height),
                minimum_diameter=float(self.cfg.stone_min_diameter),
                maximum_diameter=float(self.cfg.stone_max_diameter),
                seed=int(self.cfg.mound_seed),
            )
            points = stone_pile.positions
            self._grain_diameters = stone_pile.diameters
            self._grain_scales = stone_pile.scales
            self._grain_rotations = stone_pile.rotations_xyzw
            self._grain_color_indices = stone_pile.color_indices
        else:
            points = np.empty((0, 3), dtype=np.float32)
            self._grain_diameters = np.empty(0, dtype=np.float32)
            self._grain_scales = np.empty((0, 3), dtype=np.float32)
            self._grain_rotations = np.empty((0, 4), dtype=np.float32)
            self._grain_color_indices = np.empty(0, dtype=np.int16)
        return torch.as_tensor(points, device=self.device, dtype=torch.float32)

    def _grain_collection_cfg(self, pos0: torch.Tensor) -> RigidObjectCollectionCfg:
        colors = (
            (0.24, 0.15, 0.09),
            (0.32, 0.22, 0.14),
            (0.40, 0.30, 0.20),
            (0.48, 0.39, 0.28),
            (0.27, 0.25, 0.22),
            (0.36, 0.34, 0.30),
        )
        objects = {}
        for i, p in enumerate(pos0.detach().cpu().numpy()):
            diameter = float(self._grain_diameters[i])
            spawn_cfg = sim_utils.UsdFileCfg(
                usd_path=str(STONE_USD),
                scale=tuple(float(value) for value in self._grain_scales[i]),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    max_depenetration_velocity=float(self.cfg.grain_max_depenetration_velocity),
                    linear_damping=float(self.cfg.grain_linear_damping),
                    angular_damping=float(self.cfg.grain_angular_damping),
                    solver_position_iteration_count=int(self.cfg.grain_solver_position_iterations),
                    solver_velocity_iteration_count=int(self.cfg.grain_solver_velocity_iterations),
                    sleep_threshold=float(self.cfg.grain_sleep_threshold),
                    stabilization_threshold=float(self.cfg.grain_stabilization_threshold),
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True,
                    contact_offset=max(0.002, min(0.02, diameter * float(self.cfg.grain_contact_offset_scale))),
                    rest_offset=0.0,
                ),
                mass_props=sim_utils.MassPropertiesCfg(density=float(self.cfg.grain_density)),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=float(self.cfg.grain_static_friction),
                    dynamic_friction=float(self.cfg.grain_dynamic_friction),
                    restitution=float(self.cfg.grain_restitution),
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=colors[int(self._grain_color_indices[i]) % len(colors)], roughness=0.92
                ),
            )
            objects[f"grain_{i}"] = RigidObjectCfg(
                prim_path=f"/World/envs/env_.*/grain_{i}",
                spawn=spawn_cfg,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(float(p[0]), float(p[1]), float(p[2])),
                    rot=tuple(float(value) for value in self._grain_rotations[i]),
                ),
            )
        return RigidObjectCollectionCfg(rigid_objects=objects)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        raw = torch.clamp(actions, -1.0, 1.0)
        self.prev_actions = self.actions.clone()
        # V4 direct-rate actions already represent the executed command.
        # Retain the configurable EMA only for legacy v3 raw-rate policies.
        alpha = (
            0.0
            if self._action_mode == ACTION_MODE_RATE_DIRECT
            else min(max(float(self.cfg.action_filter_alpha), 0.0), 0.99)
        )
        self.actions = alpha * self.actions + (1.0 - alpha) * raw
        self._action_reanchored.zero_()
        self._action_target_clipped.zero_()
        self._states_fresh = False

    def _apply_action(self) -> None:
        # Runs once per physics substep. Rate mode integrates rad/s using the
        # native physics dt, so its meaning is independent of policy decimation.
        # Legacy mode retains the historical rad/substep contract for v3a
        # ablations and explicit old-checkpoint replay.
        actual = _t(self._robot.data.joint_pos)[:, self._joint_idx]
        tracking_error = self._cmd_target - actual
        # On a direction reversal, discard target lag left by contact, gravity,
        # or the previous command. Otherwise the operator can hold the opposite
        # key for several frames before the joint begins moving that way.
        reversing = self.actions * tracking_error < -1.0e-6
        self._action_reanchored |= reversing
        integration_start = torch.where(reversing, actual, self._cmd_target)
        if self._action_mode in {ACTION_MODE_RATE_DIRECT, ACTION_MODE_RATE}:
            requested_delta = self.actions * self._max_joint_rate * float(self.physics_dt)
        else:
            requested_delta = self.actions * float(self.cfg.action_scale)
        if bool(self.cfg.enforce_hydraulic_limits):
            negative_velocity, positive_velocity = hydraulic_velocity_bounds(actual)
            requested_delta = torch.clamp(
                requested_delta,
                min=-negative_velocity * float(self.physics_dt),
                max=positive_velocity * float(self.physics_dt),
            )
        candidate = integration_start + requested_delta
        if bool(getattr(self.cfg, "snap_target_to_actual_on_release", False)):
            # A released teleop key means "stop this joint now". Without this,
            # the implicit actuator continues chasing up to max_target_tracking_error_rad
            # of target lag accumulated during contact, which feels like a stuck
            # key even though the input was released correctly. Snap only on the
            # active-to-neutral transition; continuously following actual while
            # neutral would let gravity ratchet the boom downward.
            neutral = torch.abs(self.actions) <= 1.0e-6
            was_active = torch.abs(self.prev_actions) > 1.0e-6
            released = neutral & was_active
            candidate = torch.where(released, actual, candidate)
        tracking_lo = actual - self._max_target_error
        tracking_hi = actual + self._max_target_error
        target_lo = tracking_lo
        target_hi = tracking_hi
        if bool(self.cfg.enforce_hydraulic_limits):
            negative_effort, positive_effort = hydraulic_effort_bounds(actual)
            velocity = _t(self._robot.data.joint_vel)[:, self._joint_idx]
            hydraulic_lo = actual + (-negative_effort + self._joint_damping * velocity) / self._joint_stiffness
            hydraulic_hi = actual + (positive_effort + self._joint_damping * velocity) / self._joint_stiffness
            target_lo = torch.maximum(target_lo, hydraulic_lo)
            target_hi = torch.minimum(target_hi, hydraulic_hi)
        bounded_target = torch.minimum(torch.maximum(candidate, target_lo), target_hi)
        bounded_target = torch.clamp(bounded_target, self.j_lower, self.j_upper)
        self._action_target_clipped |= torch.abs(bounded_target - candidate) > 1.0e-7
        self._cmd_target = bounded_target
        self._robot.set_joint_position_target_index(target=self._cmd_target, joint_ids=self._joint_ids)

    def _get_observations(self) -> dict:
        if not self._states_fresh:
            self._sync_states_from_sim(reset_episode=False)
        return {"policy": self._obs_buf}

    def _get_rewards(self) -> torch.Tensor:
        if not self._states_fresh:
            self._sync_states_from_sim(reset_episode=False)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        for i, s in enumerate(self.states):
            # Reward only new episode maxima so a grain cannot earn repeatedly
            # by leaving and re-entering the same volume.
            rewards[i] = 10.0 * max(int(s.peak_bed) - int(s.prev_peak_bed), 0) + 0.1 * max(
                int(s.peak_load) - int(s.prev_peak_load), 0
            )
            if s.truck_collision:
                rewards[i] -= 0.1
        self._rew_buf.copy_(torch.as_tensor(rewards, device=self.device))
        return self._rew_buf

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._states_fresh:
            self._sync_states_from_sim(reset_episode=False)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        if bool(self.cfg.terminate_on_success):
            success_mass_kg = max(float(self.cfg.success_delivered_mass_kg), 0.0)
            terminated = torch.as_tensor(
                [float(s.delivered_mass_kg) >= success_mass_kg for s in self.states],
                device=self.device,
                dtype=torch.bool,
            )
        else:
            terminated = torch.zeros_like(time_out)
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
        elif not torch.is_tensor(env_ids):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int32)
        env_ids = env_ids.to(device=self.device, dtype=torch.int32)
        super()._reset_idx(env_ids)
        if env_ids.numel() == 0:
            return

        ids_long = env_ids.to(dtype=torch.long)

        if self._truck is not None:
            for env_id in env_ids.detach().cpu().tolist():
                self._write_truck_layout_to_sim(self._truck_layouts[int(env_id)], int(env_id))

        joint_pos = _t(self._robot.data.default_joint_pos)[ids_long].clone()
        joint_vel = _t(self._robot.data.default_joint_vel)[ids_long].clone()
        start = torch.as_tensor(FOLD, device=self.device, dtype=torch.float32).repeat(env_ids.numel(), 1)
        noise = float(getattr(self.cfg, "reset_joint_noise", 0.0) or 0.0)
        if noise > 0.0:
            start += (torch.rand_like(start) * 2.0 - 1.0) * noise
        start = torch.clamp(start, self.j_lower, self.j_upper)
        joint_pos[:, self._joint_idx] = start
        joint_vel[:, self._joint_idx] = 0.0
        elevation_delta = torch.as_tensor(
            self._ramp_elevations[ids_long.detach().cpu().numpy()] - float(PLATFORM_ELEVATION),
            device=self.device,
            dtype=torch.float32,
        )
        self._lock_elevation_joint(elevation_delta, env_ids)
        joint_pos[:, self._elevation_joint_id] = elevation_delta
        joint_vel[:, self._elevation_joint_id] = 0.0
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
        self._cmd_target[ids_long] = start
        self.actions[ids_long] = 0.0
        self.prev_actions[ids_long] = 0.0
        self._action_reanchored[ids_long] = False
        self._action_target_clipped[ids_long] = False
        self._robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)

        if self._grains is not None:
            grain_pose = _t(self._grains.data.default_body_pose)[ids_long].clone()
            grain_vel = _t(self._grains.data.default_body_vel)[ids_long].clone()
            grain_pose[:, :, :3] += self.scene.env_origins[ids_long, None, :]
            grain_vel.zero_()
            self._grains.write_body_link_pose_to_sim_index(body_poses=grain_pose, env_ids=env_ids)
            self._grains.write_body_com_velocity_to_sim_index(body_velocities=grain_vel, env_ids=env_ids)
            self._grains.reset(env_ids=env_ids)

        self._sync_states_from_sim(reset_episode=True, env_ids=env_ids)

    def _sync_states_from_sim(self, reset_episode: bool, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long)

        joint_pos = _t(self._robot.data.joint_pos)[ids][:, self._joint_idx]
        joint_vel = _t(self._robot.data.joint_vel)[ids][:, self._joint_idx]
        applied_torque = _t(self._robot.data.applied_torque)[ids][:, self._joint_idx]
        body_pos = _t(self._robot.data.body_pos_w)[ids, self._bucket_id, :]
        body_quat = _t(self._robot.data.body_quat_w)[ids, self._bucket_id, :]
        # Shared cross-engine signal: net soil-to-bucket contact force at the
        # native 60 Hz physics rate, RMS-filtered over the last six samples
        # (100 ms). The filtered contact matrix excludes bucket weight,
        # articulation inertia and contacts with the ground or truck.
        if self._bucket_soil_contact is None:
            bucket_reaction_force = torch.zeros(ids.shape[0], device=self.device, dtype=torch.float32)
        else:
            force_history = _t(self._bucket_soil_contact.data.force_matrix_w_history)
            if force_history is None:
                bucket_reaction_force = torch.zeros(ids.shape[0], device=self.device, dtype=torch.float32)
            else:
                # (env, history, sensor body, filter pattern, xyz). Sum the
                # vector contacts before taking each sample magnitude.
                soil_force_w = force_history[ids].sum(dim=(2, 3))
                bucket_reaction_force = torch.sqrt(torch.mean(torch.sum(torch.square(soil_force_w), dim=-1), dim=1))

        if self._bucket_truck_contact is None:
            truck_contact_force = torch.zeros(ids.shape[0], device=self.device, dtype=torch.float32)
        else:
            force_history = _t(self._bucket_truck_contact.data.force_matrix_w_history)
            if force_history is None:
                truck_contact_force = torch.zeros(ids.shape[0], device=self.device, dtype=torch.float32)
            else:
                # Preserve any truck contact in the six 60 Hz substeps that
                # make up one 10 Hz control sample. Sum magnitudes instead of
                # vectors so opposing bed-floor/wall forces cannot cancel.
                contact_magnitudes = torch.linalg.vector_norm(force_history[ids], dim=-1)
                truck_contact_force = contact_magnitudes.sum(dim=(2, 3)).amax(dim=1)

        # Ideal cab IMU computed from upper-chassis rigid-body kinematics. The
        # offset acceleration includes angular acceleration and centripetal
        # terms, while subtracting gravity produces proper acceleration (+g at
        # rest), matching an accelerometer rather than world acceleration.
        cab_quat = _t(self._robot.data.body_quat_w)[ids, self._cab_body_id, :]
        cab_lin_acc_w = _t(self._robot.data.body_lin_acc_w)[ids, self._cab_body_id, :]
        cab_ang_vel_w = _t(self._robot.data.body_ang_vel_w)[ids, self._cab_body_id, :]
        cab_ang_acc_w = _t(self._robot.data.body_ang_acc_w)[ids, self._cab_body_id, :]
        cab_com_pos_b = _t(self._robot.data.body_com_pos_b)[ids, self._cab_body_id, :]
        imu_offset_b = torch.as_tensor(self.cfg.cab_imu_offset_b, device=self.device, dtype=torch.float32)
        imu_arm_b = imu_offset_b[None, :] - cab_com_pos_b
        imu_arm_w = quat_apply(cab_quat, imu_arm_b)
        imu_lin_acc_w = (
            cab_lin_acc_w
            + torch.cross(cab_ang_acc_w, imu_arm_w, dim=-1)
            + torch.cross(cab_ang_vel_w, torch.cross(cab_ang_vel_w, imu_arm_w, dim=-1), dim=-1)
        )
        gravity_w = torch.as_tensor(self.cfg.sim.gravity, device=self.device, dtype=torch.float32)
        imu_lin_acc = quat_apply_inverse(cab_quat, imu_lin_acc_w - gravity_w[None, :])
        imu_ang_vel = quat_apply_inverse(cab_quat, cab_ang_vel_w)
        origins = self.scene.env_origins[ids]
        bucket_local = body_pos - origins

        corners = self._bucket_corners[None, :, :].expand(ids.numel(), -1, -1)
        q_corners = body_quat[:, None, :].expand(-1, corners.shape[1], -1).reshape(-1, 4)
        corner_world = body_pos[:, None, :] + quat_apply(q_corners, corners.reshape(-1, 3)).reshape(ids.numel(), -1, 3)
        low_idx = torch.argmin(corner_world[:, :, 2], dim=1)
        bucket_low_local = corner_world[torch.arange(ids.numel(), device=self.device), low_idx] - origins
        bucket_corners_local = corner_world - origins[:, None, :]

        if self._grains is None:
            load_counts = np.zeros(ids.numel(), dtype=np.int64)
            load_masses = np.zeros(ids.numel(), dtype=np.float32)
            bed_counts = np.zeros(ids.numel(), dtype=np.int64)
            bed_masses = np.zeros(ids.numel(), dtype=np.float32)
            high_counts = np.zeros(ids.numel(), dtype=np.int64)
        else:
            grain_pos_w = _t(self._grains.data.body_link_pos_w)[ids]
            grain_local = grain_pos_w - origins[:, None, :]
            rel = grain_pos_w - body_pos[:, None, :]
            q = body_quat[:, None, :].expand(-1, rel.shape[1], -1).reshape(-1, 4)
            local_bucket = quat_apply_inverse(q, rel.reshape(-1, 3)).reshape(ids.numel(), rel.shape[1], 3)
            in_bucket = torch.all((local_bucket >= self._bbox_min) & (local_bucket <= self._bbox_max), dim=-1)
            in_bed = torch.zeros(grain_local.shape[:2], device=self.device, dtype=torch.bool)
            for row, env_id in enumerate(ids.detach().cpu().tolist()):
                layout = self._truck_layouts[int(env_id)]
                xy = grain_local[row, :, :2].detach()
                translation = torch.as_tensor(layout.translation[:2], device=self.device, dtype=torch.float32)
                relative = xy - translation
                c = float(np.cos(layout.yaw_rad))
                s = float(np.sin(layout.yaw_rad))
                local_x = c * relative[:, 0] + s * relative[:, 1]
                local_y = -s * relative[:, 0] + c * relative[:, 1]
                nominal = TruckLayout()
                nominal_lo = nominal.world_to_local(np.asarray([BED_COUNT_LO[0], BED_COUNT_LO[1]], dtype=np.float32))
                nominal_hi = nominal.world_to_local(np.asarray([BED_COUNT_HI[0], BED_COUNT_HI[1]], dtype=np.float32))
                in_bed[row] = (
                    (local_x >= float(nominal_lo[0]))
                    & (local_x <= float(nominal_hi[0]))
                    & (local_y >= float(nominal_lo[1]))
                    & (local_y <= float(nominal_hi[1]))
                    & (grain_local[row, :, 2] >= float(BED_Z_LO))
                    & (grain_local[row, :, 2] <= float(BED_Z_HI))
                )
            high_heap = in_bed & (grain_local[:, :, 2] >= float(BED_RIM_Z))
            load_counts = torch.sum(in_bucket, dim=1).detach().cpu().numpy().astype(np.int64)
            grain_masses = _t(self._grains.data.body_mass)[ids]
            load_masses = torch.sum(grain_masses * in_bucket.to(grain_masses.dtype), dim=1)
            load_masses = load_masses.detach().cpu().numpy().astype(np.float32)
            bed_counts = torch.sum(in_bed, dim=1).detach().cpu().numpy().astype(np.int64)
            bed_masses = torch.sum(grain_masses * in_bed.to(grain_masses.dtype), dim=1)
            bed_masses = bed_masses.detach().cpu().numpy().astype(np.float32)
            high_counts = torch.sum(high_heap, dim=1).detach().cpu().numpy().astype(np.int64)

        jp = joint_pos.detach().cpu().numpy().astype(np.float32)
        jv = joint_vel.detach().cpu().numpy().astype(np.float32)
        bp = bucket_local.detach().cpu().numpy().astype(np.float32)
        bl = bucket_low_local.detach().cpu().numpy().astype(np.float32)
        filtered_acts = self.actions[ids].detach().cpu().numpy().astype(np.float32)
        normalized_target_error = (
            (self._cmd_target[ids] - joint_pos) / torch.clamp(self._max_target_error, min=1.0e-6)
        ).detach().cpu().numpy().astype(np.float32)
        bucket_corners_np = bucket_corners_local.detach().cpu().numpy().astype(np.float32)
        raw_pressure = cylinder_pressure_bar(applied_torque[:, 1:4], joint_pos[:, 1:4])
        raw_cylinder_load_t = torch.sign(applied_torque[:, 1:4]) * raw_pressure / self._pressure_max_bar[None, :]
        raw_cylinder_load = torch.clamp(raw_cylinder_load_t, -1.0, 1.0).detach().cpu().numpy().astype(np.float32)
        raw_bucket_force = bucket_reaction_force.detach().cpu().numpy().astype(np.float32)
        raw_truck_contact_force = truck_contact_force.detach().cpu().numpy().astype(np.float32)
        raw_imu_lin_acc = imu_lin_acc.detach().cpu().numpy().astype(np.float32)
        raw_imu_ang_vel = imu_ang_vel.detach().cpu().numpy().astype(np.float32)

        n = int(ids.numel())
        obs_jp = np.empty((n, 4), dtype=np.float32)
        obs_jv = np.empty((n, 4), dtype=np.float32)
        obs_bp = np.empty((n, 3), dtype=np.float32)
        obs_bv = np.empty((n, 3), dtype=np.float32)
        obs_low_z = np.empty(n, dtype=np.float32)
        obs_filtered_action = np.empty((n, 4), dtype=np.float32)
        obs_collision = np.empty(n, dtype=np.float32)
        obs_material = np.empty(n, dtype=np.float32)
        obs_over_bed = np.empty(n, dtype=np.float32)
        obs_path = np.empty(n, dtype=np.float32)
        obs_step = np.empty(n, dtype=np.float32)
        obs_cylinder_load = np.empty((n, 3), dtype=np.float32)
        obs_bucket_mass = np.empty(n, dtype=np.float32)
        obs_delivered_mass = np.empty(n, dtype=np.float32)
        obs_bucket_force = np.empty(n, dtype=np.float32)
        obs_imu_lin_acc = np.empty((n, 3), dtype=np.float32)
        obs_imu_ang_vel = np.empty((n, 3), dtype=np.float32)
        obs_target_error = np.empty((n, 4), dtype=np.float32)
        obs_truck_distance = np.empty(n, dtype=np.float32)

        ids_cpu = ids.detach().cpu().numpy().astype(np.int64)
        dump_points = np.empty((n, 3), dtype=np.float32)
        for row, env_id in enumerate(ids_cpu):
            s = self.states[int(env_id)]
            layout = self._truck_layouts[int(env_id)]
            dump_points[row] = layout.dump_point
            old_bucket = s.bucket_pos.copy()
            old_peak_load = int(s.peak_load)
            old_peak_bed = int(s.peak_bed)
            s.prev_peak_load = old_peak_load
            s.prev_peak_bed = old_peak_bed
            s.filtered_action = filtered_acts[row]
            s.joint_pos = jp[row]
            s.joint_vel = jv[row]
            s.bucket_pos = bp[row]
            s.bucket_low = bl[row]
            s.load = int(load_counts[row])
            s.bucket_mass_kg = float(load_masses[row])
            s.in_bed = int(bed_counts[row])
            s.delivered_mass_kg = float(bed_masses[row])
            s.high_heap = int(high_counts[row])

            if reset_episode:
                s.bucket_vel[:] = 0.0
                s.reset_episode()
            else:
                tau_s = max(float(self.cfg.load_signal_filter_tau_s), 1.0e-6)
                filter_alpha = float(np.exp(-max(float(self.step_dt), 0.0) / tau_s))
                s.cylinder_load_proxy = (
                    filter_alpha * s.cylinder_load_proxy + (1.0 - filter_alpha) * raw_cylinder_load[row]
                ).astype(np.float32)
                s.bucket_reaction_force_n = float(raw_bucket_force[row])
                pressure_max_bar = self._pressure_max_bar.detach().cpu().numpy()
                s.pressure_proxy_bar = (np.abs(s.cylinder_load_proxy) * pressure_max_bar).astype(np.float32)
                s.imu_lin_acc_b = raw_imu_lin_acc[row]
                s.imu_ang_vel_b = raw_imu_ang_vel[row]
                s.bucket_vel = (s.bucket_pos - old_bucket) / max(float(self.step_dt), 1.0e-6)
                s.path_length += float(np.linalg.norm(s.bucket_pos - old_bucket))
                s.step_index += 1
                s.peak_load = max(s.peak_load, int(s.load))
                s.peak_bed = max(s.peak_bed, int(s.in_bed))

            over_bed = bool(layout.contains_bed_xy(s.bucket_pos))
            in_material = bool(
                self.particles_per_env > 0
                and np.linalg.norm(s.bucket_pos[:2] - PIT_CENTER[:2]) < 2.0
                and float(s.bucket_low[2]) < float(self.cfg.soil_hi[2]) + 0.25
            )

            collision_samples = np.concatenate(
                (
                    bucket_corners_np[row],
                    s.bucket_pos[None, :],
                    s.bucket_low[None, :],
                ),
                axis=0,
            )
            truck_signed_distance_m = float(np.min(layout.signed_distance_to_body(collision_samples)))
            physical_truck_contact = float(raw_truck_contact_force[row]) >= float(TRUCK_CONTACT_FORCE_THRESHOLD_N)
            # Require a measured PhysX contact corroborated by local proximity.
            # ContactSensor history can contain stale force immediately after
            # reset, while signed distance alone is too conservative around the
            # open bed. Neither signal can trigger rejection by itself.
            collision = physical_truck_contact and (
                truck_signed_distance_m <= float(TRUCK_COLLISION_CLEARANCE_M)
            )
            if collision and not reset_episode:
                s.collision_steps += 1
            s.truck_collision = collision
            s.truck_contact_force_n = float(raw_truck_contact_force[row])
            s.truck_signed_distance_m = truck_signed_distance_m
            s.in_material = in_material
            s.over_bed = over_bed
            obs_jp[row] = s.joint_pos
            obs_jv[row] = s.joint_vel
            obs_bp[row] = s.bucket_pos
            obs_bv[row] = s.bucket_vel
            obs_low_z[row] = s.bucket_low[2]
            obs_filtered_action[row] = s.filtered_action
            obs_collision[row] = 1.0 if s.truck_collision else 0.0
            obs_material[row] = 1.0 if s.in_material else 0.0
            obs_over_bed[row] = 1.0 if s.over_bed else 0.0
            obs_path[row] = s.path_length
            obs_step[row] = float(s.step_index)
            obs_cylinder_load[row] = s.cylinder_load_proxy
            obs_bucket_mass[row] = float(s.bucket_mass_kg)
            obs_delivered_mass[row] = float(s.delivered_mass_kg)
            obs_bucket_force[row] = float(s.bucket_reaction_force_n)
            obs_imu_lin_acc[row] = s.imu_lin_acc_b
            obs_imu_ang_vel[row] = s.imu_ang_vel_b
            obs_target_error[row] = normalized_target_error[row]
            obs_truck_distance[row] = s.truck_signed_distance_m

        obs = build_observations(
            obs_jp,
            obs_jv,
            obs_bp,
            obs_bv,
            obs_low_z,
            obs_filtered_action,
            obs_collision,
            obs_material,
            obs_over_bed,
            obs_path,
            obs_step,
            obs_cylinder_load,
            obs_bucket_mass,
            obs_delivered_mass,
            obs_bucket_force,
            obs_imu_lin_acc,
            obs_imu_ang_vel,
            obs_target_error,
            obs_truck_distance,
            episode_steps=max(
                float(self.cfg.episode_progress_horizon_s) / max(float(self.step_dt), 1.0e-8),
                1.0,
            ),
            bucket_mass_ref_kg=self.bucket_mass_ref_kg,
            bucket_force_ref_n=self.bucket_force_ref_n,
            dump_point=dump_points,
        )
        self._obs_buf[ids] = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        self._states_fresh = True

    def _set_camera(self) -> None:
        try:
            self.sim.set_camera_view(
                eye=tuple(float(v) for v in self.cfg.viewer_eye),
                target=tuple(float(v) for v in self.cfg.viewer_target),
            )
        except Exception as exc:
            warnings.warn(f"Unable to configure the Isaac Lab viewer camera: {exc}", stacklevel=2)
