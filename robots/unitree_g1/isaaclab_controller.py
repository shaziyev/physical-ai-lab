"""Isaac Lab articulation configuration and SONIC/WBC runtime adapter."""

from __future__ import annotations

import math
from pathlib import Path

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from .controller import (
    ARM_KD,
    ARM_KP,
    BASE_INIT_Z,
    DEFAULT29,
    KDS15,
    KPS15,
    NUM_ACTIONS,
    NUM_JOINTS,
    TORQUE_LIMITS,
    WBC_JOINT_ORDER,
    SonicWbcController,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_G1_USD = PROJECT_ROOT / "assets" / "unitree_g1" / "g1_gear_wbc.usda"


def make_g1_articulation_cfg(
    prim_path: str = "/World/UnitreeG1",
    usd_path: Path = DEFAULT_G1_USD,
) -> ArticulationCfg:
    """Build the validated 29-DOF PhysX articulation configuration."""

    if not usd_path.is_file():
        raise FileNotFoundError(usd_path)
    legs_and_waist = list(WBC_JOINT_ORDER[:NUM_ACTIONS])
    arms = list(WBC_JOINT_ORDER[NUM_ACTIONS:])
    return ArticulationCfg(
        prim_path=prim_path,
        articulation_root_prim_path="/Geometry/pelvis",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=100.0,
                max_angular_velocity=100.0,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                fix_root_link=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, BASE_INIT_Z + 0.01),
            joint_pos={
                ".*_hip_pitch_joint": -0.10,
                ".*_knee_joint": 0.30,
                ".*_ankle_pitch_joint": -0.20,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "sonic_legs_waist": ImplicitActuatorCfg(
                joint_names_expr=legs_and_waist,
                stiffness={name: float(value) for name, value in zip(legs_and_waist, KPS15)},
                damping={name: float(value) for name, value in zip(legs_and_waist, KDS15)},
                effort_limit_sim={
                    name: float(value) for name, value in zip(legs_and_waist, TORQUE_LIMITS[:NUM_ACTIONS])
                },
            ),
            "sonic_arms": ImplicitActuatorCfg(
                joint_names_expr=arms,
                stiffness=ARM_KP,
                damping=ARM_KD,
                effort_limit_sim={name: float(value) for name, value in zip(arms, TORQUE_LIMITS[NUM_ACTIONS:])},
            ),
        },
    )


class SonicWbcWalker:
    """Drive an initialized Isaac Lab G1 articulation with SONIC/WBC."""

    FALL_HEIGHT_M = 0.45

    def __init__(self, articulation, device: str | None = None) -> None:
        joint_ids, names = articulation.find_joints(WBC_JOINT_ORDER, preserve_order=True)
        if list(names) != WBC_JOINT_ORDER or len(joint_ids) != NUM_JOINTS:
            raise RuntimeError(
                f"G1 USD joint order does not match SONIC/WBC: expected={WBC_JOINT_ORDER}, found={list(names)}"
            )
        self._asset = articulation
        self._joint_ids = [int(value) for value in joint_ids]
        self._device = str(device or articulation.device)
        self._controller = SonicWbcController("cpu")
        self._command = np.zeros(3, dtype=np.float32)
        self._arm_targets = np.zeros(NUM_JOINTS - NUM_ACTIONS, dtype=np.float32)
        self._fallen = False

    @property
    def fallen(self) -> bool:
        return self._fallen

    @property
    def root_position(self) -> np.ndarray:
        return self._asset.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)

    def reset(self, xy: tuple[float, float] = (0.0, 0.0), yaw: float = 0.0) -> None:
        self._controller.reset()
        self._command.fill(0.0)
        self._fallen = False
        root_pose = torch.tensor(
            [
                [
                    float(xy[0]),
                    float(xy[1]),
                    BASE_INIT_Z + 0.01,
                    0.0,
                    0.0,
                    math.sin(0.5 * yaw),
                    math.cos(0.5 * yaw),
                ]
            ],
            device=self._device,
            dtype=torch.float32,
        )
        self._asset.write_root_pose_to_sim_index(root_pose=root_pose)
        self._asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=self._device, dtype=torch.float32)
        )
        default = torch.as_tensor(DEFAULT29[None], device=self._device, dtype=torch.float32)
        self._asset.write_joint_position_to_sim_index(
            position=default,
            joint_ids=self._joint_ids,
        )
        self._asset.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(default),
            joint_ids=self._joint_ids,
        )
        self._asset.set_joint_position_target_index(
            target=default,
            joint_ids=self._joint_ids,
        )

    def set_command(self, vx: float, vy: float = 0.0, yaw_rate: float = 0.0) -> None:
        self._command[:] = (float(vx), float(vy), float(yaw_rate))

    def stop(self) -> None:
        self._command.fill(0.0)

    def on_physics_step(self) -> None:
        data = self._asset.data
        if float(data.root_pos_w[0, 2]) < self.FALL_HEIGHT_M:
            self._fallen = True
        joint_position = data.joint_pos[0, self._joint_ids].detach().cpu().numpy()
        joint_velocity = data.joint_vel[0, self._joint_ids].detach().cpu().numpy()
        angular_velocity = data.root_ang_vel_b[0].detach().cpu().numpy()
        gravity = data.projected_gravity_b[0].detach().cpu().numpy()
        targets15 = self._controller.joint_targets(
            self._command,
            angular_velocity,
            gravity,
            joint_position,
            joint_velocity,
        )
        targets29 = np.concatenate([targets15, self._arm_targets]).astype(np.float32)
        self._asset.set_joint_position_target_index(
            target=torch.as_tensor(targets29[None], device=self._device),
            joint_ids=self._joint_ids,
        )
