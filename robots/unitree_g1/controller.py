"""Simulation-agnostic NVIDIA GR00T/SONIC controller for the Unitree G1.

The controller reproduces the decoupled whole-body-control inference graph
from the exported policy arrays. It switches between the balance policy for a
near-zero locomotion command and the locomotion policy otherwise.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_ROOT = PROJECT_ROOT / "models" / "unitree_g1" / "sonic_wbc"

WBC_JOINT_ORDER = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

NUM_JOINTS = 29
NUM_ACTIONS = 15
KPS15 = np.asarray(
    [150, 150, 150, 200, 40, 40, 150, 150, 150, 200, 40, 40, 250, 250, 250],
    dtype=np.float32,
)
KDS15 = np.asarray(
    [2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 5, 5, 5],
    dtype=np.float32,
)
DEFAULT15 = np.asarray(
    [-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0],
    dtype=np.float32,
)
DEFAULT29 = np.zeros(NUM_JOINTS, dtype=np.float32)
DEFAULT29[:NUM_ACTIONS] = DEFAULT15
TORQUE_LIMITS = np.asarray(
    [
        88,
        139,
        88,
        139,
        50,
        50,
        88,
        139,
        88,
        139,
        50,
        50,
        88,
        50,
        50,
        25,
        25,
        25,
        25,
        25,
        5,
        5,
        25,
        25,
        25,
        25,
        25,
        5,
        5,
    ],
    dtype=np.float32,
)
ARM_KP = 100.0
ARM_KD = 0.5
BASE_INIT_Z = 0.793

ANG_VEL_SCALE = 0.5
DOF_VEL_SCALE = 0.05
ACTION_SCALE = 0.25
COMMAND_SCALE = np.asarray([2.0, 2.0, 0.5], dtype=np.float32)
HEIGHT_COMMAND = 0.74
OBSERVATION_HISTORY = 6
SINGLE_OBSERVATION_SIZE = 86


def build_observation(
    locomotion_command: np.ndarray,
    angular_velocity_body: np.ndarray,
    gravity_body: np.ndarray,
    joint_position: np.ndarray,
    joint_velocity: np.ndarray,
    last_action: np.ndarray,
) -> np.ndarray:
    """Build one 86-value observation in the policy's authored order."""

    observation = np.zeros(SINGLE_OBSERVATION_SIZE, dtype=np.float32)
    observation[0:3] = np.asarray(locomotion_command, dtype=np.float32) * COMMAND_SCALE
    observation[3] = HEIGHT_COMMAND
    observation[7:10] = np.asarray(angular_velocity_body, dtype=np.float32) * ANG_VEL_SCALE
    observation[10:13] = np.asarray(gravity_body, dtype=np.float32)
    observation[13:42] = np.asarray(joint_position, dtype=np.float32) - DEFAULT29
    observation[42:71] = np.asarray(joint_velocity, dtype=np.float32) * DOF_VEL_SCALE
    observation[71:86] = np.asarray(last_action, dtype=np.float32)
    return observation


class _DecoupledPolicy:
    """Torch implementation of the exported decoupled-WBC inference graph."""

    def __init__(self, path: Path, device: str = "cpu") -> None:
        import torch

        if not path.is_file():
            raise FileNotFoundError(path)
        arrays = np.load(path, allow_pickle=False)
        self._torch = torch
        self._device = device
        self._weights = {
            name: torch.as_tensor(arrays[name], device=device, dtype=torch.float32) for name in arrays.files
        }

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        torch = self._torch
        import torch.nn.functional as functional

        with torch.inference_mode():
            weights = self._weights
            value = torch.as_tensor(
                observation,
                device=self._device,
                dtype=torch.float32,
            ).unsqueeze(0)
            estimate = functional.elu(
                functional.linear(value, weights["estimator_0_weight"], weights["estimator_0_bias"])
            )
            estimate = functional.elu(
                functional.linear(
                    estimate,
                    weights["estimator_2_weight"],
                    weights["estimator_2_bias"],
                )
            )
            estimate = functional.linear(
                estimate,
                weights["estimator_4_weight"],
                weights["estimator_4_bias"],
            )
            latent_a = estimate[:, 0:3]
            latent_b = estimate[:, 3:]
            latent_b = latent_b / latent_b.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
            actor_input = torch.cat([value[:, -SINGLE_OBSERVATION_SIZE:], latent_a, latent_b], dim=-1)
            hidden = functional.elu(
                functional.linear(
                    actor_input,
                    weights["actor_0_weight"],
                    weights["actor_0_bias"],
                )
            )
            hidden = functional.elu(functional.linear(hidden, weights["actor_2_weight"], weights["actor_2_bias"]))
            hidden = functional.elu(functional.linear(hidden, weights["actor_4_weight"], weights["actor_4_bias"]))
            action = functional.linear(
                hidden,
                weights["actor_6_weight"],
                weights["actor_6_bias"],
            )
            return action[0].cpu().numpy()


class SonicWbcController:
    """Balance/locomotion policy switch with six-frame observation history."""

    def __init__(self, device: str = "cpu") -> None:
        self._walk = _DecoupledPolicy(POLICY_ROOT / "walk.npz", device)
        self._balance = _DecoupledPolicy(POLICY_ROOT / "balance.npz", device)
        self.reset()

    def reset(self) -> None:
        self._history = deque(
            [np.zeros(SINGLE_OBSERVATION_SIZE, dtype=np.float32) for _ in range(OBSERVATION_HISTORY)],
            maxlen=OBSERVATION_HISTORY,
        )
        self._last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)

    def joint_targets(
        self,
        locomotion_command: np.ndarray,
        angular_velocity_body: np.ndarray,
        gravity_body: np.ndarray,
        joint_position: np.ndarray,
        joint_velocity: np.ndarray,
    ) -> np.ndarray:
        observation = build_observation(
            locomotion_command,
            angular_velocity_body,
            gravity_body,
            joint_position,
            joint_velocity,
            self._last_action,
        )
        self._history.append(observation)
        history = np.concatenate(list(self._history))
        command = np.asarray(locomotion_command, dtype=np.float32)
        policy = self._balance if float(np.linalg.norm(command)) <= 0.05 else self._walk
        action = policy(history).astype(np.float32)
        self._last_action = action
        return action * ACTION_SCALE + DEFAULT15
