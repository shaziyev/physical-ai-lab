"""Smoke-test the bucket-to-truck collision signal at a known bed contact pose."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--task-config",
    "--task_config",
    dest="task_config",
    default=str(ROOT / "tasks" / "mathscavator9000" / "loading.json"),
)
parser.add_argument("--side", choices=("left", "right"), default="left")
parser.add_argument("--grain-count", "--grain_count", dest="grain_count", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_pipeline.common.config_utils import load_task_config  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env  # noqa: E402
from robots.komatsu_hd785.truck_layout import TruckLayout  # noqa: E402
from tools.common.recording import tensor_value as _t  # noqa: E402


def main() -> int:
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    raw_env = make_replay_env(
        task_cfg,
        str(task_cfg["gym_task"]),
        1,
        10.0,
        7,
        str(args_cli.device),
        {
            "mound_grain_count": int(args_cli.grain_count),
            "dem_grid_nx": 0,
            "dem_grid_ny": 0,
            "dem_grid_layers": 0,
        },
    ).unwrapped
    raw_env.set_truck_layout(TruckLayout(side=str(args_cli.side)))
    raw_env.set_ramp_elevation(1.0)
    raw_env.reset()

    # Reproduce the bed-contact configuration visible in the browser report,
    # then sweep the two arm joints slightly to ensure a solver contact.
    base = np.asarray([2.272, 0.365, 0.539, -1.998], dtype=np.float32)
    if args_cli.side == "right":
        base[0] *= -1.0
    zero_action = torch.zeros((1, 4), device=raw_env.device)
    peak_force_n = 0.0
    detected = False
    best: dict[str, object] = {}

    for boom_offset in np.linspace(-0.18, 0.18, 7):
        for stick_offset in np.linspace(-0.18, 0.18, 7):
            target = torch.as_tensor(base, device=raw_env.device).clone()
            target[1] += float(boom_offset)
            target[2] += float(stick_offset)
            joint_pos = _t(raw_env._robot.data.joint_pos).clone()
            joint_vel = _t(raw_env._robot.data.joint_vel).clone()
            joint_pos[0, raw_env._joint_idx] = target
            joint_vel[0, raw_env._joint_idx] = 0.0
            raw_env._robot.write_joint_position_to_sim_index(position=joint_pos)
            raw_env._robot.write_joint_velocity_to_sim_index(velocity=joint_vel)
            raw_env._cmd_target[0] = target
            raw_env._robot.set_joint_position_target_index(target=joint_pos)
            for _ in range(2):
                raw_env.step(zero_action)
            state = raw_env.states[0]
            force_n = float(state.truck_contact_force_n)
            if force_n > peak_force_n:
                peak_force_n = force_n
                best = {
                    "joint_pos_rad": [float(value) for value in target],
                    "truck_contact_force_n": force_n,
                    "truck_clearance_m": float(state.truck_signed_distance_m),
                    "truck_collision": bool(state.truck_collision),
                    "bucket_pos_m": [float(value) for value in state.bucket_pos],
                }
            detected |= bool(state.truck_collision and force_n >= 1.0)

    print(f"[truck-contact] detected={detected} peak_force_n={peak_force_n:.3f} best={best}", flush=True)
    raw_env.close()
    return 0 if detected else 1


if __name__ == "__main__":
    exit_code = main()
    simulation_app.close()
    raise SystemExit(exit_code)
