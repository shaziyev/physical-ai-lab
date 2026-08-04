"""Verify that the excavator elevation joint holds the machine down.

The excavator hangs from a runtime-created prismatic ``elevation_joint`` that
implements per-episode ramp-elevation randomization. That joint is the only
degree of freedom able to lift the whole machine, so a missing or weak drive
lets bucket reaction forces float the excavator off its commanded elevation.

The run reports the configured drive parameters and then presses the bucket
down at full command while logging the elevation joint.

Run through Isaac Lab's Python::

    isaaclab.bat -p tools/simulation/validate/mathscavator9000/elevation_joint.py --headless
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TASK_CONFIG = ROOT / "tasks" / "mathscavator9000" / "loading.json"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-config", "--task_config", dest="task_config", default=str(DEFAULT_TASK_CONFIG))
    parser.add_argument("--press-steps", "--press_steps", dest="press_steps", type=int, default=60)
    parser.add_argument("--tolerance-m", "--tolerance_m", dest="tolerance_m", type=float, default=0.005)
    parser.add_argument("--grain-count", "--grain_count", dest="grain_count", type=int, default=400)
    parser.add_argument("--min-reaction-n", "--min_reaction_n", dest="min_reaction_n", type=float, default=1.0e3)
    parser.add_argument("--ramp-elevation-m", "--ramp_elevation_m", dest="ramp_elevation_m", type=float, default=1.0)
    parser.add_argument("--output", type=str, default="")
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_pipeline.common.config_utils import load_task_config  # noqa: E402
from data_pipeline.mathscavator9000.replay.replay_common import make_replay_env  # noqa: E402


def _t(value):
    return value.torch if hasattr(value, "torch") else value


def main() -> int:
    task_cfg = load_task_config(args_cli.task_config)
    for module_name in task_cfg.get("register_imports", []):
        importlib.import_module(str(module_name))
    task_name = str(task_cfg["gym_task"])

    # A reduced mound still produces genuine soil reaction while booting far
    # faster than the 3,000-stone default. Pressing into empty air would prove
    # nothing, so the run asserts that contact actually occurred.
    env = make_replay_env(
        task_cfg,
        task_name,
        1,
        30.0,
        7,
        str(args_cli.device),
        {
            "mound_grain_count": int(args_cli.grain_count),
            "dem_grid_nx": 0,
            "dem_grid_ny": 0,
            "dem_grid_layers": 0,
        },
    )
    raw_env = env.unwrapped
    raw_env.set_ramp_elevation(float(args_cli.ramp_elevation_m))
    env.reset()

    index = int(raw_env._elevation_joint_id)
    stiffness = float(_t(raw_env._robot.data.joint_stiffness)[0, index])
    damping = float(_t(raw_env._robot.data.joint_damping)[0, index])
    limits = _t(raw_env._robot.data.joint_pos_limits)[0, index].detach().cpu().numpy()
    expected_stiffness = float(raw_env.cfg.robot_cfg.actuators["elevation"].stiffness)
    expected_damping = float(raw_env.cfg.robot_cfg.actuators["elevation"].damping)

    start = float(_t(raw_env._robot.data.joint_pos)[0, index])

    # Reach out over the pile, then press down and curl. Extending first is what
    # puts the bucket into material instead of swinging it through open air.
    reach = torch.zeros((1, 4), device=raw_env.device)
    reach[0, 1] = -1.0
    reach[0, 2] = 1.0

    press = torch.zeros((1, 4), device=raw_env.device)
    press[0, 1] = -1.0
    press[0, 2] = -1.0
    press[0, 3] = 1.0

    arm_index = raw_env._joint_idx
    arm_names = [raw_env._robot.joint_names[int(i)] for i in arm_index.detach().cpu().tolist()]
    press_start = int(args_cli.press_steps) // 3

    travel = []
    reaction = []
    arm_track = []
    bucket_z = []
    in_material_steps = 0
    with torch.inference_mode():
        for step in range(int(args_cli.press_steps)):
            env.step(reach if step < press_start else press)
            state = raw_env.states[0]
            travel.append(float(_t(raw_env._robot.data.joint_pos)[0, index]))
            reaction.append(float(state.bucket_reaction_force_n))
            arm_track.append(_t(raw_env._robot.data.joint_pos)[0, arm_index].detach().cpu().numpy().copy())
            bucket_z.append(float(state.bucket_pos[2]))
            in_material_steps += int(bool(state.in_material))

    # During the press phase the boom is commanded down every step. Any upward
    # motion there is the controller surrendering position to contact.
    arm_press = np.stack(arm_track[press_start:]) if len(arm_track) > press_start else np.zeros((1, 4))
    arm_rise = {
        name: float(np.max(arm_press[:, column]) - arm_press[0, column]) for column, name in enumerate(arm_names)
    }
    bucket_press = bucket_z[press_start:] or [0.0]
    bucket_rise_m = float(max(bucket_press) - bucket_press[0])

    drift = [value - start for value in travel]
    peak_drift_m = float(max(drift, key=abs)) if drift else 0.0
    peak_reaction_n = float(max(reaction)) if reaction else 0.0
    tolerance = float(args_cli.tolerance_m)
    contacted = bool(peak_reaction_n >= float(args_cli.min_reaction_n) or in_material_steps > 0)

    report = {
        "elevation_joint_index": index,
        "configured_stiffness": stiffness,
        "expected_stiffness": expected_stiffness,
        "configured_damping": damping,
        "expected_damping": expected_damping,
        "drive_configured": bool(
            np.isclose(stiffness, expected_stiffness, rtol=1.0e-3)
            and np.isclose(damping, expected_damping, rtol=1.0e-3)
        ),
        "joint_limits_m": [float(value) for value in limits],
        "start_position_m": start,
        "final_position_m": travel[-1] if travel else start,
        "peak_drift_m": peak_drift_m,
        "tolerance_m": tolerance,
        "holds_under_press": bool(abs(peak_drift_m) <= tolerance),
        "grain_count": int(args_cli.grain_count),
        "ramp_elevation_m": float(args_cli.ramp_elevation_m),
        "peak_bucket_reaction_n": peak_reaction_n,
        "in_material_steps": in_material_steps,
        "contact_confirmed": contacted,
        "arm_rise_rad_while_commanded_down": arm_rise,
        "bucket_world_z_rise_m": bucket_rise_m,
    }
    print("[elevation] " + json.dumps(report, indent=2), flush=True)

    if args_cli.output:
        output = Path(args_cli.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    env.close()

    if not contacted:
        print(
            "[elevation] INCONCLUSIVE: the bucket never loaded against material "
            f"(peak reaction {peak_reaction_n:.1f} N, in_material {in_material_steps} steps); "
            "a press through open air does not exercise the elevation joint",
            flush=True,
        )
        return 2
    if not report["drive_configured"]:
        print(
            "[elevation] FAIL: drive parameters do not match the configured actuator; "
            f"stiffness {stiffness:.3e} vs {expected_stiffness:.3e}",
            flush=True,
        )
        return 1
    if not report["holds_under_press"]:
        print(
            f"[elevation] FAIL: machine moved {peak_drift_m:+.4f} m under bucket press (tolerance {tolerance:.4f} m)",
            flush=True,
        )
        return 1
    print("[elevation] PASS: elevation joint holds under full-rate bucket press", flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
