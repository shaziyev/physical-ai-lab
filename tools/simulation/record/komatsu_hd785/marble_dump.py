"""Record marbles falling into and dumping from the rigged haul truck.

This is the single-truck public version of ``record_bed_collision_balls.py``.
The dump body uses the same PhysX SDF finalization as the working comparison
capture, then its authored bed joint lifts the settled cargo to full tilt.

Run through Isaac Lab's launcher::

    isaaclab.bat -p tools/simulation/record/komatsu_hd785/marble_dump.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "asset_media" / "isaac" / "dynamics" / "haul_truck_marbles"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--grid-x", "--grid_x", dest="grid_x", type=int, default=13)
    parser.add_argument("--grid-y", "--grid_y", dest="grid_y", type=int, default=13)
    parser.add_argument("--marble-radius-m", "--marble_radius_m", dest="marble_radius_m", type=float, default=0.12)
    parser.add_argument("--marble-mass-kg", "--marble_mass_kg", dest="marble_mass_kg", type=float, default=8.0)
    parser.add_argument("--settle-truck-s", "--settle_truck_s", dest="settle_truck_s", type=float, default=2.0)
    parser.add_argument("--fall-s", "--fall_s", dest="fall_s", type=float, default=4.0)
    parser.add_argument("--settle-cargo-s", "--settle_cargo_s", dest="settle_cargo_s", type=float, default=2.0)
    parser.add_argument("--dump-s", "--dump_s", dest="dump_s", type=float, default=6.0)
    parser.add_argument("--hold-dump-s", "--hold_dump_s", dest="hold_dump_s", type=float, default=2.0)
    parser.add_argument("--close-dump-s", "--close_dump_s", dest="close_dump_s", type=float, default=3.0)
    parser.add_argument("--hold-closed-s", "--hold_closed_s", dest="hold_closed_s", type=float, default=1.5)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import (  # noqa: E402
    Articulation,
    RigidObjectCfg,
    RigidObjectCollection,
    RigidObjectCollectionCfg,
)
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane  # noqa: E402

from robots.komatsu_hd785 import truck_rig  # noqa: E402
from tools.common.recording import tensor_value as _tensor  # noqa: E402

TRUCK_PRIM = "/World/Truck"
BED_X = (-2.48, 2.48)
BED_Y = (-3.55, 4.95)
RELEASE_HEIGHT_M = 7.7
TRUCK_YAW_DEG = -25.0
FRONT_WHEEL_LIFT_TARGET_M = 2.0
POWER_DUMP_STIFFNESS = 2.0e8
POWER_DUMP_DAMPING = 1.0e6
POWER_DUMP_EFFORT_LIMIT = 2.0e8
POWER_DUMP_VELOCITY_LIMIT = 4.49


def _camera(width: int, height: int) -> Camera:
    return Camera(
        CameraCfg(
            prim_path="/World/TruckMarbleCamera",
            update_period=0.0,
            width=int(width),
            height=int(height),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=28.0,
                focus_distance=30.0,
                horizontal_aperture=24.0,
                clipping_range=(0.1, 300.0),
            ),
        )
    )


def _rgb(camera: Camera) -> np.ndarray:
    image = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
    if image.dtype != np.uint8:
        image = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(image[..., :3])


def _label(
    rgb: np.ndarray,
    phase: str,
    elapsed_s: float,
    in_bed: int,
    above_bed: int,
    left_side: int,
    right_side: int,
    front_lift_cm: float,
    bed_deg: float,
) -> np.ndarray:
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    cv2.rectangle(overlay, (22, 22), (1180, 176), (10, 14, 18), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(
        frame,
        f"RIGGED TRUCK MARBLE CHECK - {phase.upper()}",
        (46, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.98,
        (80, 220, 255),
        2,
        cv2.LINE_AA,
    )
    lines = (
        f"t {elapsed_s:5.2f} s | bed {bed_deg:5.1f} deg | marbles in bed {in_bed:3d}",
        f"above bed {above_bed:3d} | sides L {left_side:2d}/R {right_side:2d} | front lift {front_lift_cm:4.1f} cm",
        "authored 7-DOF articulation / SDF cargo bed / real gravity + contact",
    )
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (46, 106 + 29 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
    return frame


def main() -> int:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / 120.0
    count = int(args_cli.grid_x) * int(args_cli.grid_y)
    radius = float(args_cli.marble_radius_m)

    sim = SimulationContext(SimulationCfg(dt=dt, render_interval=1, device=str(args_cli.device)))
    spawn_ground_plane(prim_path="/World/Ground", cfg=GroundPlaneCfg(size=(100.0, 100.0)))
    light = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.92, 0.93, 0.96))
    light.func("/World/DomeLight", light)

    truck_cfg = truck_rig.articulation_cfg(TRUCK_PRIM, (0.0, 0.0, 0.05))
    yaw_rad = math.radians(TRUCK_YAW_DEG)
    truck_cfg.init_state.rot = (
        0.0,
        0.0,
        math.sin(0.5 * yaw_rad),
        math.cos(0.5 * yaw_rad),
    )
    truck_cfg.actuators["bed"] = ImplicitActuatorCfg(
        joint_names_expr=[truck_rig.BED_JOINT],
        stiffness=POWER_DUMP_STIFFNESS,
        damping=POWER_DUMP_DAMPING,
        effort_limit_sim=POWER_DUMP_EFFORT_LIMIT,
        velocity_limit_sim=POWER_DUMP_VELOCITY_LIMIT,
    )
    truck = Articulation(truck_cfg)
    marble_cfg = sim_utils.SphereCfg(
        radius=radius,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            max_depenetration_velocity=2.0,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=float(args_cli.marble_mass_kg)),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.012, rest_offset=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.72,
            dynamic_friction=0.62,
            restitution=0.08,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.96, 0.24, 0.06), metallic=0.05, roughness=0.36),
    )
    marbles = RigidObjectCollection(
        RigidObjectCollectionCfg(
            rigid_objects={
                f"marble_{index}": RigidObjectCfg(prim_path=f"/World/Marbles/marble_{index}", spawn=marble_cfg)
                for index in range(count)
            }
        )
    )
    camera = _camera(args_cli.width, args_cli.height)

    touched = truck_rig.finalize_colliders(TRUCK_PRIM, bed="sdf", chassis="asis")
    print(f"[truck-marbles] SDF bed colliders: {touched['bed']}", flush=True)
    sim.reset()
    truck.reset()
    camera.reset()
    camera.set_world_poses_from_view(
        torch.tensor([[0.0, 25.0, 15.5]], device=truck.device, dtype=torch.float32),
        torch.tensor([[0.0, 0.5, 3.0]], device=truck.device, dtype=torch.float32),
    )

    joint_names = list(truck.joint_names)
    bed_id = joint_names.index(truck_rig.BED_JOINT)
    body_names = list(truck.body_names)
    front_wheel_ids = [body_names.index(name) for name in truck_rig.WHEEL_LINKS[:2]]
    command = torch.zeros((1, truck.num_joints), device=truck.device, dtype=torch.float32)
    cosine = math.cos(yaw_rad)
    sine = math.sin(yaw_rad)

    def stage_marbles(active: bool) -> None:
        poses = torch.zeros((1, count, 7), device=marbles.device, dtype=torch.float32)
        poses[0, :, 3] = 1.0
        xs = np.linspace(BED_X[0], BED_X[1], int(args_cli.grid_x))
        ys = np.linspace(BED_Y[0], BED_Y[1], int(args_cli.grid_y))
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        local_x = gx.reshape(-1)
        local_y = gy.reshape(-1)
        poses[0, :, 0] = torch.as_tensor(cosine * local_x - sine * local_y, device=marbles.device)
        poses[0, :, 1] = torch.as_tensor(sine * local_x + cosine * local_y, device=marbles.device)
        poses[0, :, 2] = RELEASE_HEIGHT_M if active else -50.0
        marbles.write_object_link_pose_to_sim(poses)
        marbles.write_object_com_velocity_to_sim(torch.zeros((1, count, 6), device=marbles.device, dtype=torch.float32))

    stage_marbles(active=False)

    def cargo_counts() -> tuple[int, int, int, int]:
        positions = _tensor(marbles.data.object_link_pos_w)[0]
        local_x = cosine * positions[:, 0] + sine * positions[:, 1]
        local_y = -sine * positions[:, 0] + cosine * positions[:, 1]
        in_plan = (
            (local_x > BED_X[0] - 0.4)
            & (local_x < BED_X[1] + 0.4)
            & (local_y > BED_Y[0] - 0.7)
            & (local_y < BED_Y[1] + 0.7)
        )
        supported = in_plan & (positions[:, 2] > 1.7)
        in_bed = supported & (positions[:, 2] < 5.8)
        left_side = in_bed & (local_x < -1.80)
        right_side = in_bed & (local_x > 1.80)
        return (
            int(in_bed.sum().item()),
            int(supported.sum().item()),
            int(left_side.sum().item()),
            int(right_side.sum().item()),
        )

    video_path = output_dir / "truck_marble_dump.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args_cli.fps),
        (int(args_cli.width), int(args_cli.height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {video_path}")
    capture_stride = max(int(round((1.0 / float(args_cli.fps)) / dt)), 1)
    elapsed = 0.0
    global_step = 0
    report: dict[str, object] = {"phases": {}}
    front_baseline_z: float | None = None

    def run_phase(
        name: str,
        seconds: float,
        bed_fraction: float,
        powerful: bool = False,
    ) -> dict[str, object]:
        nonlocal elapsed, global_step
        steps = max(int(round(float(seconds) / dt)), 1)
        target = float(truck_rig.bed_tilt_angle_rad(bed_fraction))
        start_target = float(command[0, bed_id].item())
        front_peak_z = -math.inf
        for step in range(steps):
            # Ease from the previous target so consecutive phases remain continuous.
            if powerful:
                command[0, bed_id] = target
            else:
                progress = (step + 1) / steps
                smooth = progress * progress * (3.0 - 2.0 * progress)
                command[0, bed_id] = start_target + (target - start_target) * smooth
            truck.set_joint_position_target(command)
            truck.write_data_to_sim()
            sim.step(render=False)
            truck.update(dt)
            marbles.update(dt)
            front_z = float(_tensor(truck.data.body_pos_w)[0, front_wheel_ids, 2].mean().item())
            front_peak_z = max(front_peak_z, front_z)
            elapsed += dt
            global_step += 1
            if global_step % capture_stride:
                continue
            in_bed, supported, left_side, right_side = cargo_counts()
            bed_deg = math.degrees(float(_tensor(truck.data.joint_pos)[0, bed_id]))
            front_lift_cm = max(front_z - front_baseline_z, 0.0) * 100.0 if front_baseline_z is not None else 0.0
            sim.render()
            camera.update(dt, force_recompute=True)
            writer.write(
                _label(
                    _rgb(camera),
                    name,
                    elapsed,
                    in_bed,
                    supported,
                    left_side,
                    right_side,
                    front_lift_cm,
                    bed_deg,
                )
            )
        in_bed, supported, left_side, right_side = cargo_counts()
        bed_deg = math.degrees(float(_tensor(truck.data.joint_pos)[0, bed_id]))
        front_z = float(_tensor(truck.data.body_pos_w)[0, front_wheel_ids, 2].mean().item())
        front_lift_cm = max(front_z - front_baseline_z, 0.0) * 100.0 if front_baseline_z is not None else 0.0
        summary = {
            "marbles_in_bed_plan": in_bed,
            "marbles_supported_above_floor": supported,
            "left_side_band_count": left_side,
            "right_side_band_count": right_side,
            "front_wheel_mean_z_m": front_z,
            "front_wheel_peak_z_m": front_peak_z,
            "bed_angle_deg": bed_deg,
        }
        sim.render()
        camera.update(dt, force_recompute=True)
        still = _label(
            _rgb(camera),
            name,
            elapsed,
            in_bed,
            supported,
            left_side,
            right_side,
            front_lift_cm,
            bed_deg,
        )
        cv2.imwrite(str(output_dir / f"phase_{len(report['phases']) + 1:02d}_{name.replace(' ', '_')}.png"), still)
        report["phases"][name] = summary
        print(f"[truck-marbles] {name}: {json.dumps(summary)}", flush=True)
        return summary

    try:
        truck_settled = run_phase("truck settle", float(args_cli.settle_truck_s), 0.0)
        front_baseline_z = float(truck_settled["front_wheel_mean_z_m"])
        stage_marbles(active=True)
        run_phase("marbles falling", float(args_cli.fall_s), 0.0)
        loaded = run_phase("cargo settled", float(args_cli.settle_cargo_s), 0.0)
        dump_motion = run_phase("power dump", float(args_cli.dump_s), 1.0, powerful=True)
        dumped = run_phase("dump hold", float(args_cli.hold_dump_s), 1.0)
        run_phase("bed closing", float(args_cli.close_dump_s), 0.0)
        closed = run_phase("bed closed", float(args_cli.hold_closed_s), 0.0)
    finally:
        writer.release()

    loaded_count = int(loaded["marbles_supported_above_floor"])
    loaded_left = int(loaded["left_side_band_count"])
    loaded_right = int(loaded["right_side_band_count"])
    dumped_count = int(dumped["marbles_supported_above_floor"])
    dumped_fraction = 1.0 - dumped_count / max(loaded_count, 1)
    front_wheel_lift_m = float(dump_motion["front_wheel_peak_z_m"]) - float(front_baseline_z)
    report.update(
        {
            "asset": "assets/komatsu_hd785/haul_truck_rigged.usda",
            "marble_count": count,
            "marble_radius_m": radius,
            "loaded_supported_count": loaded_count,
            "loaded_left_side_band_count": loaded_left,
            "loaded_right_side_band_count": loaded_right,
            "dumped_supported_count": dumped_count,
            "dumped_fraction": dumped_fraction,
            "truck_yaw_deg": TRUCK_YAW_DEG,
            "power_dump_drive": {
                "stiffness_nm_per_rad": POWER_DUMP_STIFFNESS,
                "damping_nm_s_per_rad": POWER_DUMP_DAMPING,
                "effort_limit_nm": POWER_DUMP_EFFORT_LIMIT,
                "velocity_limit_rad_s": POWER_DUMP_VELOCITY_LIMIT,
            },
            "front_wheel_lift_target_m": FRONT_WHEEL_LIFT_TARGET_M,
            "front_wheel_lift_m": front_wheel_lift_m,
            "final_bed_angle_deg": float(closed["bed_angle_deg"]),
            "load_pass": bool(loaded_count >= int(0.80 * count)),
            "side_coverage_pass": bool(loaded_left >= 8 and loaded_right >= 8),
            "front_wheel_jump_pass": bool(front_wheel_lift_m >= 0.95 * FRONT_WHEEL_LIFT_TARGET_M),
            "bed_close_pass": bool(abs(float(closed["bed_angle_deg"])) <= 3.0),
            "dump_pass": bool(dumped_fraction >= 0.90),
            "video": video_path.name,
        }
    )
    (output_dir / "validation_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "phases"}, indent=2), flush=True)
    if (
        not report["load_pass"]
        or not report["side_coverage_pass"]
        or not report["front_wheel_jump_pass"]
        or not report["bed_close_pass"]
        or not report["dump_pass"]
    ):
        print("[truck-marbles] FAIL: cargo containment/dump contract not met", flush=True)
        return 1
    print(f"[truck-marbles] PASS: evidence written to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        error_dir = Path(args_cli.output_dir).resolve()
        error_dir.mkdir(parents=True, exist_ok=True)
        (error_dir / "record_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close()
    sys.exit(code)
