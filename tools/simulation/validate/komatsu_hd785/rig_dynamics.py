"""Drive, steer, and dump the articulated haul truck in PhysX to prove the rig.

The offline suite (``tests/integration/usd/test_truck_rig.py``) proves the asset is a structurally
valid articulation.  This tool proves it actually *works*: it stands the truck on
a ground plane and, in one continuous simulation, checks that

1. it settles on its six tyres and carries its own weight;
2. commanded wheel speed rolls it forward, and the distance travelled matches
   the wheel rotation (i.e. the wheels drive the body, not a scripted transform);
3. a steer command bends the path and yaws the chassis;
4. the dump body lifts to its full tilt angle under drive torque and comes back
   down.

Run through Isaac Lab's Python.  Cameras are enabled automatically::

    isaaclab.bat -p tools/simulation/validate/komatsu_hd785/rig_dynamics.py --headless

Artifacts land in ``artifacts/asset_media/isaac/dynamics/haul_truck/``: labelled frames per phase,
an mp4 of the whole run, and ``validation_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "asset_media" / "isaac" / "dynamics" / "haul_truck"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--settle-s", "--settle_s", dest="settle_s", type=float, default=2.5)
    parser.add_argument("--drive-s", "--drive_s", dest="drive_s", type=float, default=6.0)
    parser.add_argument("--turn-s", "--turn_s", dest="turn_s", type=float, default=6.0)
    parser.add_argument("--dump-s", "--dump_s", dest="dump_s", type=float, default=6.0)
    parser.add_argument("--lower-s", "--lower_s", dest="lower_s", type=float, default=4.0)
    parser.add_argument("--target-speed-mps", "--target_speed_mps", dest="target_speed_mps", type=float, default=4.0)
    parser.add_argument("--steer-deg", "--steer_deg", dest="steer_deg", type=float, default=25.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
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
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402

from robots.komatsu_hd785 import truck_rig  # noqa: E402
from tools.common.recording import tensor_value as _tensor  # noqa: E402

TRUCK_PRIM = "/World/Truck"
SPAWN_HEIGHT_M = 0.05  # a hair above the ground so the first solve is contact-free
TITLE_COLOR_BGR = (0, 215, 255)


def _wrap_deg(angle: float) -> float:
    """Fold a heading difference into (-180, 180].

    Root yaw is reported in (-180, 180], so a small heading change that straddles
    the wrap point reads as nearly +/-360 unless it is folded back.
    """

    return (float(angle) + 180.0) % 360.0 - 180.0


def _camera(width: int, height: int) -> Camera:
    cfg = CameraCfg(
        prim_path="/World/RigValidationCamera",
        update_period=0.0,
        height=int(height),
        width=int(width),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=22.0,
            focus_distance=40.0,
            horizontal_aperture=24.0,
            clipping_range=(0.1, 1000.0),
        ),
    )
    return Camera(cfg=cfg)


def _label(rgb: np.ndarray, title: str) -> np.ndarray:
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (18, 18),
        (min(frame.shape[1] - 18, 860), 78),
        (10, 14, 18),
        -1,
    )
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(
        frame,
        title.upper(),
        (38, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        TITLE_COLOR_BGR,
        2,
        cv2.LINE_AA,
    )
    return frame


class RigProbe:
    """Wraps the articulation and exposes the quantities the checks need."""

    def __init__(self, truck: Articulation):
        self.truck = truck
        names = list(truck.joint_names)
        self.joint_index = {name: names.index(name) for name in truck_rig.JOINT_NAMES}
        self.wheel_ids = [self.joint_index[name] for name in truck_rig.WHEEL_JOINTS]
        self.steer_ids = [self.joint_index[name] for name in truck_rig.STEER_JOINTS]
        self.bed_id = self.joint_index[truck_rig.BED_JOINT]
        bodies = list(truck.body_names)
        self.bed_body_id = bodies.index(truck_rig.BED_LINK)
        self.wheel_body_ids = [bodies.index(name) for name in truck_rig.WHEEL_LINKS]
        self._bed_corner_offset = torch.as_tensor(
            np.asarray([truck_rig.BED_FRONT_TOP_LOCAL_M], dtype=np.float32), device=truck.device
        )

    @property
    def root_pos(self) -> np.ndarray:
        return _tensor(self.truck.data.root_pos_w)[0].detach().cpu().numpy().copy()

    @property
    def yaw_deg(self) -> float:
        # This Isaac Lab build reports quaternions XYZW, matching the project's
        # own RAMP_ORIENTATION_XYZW / TruckLayout.quaternion_xyzw convention.
        quat = _tensor(self.truck.data.root_quat_w)[0].detach().cpu().numpy()
        x, y, z, w = (float(value) for value in quat)
        return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    @property
    def joint_pos(self) -> np.ndarray:
        return _tensor(self.truck.data.joint_pos)[0].detach().cpu().numpy().copy()

    @property
    def speed_mps(self) -> float:
        return float(np.linalg.norm(_tensor(self.truck.data.root_lin_vel_w)[0, :2].detach().cpu().numpy()))

    @property
    def wheel_speed_rad_s(self) -> float:
        """Mean measured wheel speed.

        Wheel joint *positions* wrap into (-pi, pi] because the joints are
        unlimited, so rolled distance has to be integrated from velocity rather
        than differenced from position.
        """

        return float(np.mean(_tensor(self.truck.data.joint_vel)[0].detach().cpu().numpy()[self.wheel_ids]))

    @property
    def bed_angle_deg(self) -> float:
        return math.degrees(float(self.joint_pos[self.bed_id]))

    @property
    def steer_angles_deg(self) -> tuple[float, float]:
        values = self.joint_pos[self.steer_ids]
        return (math.degrees(float(values[0])), math.degrees(float(values[1])))

    @property
    def wheel_centre_height_m(self) -> float:
        """Mean tyre-centre height: equals the rolling radius when it stands on its wheels."""

        heights = _tensor(self.truck.data.body_pos_w)[0, self.wheel_body_ids, 2]
        return float(heights.detach().cpu().numpy().mean())

    @property
    def bed_front_top_height_m(self) -> float:
        """Height of the dump body's front-top corner -- what a dump visibly raises.

        The bed link's own origin is the hinge, which is bolted to the chassis and
        barely moves, so the corner has to be carried through the body's rotation.
        """

        position = _tensor(self.truck.data.body_pos_w)[0:1, self.bed_body_id]
        rotation = _tensor(self.truck.data.body_quat_w)[0:1, self.bed_body_id]
        return float((position + quat_apply(rotation, self._bed_corner_offset))[0, 2])

    def command(self, ground_speed_mps: float, steer_rad: float, bed_fraction: float) -> None:
        device = self.truck.device
        wheel_speed = truck_rig.wheel_speed_for_ground_speed(ground_speed_mps)
        self.truck.set_joint_velocity_target(
            torch.full((1, len(self.wheel_ids)), float(wheel_speed), device=device),
            joint_ids=self.wheel_ids,
        )
        left, right = truck_rig.ackermann_steer_angles(steer_rad)
        self.truck.set_joint_position_target(
            torch.tensor([[left, right]], device=device, dtype=torch.float32), joint_ids=self.steer_ids
        )
        self.truck.set_joint_position_target(
            torch.tensor([[truck_rig.bed_tilt_angle_rad(bed_fraction)]], device=device, dtype=torch.float32),
            joint_ids=[self.bed_id],
        )
        self.truck.write_data_to_sim()


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, render_interval=1, device=args_cli.device))
    spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
    light = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9))
    light.func("/World/Light", light)

    truck = Articulation(truck_rig.articulation_cfg(TRUCK_PRIM, (0.0, 0.0, SPAWN_HEIGHT_M)))
    camera = _camera(args_cli.width, args_cli.height)

    # SDF for the dump body, tighter hulls elsewhere: cannot be baked into
    # the asset because the PhysX SDF schema is unavailable to the builder.
    truck_rig.finalize_colliders(TRUCK_PRIM)

    sim.reset()
    truck.reset()
    camera.reset()
    dt = float(sim.get_physics_dt())

    probe = RigProbe(truck)
    print(f"[rig-validation] joints: {list(truck.joint_names)}", flush=True)
    print(f"[rig-validation] bodies: {list(truck.body_names)}", flush=True)
    if truck.num_joints != len(truck_rig.JOINT_NAMES):
        raise RuntimeError(f"Expected {len(truck_rig.JOINT_NAMES)} DOF, PhysX reports {truck.num_joints}")

    video_path = output_dir / "truck_rig_drive_and_dump.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args_cli.fps),
        (int(args_cli.width), int(args_cli.height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {video_path}")

    steps_per_frame = max(int(round((1.0 / float(args_cli.fps)) / dt)), 1)
    metrics: dict = {"phases": {}}
    frame_counter = {"index": 0}

    def run(title: str, seconds: float, ground_speed: float, steer_rad: float, bed_fraction: float) -> dict:
        steps = max(int(round(float(seconds) / dt)), 1)
        start_pos = probe.root_pos
        start_yaw = probe.yaw_deg
        rolled_m = 0.0
        last_frame = None
        for step in range(steps):
            probe.command(ground_speed, steer_rad, bed_fraction)
            sim.step(render=False)
            truck.update(dt)
            # Integrate wheel travel from measured speed: joint positions wrap.
            rolled_m += abs(probe.wheel_speed_rad_s) * truck_rig.WHEEL_RADIUS_M * dt
            if step % steps_per_frame == 0:
                # Chase camera, so the truck stays framed as it drives away.
                position = probe.root_pos
                eye = torch.tensor(
                    [[position[0] + 22.0, position[1] + 14.0, 13.0]], device=truck.device, dtype=torch.float32
                )
                target = torch.tensor([[position[0], position[1], 2.5]], device=truck.device, dtype=torch.float32)
                camera.set_world_poses_from_view(eye, target)
                sim.render()
                camera.update(dt, force_recompute=True)
                rgb = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
                if rgb.dtype != np.uint8:
                    rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
                frame = _label(
                    np.ascontiguousarray(rgb[..., :3]),
                    title,
                )
                writer.write(frame)
                last_frame = frame

        # Still evidence is taken at the *end* of the phase, where the thing the
        # phase demonstrates (travel, heading change, raised bed) is at its peak.
        if last_frame is not None:
            cv2.imwrite(str(output_dir / f"{frame_counter['index']:02d}_{title.replace(' ', '_')}.png"), last_frame)
            frame_counter["index"] += 1

        end_pos = probe.root_pos
        summary = {
            "seconds": float(seconds),
            "travel_m": float(np.linalg.norm(end_pos[:2] - start_pos[:2])),
            "displacement_xy_m": [float(end_pos[0] - start_pos[0]), float(end_pos[1] - start_pos[1])],
            "rolled_m": float(rolled_m),
            "end_speed_mps": probe.speed_mps,
            "yaw_change_deg": _wrap_deg(probe.yaw_deg - start_yaw),
            "wheel_centre_height_m": probe.wheel_centre_height_m,
            "bed_angle_deg": probe.bed_angle_deg,
            "bed_front_top_height_m": probe.bed_front_top_height_m,
        }
        metrics["phases"][title] = summary
        print(f"[rig-validation] {title}: {json.dumps(summary)}", flush=True)
        return summary

    try:
        settle = run("settling on its wheels", args_cli.settle_s, 0.0, 0.0, 0.0)
        drive = run("driving straight", args_cli.drive_s, args_cli.target_speed_mps, 0.0, 0.0)
        turn = run("steering left", args_cli.turn_s, args_cli.target_speed_mps, math.radians(args_cli.steer_deg), 0.0)
        dump = run("dumping", args_cli.dump_s, 0.0, 0.0, 1.0)
        lower = run("bed back down", args_cli.lower_s, 0.0, 0.0, 0.0)
    finally:
        writer.release()

    slip = abs(drive["rolled_m"] - drive["travel_m"]) / max(drive["rolled_m"], 1.0e-6)
    metrics.update(
        {
            "dof": int(truck.num_joints),
            "bodies": int(truck.num_bodies),
            "joint_names": list(truck.joint_names),
            "rolling_radius_m": truck_rig.WHEEL_RADIUS_M,
            "commanded_speed_mps": float(args_cli.target_speed_mps),
            "drive_end_speed_mps": drive["end_speed_mps"],
            "drive_mean_speed_mps": drive["travel_m"] / float(args_cli.drive_s),
            "drive_rolled_distance_m": drive["rolled_m"],
            "drive_slip_fraction": float(slip),
            "steer_command_deg": float(args_cli.steer_deg),
            "steer_yaw_change_deg": turn["yaw_change_deg"],
            "parked_wheel_centre_height_m": settle["wheel_centre_height_m"],
            "max_bed_angle_deg": dump["bed_angle_deg"],
            "bed_lift_m": dump["bed_front_top_height_m"] - settle["bed_front_top_height_m"],
            "bed_return_angle_deg": lower["bed_angle_deg"],
            "artifacts": {"video": video_path.name},
        }
    )
    with open(output_dir / "validation_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)

    # --- acceptance checks -------------------------------------------------
    failures: list[str] = []
    # Standing on its tyres puts every wheel centre one rolling radius up.
    radius_error = abs(settle["wheel_centre_height_m"] - truck_rig.WHEEL_RADIUS_M)
    if radius_error > 0.15:
        failures.append(
            f"truck is not resting on its wheels: mean tyre centre at "
            f"{settle['wheel_centre_height_m']:.3f} m, expected {truck_rig.WHEEL_RADIUS_M:.3f} m"
        )
    if settle["travel_m"] > 0.5:
        failures.append(f"truck drifted {settle['travel_m']:.2f} m while parked")
    if drive["displacement_xy_m"][1] >= 0.0:
        failures.append("positive wheel speed did not move the truck along its -Y forward direction")
    # It starts from rest, and a bare velocity servo on a plain ground plane
    # always slips some, so the bar is "the wheels clearly drive the body", not
    # "a first-pass gain set tracks the command exactly". drive_slip_fraction in
    # the metrics is the number to watch when tuning friction and gains.
    if drive["end_speed_mps"] < 0.6 * float(args_cli.target_speed_mps):
        failures.append(
            f"driving reached only {drive['end_speed_mps']:.2f} m/s of the commanded "
            f"{float(args_cli.target_speed_mps):.2f} m/s"
        )
    if drive["travel_m"] < 0.4 * float(args_cli.target_speed_mps) * float(args_cli.drive_s):
        failures.append(f"driving covered only {drive['travel_m']:.2f} m")
    if slip > 0.45:
        failures.append(
            f"wheels spun {100.0 * slip:.1f}% further than the truck travelled "
            f"(rolled {drive['rolled_m']:.2f} m, moved {drive['travel_m']:.2f} m) -- little traction"
        )
    if abs(turn["yaw_change_deg"]) < 10.0:
        failures.append(f"steering changed heading by only {turn['yaw_change_deg']:.2f} deg")
    if turn["yaw_change_deg"] <= 0.0:
        failures.append(f"a positive (left) steer command yawed the truck {turn['yaw_change_deg']:.2f} deg")
    if dump["bed_angle_deg"] < 0.9 * math.degrees(truck_rig.BED_TILT_LIMIT_RAD):
        failures.append(f"dump body reached only {dump['bed_angle_deg']:.1f} deg")
    if metrics["bed_lift_m"] < 3.0:
        failures.append(f"dump body front only rose {metrics['bed_lift_m']:.2f} m")
    if lower["bed_angle_deg"] > 5.0:
        failures.append(f"dump body did not return, resting at {lower['bed_angle_deg']:.1f} deg")

    if failures:
        raise RuntimeError("Rig validation failed:\n  - " + "\n  - ".join(failures))
    print(f"[rig-validation] PASS: evidence written to {output_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
