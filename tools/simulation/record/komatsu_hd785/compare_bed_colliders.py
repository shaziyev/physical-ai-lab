"""Record balls dropping into the dump body, convex bed against SDF bed.

Two identical trucks stand side by side. One keeps the bed collider the asset ships
with -- a convex decomposition, which fills the body's own concavity. The other has
the bed re-cooked as a PhysX signed distance field by
``truck_rig.finalize_colliders``. Only the bed differs; the chassis is untouched on
both, so nothing else can explain a difference.

Which truck appears on which side is *not* obvious: the camera looks from +Y, so its
screen-right axis is world -X and the truck spawned at +x renders on the LEFT. The
captions are therefore projected from each truck's world position rather than placed
by hand, and each carries its own measured mean cargo height.

The same grid of balls is released over both beds. On the convex bed they come to
rest on an invisible shelf part-way up; on the SDF bed they fall to the floor you
can actually see, then follow it when the body tips.

Phases: release -> settle -> tip the body up -> lower it again. A HUD reports the
mean resting height in each bed and the gap between them.

Run through Isaac Lab's Python. Cameras are enabled automatically::

    isaaclab.bat -p tools/simulation/record/komatsu_hd785/compare_bed_colliders.py --headless

Artifacts land in ``artifacts/truck_bed_balls/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "truck_bed_balls"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--grid-x", "--grid_x", dest="grid_x", type=int, default=9)
    parser.add_argument("--grid-y", "--grid_y", dest="grid_y", type=int, default=13)
    parser.add_argument("--ball-radius-m", "--ball_radius_m", dest="ball_radius_m", type=float, default=0.11)
    parser.add_argument("--ball-mass-kg", "--ball_mass_kg", dest="ball_mass_kg", type=float, default=8.0)
    parser.add_argument("--separation-m", "--separation_m", dest="separation_m", type=float, default=15.0)
    parser.add_argument("--settle-s", "--settle_s", dest="settle_s", type=float, default=1.5)
    parser.add_argument("--fall-s", "--fall_s", dest="fall_s", type=float, default=4.0)
    parser.add_argument("--rest-s", "--rest_s", dest="rest_s", type=float, default=2.0)
    parser.add_argument("--tip-s", "--tip_s", dest="tip_s", type=float, default=6.0)
    parser.add_argument("--lower-s", "--lower_s", dest="lower_s", type=float, default=3.0)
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

# Spawned in this order along +X. Note the camera mirrors X, so index 1 draws left.
TRUCKS = (("convex", "/World/TruckConvex"), ("sdf", "/World/TruckSDF"))

# Cargo area of the bed in truck-local XY, inset from the walls.
BED_X = (-2.3, 2.3)
BED_Y = (-3.6, 5.0)
RELEASE_HEIGHT_M = 7.6


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / 120.0
    radius = float(args_cli.ball_radius_m)
    per_truck = int(args_cli.grid_x) * int(args_cli.grid_y)
    offset = float(args_cli.separation_m)

    sim = SimulationContext(SimulationCfg(dt=dt, render_interval=1, device=args_cli.device))
    spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(size=(200.0, 200.0)))
    dome = sim_utils.DomeLightCfg(intensity=2400.0, color=(0.9, 0.91, 0.94))
    dome.func("/World/Light", dome)

    trucks = {}
    for index, (label, prim) in enumerate(TRUCKS):
        trucks[label] = Articulation(truck_rig.articulation_cfg(prim, (index * offset, 0.0, 0.05)))

    ball_cfg = sim_utils.SphereCfg(
        radius=radius,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=float(args_cli.ball_mass_kg)),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.01, rest_offset=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.7, dynamic_friction=0.6, restitution=0.05),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.35, 0.1), roughness=0.5),
    )
    balls = RigidObjectCollection(
        RigidObjectCollectionCfg(
            rigid_objects={
                f"ball_{i}": RigidObjectCfg(prim_path=f"/World/balls/ball_{i}", spawn=ball_cfg)
                for i in range(2 * per_truck)
            }
        )
    )

    camera = Camera(
        CameraCfg(
            prim_path="/World/BedCamera",
            update_period=0.0,
            width=int(args_cli.width),
            height=int(args_cli.height),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=19.0, focus_distance=30.0, horizontal_aperture=24.0, clipping_range=(0.2, 400.0)
            ),
        )
    )

    # Only the right-hand truck gets the SDF bed. Chassis left alone on both, so
    # the bed collider is the single variable.
    touched = truck_rig.finalize_colliders(TRUCKS[1][1], bed="sdf", chassis="asis")
    print(f"[balls] SDF applied to {touched['bed']}", flush=True)

    sim.reset()
    for truck in trucks.values():
        truck.reset()
    camera.reset()

    zero = {label: torch.zeros((1, t.num_joints), device=t.device) for label, t in trucks.items()}
    bed_ids = {label: list(t.joint_names).index(truck_rig.BED_JOINT) for label, t in trucks.items()}

    # Park the balls far below the scene until release, so nothing floats in shot.
    def stage_balls(active: bool, tilt_deg: float = 0.0) -> None:
        poses = torch.zeros((1, 2 * per_truck, 7), device=balls.device)
        poses[0, :, 3] = 1.0
        xs = np.linspace(BED_X[0], BED_X[1], int(args_cli.grid_x))
        ys = np.linspace(BED_Y[0], BED_Y[1], int(args_cli.grid_y))
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        for index in range(len(TRUCKS)):
            lo = index * per_truck
            poses[0, lo : lo + per_truck, 0] = torch.as_tensor(
                gx.reshape(-1) + index * offset, device=balls.device, dtype=torch.float32
            )
            poses[0, lo : lo + per_truck, 1] = torch.as_tensor(gy.reshape(-1), device=balls.device, dtype=torch.float32)
        poses[0, :, 2] = RELEASE_HEIGHT_M if active else -50.0
        balls.write_object_link_pose_to_sim(poses)
        balls.write_object_com_velocity_to_sim(torch.zeros((1, 2 * per_truck, 6), device=balls.device))

    stage_balls(active=False)

    centre_x = 0.5 * offset
    camera.set_world_poses_from_view(
        torch.tensor([[centre_x, 25.0, 15.5]], device=sim.device, dtype=torch.float32),
        torch.tensor([[centre_x, 0.5, 3.0]], device=sim.device, dtype=torch.float32),
    )

    # Anchor the per-truck captions to where each truck actually projects. Placing
    # them by hand got them mirrored: this camera looks from +Y, so its screen-right
    # axis is world -X and the truck at +x renders on the LEFT.
    eye = np.array([centre_x, 25.0, 15.5])
    look = np.array([centre_x, 0.5, 3.0])
    cam_z = -(look - eye) / np.linalg.norm(look - eye)
    cam_x = np.cross(np.array([0.0, 0.0, 1.0]), cam_z)
    cam_x /= np.linalg.norm(cam_x)
    focal_px = 19.0 / 24.0 * float(args_cli.width)

    def project(point) -> tuple[int, int]:
        delta = np.asarray(point, dtype=float) - eye
        depth = max(float(-np.dot(delta, cam_z)), 1e-6)
        return (
            int(round(0.5 * args_cli.width + focal_px * float(np.dot(delta, cam_x)) / depth)),
            int(round(0.92 * args_cli.height)),
        )

    label_anchors = {label: project([index * offset, 0.0, 3.0]) for index, (label, _) in enumerate(TRUCKS)}
    label_text = {"convex": "convex bed (as shipped)", "sdf": "SDF bed (fixed)"}
    label_colour = {"convex": (90, 90, 245), "sdf": (110, 220, 130)}
    print(f"[balls] caption anchors (px): {label_anchors}", flush=True)

    video = output_dir / "bed_collision_balls.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), float(args_cli.fps), (int(args_cli.width), int(args_cli.height))
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {video}")
    steps_per_frame = max(int(round((1.0 / float(args_cli.fps)) / dt)), 1)
    state = {"step": 0, "phase": ""}
    report: dict = {"phases": {}}

    def ball_heights() -> dict[str, np.ndarray]:
        """Resting height of the balls that are inside each bed's cargo area."""

        pos = _tensor(balls.data.object_link_pos_w)[0].detach().cpu().numpy()
        out = {}
        for index, (label, _) in enumerate(TRUCKS):
            sel = pos[index * per_truck : (index + 1) * per_truck]
            local_x = sel[:, 0] - index * offset
            inside = (
                (local_x > BED_X[0] - 0.5)
                & (local_x < BED_X[1] + 0.5)
                & (sel[:, 1] > BED_Y[0] - 0.6)
                & (sel[:, 1] < BED_Y[1] + 0.6)
                & (sel[:, 2] > 1.0)
            )
            out[label] = sel[inside, 2]
        return out

    def render(lines: list[str]) -> np.ndarray:
        sim.render()
        camera.update(dt, force_recompute=True)
        rgb = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
        if rgb.dtype != np.uint8:
            rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        frame = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2BGR)
        overlay = frame.copy()
        cv2.rectangle(overlay, (18, 18), (900, 66 + 34 * len(lines)), (10, 14, 18), -1)
        cv2.addWeighted(overlay, 0.74, frame, 0.26, 0.0, frame)
        cv2.putText(frame, state["phase"], (38, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (80, 220, 255), 2, cv2.LINE_AA)
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (38, 96 + i * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (238, 238, 238), 2, cv2.LINE_AA)
        # Name each truck under where it actually projects.
        heights = ball_heights()
        for label, _ in TRUCKS:
            x, y = label_anchors[label]
            text = label_text[label]
            h = heights[label]
            if h.size:
                text += f"   mean {float(np.mean(h)):.2f} m"
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
            cv2.putText(
                frame,
                text,
                (max(x - tw // 2, 10), y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                label_colour[label],
                2,
                cv2.LINE_AA,
            )
        return frame

    def run(phase: str, seconds: float, tilt_fraction: float) -> dict:
        state["phase"] = phase
        steps = max(int(round(float(seconds) / dt)), 1)
        target = truck_rig.bed_tilt_angle_rad(tilt_fraction)
        for _ in range(steps):
            for label, truck in trucks.items():
                command = zero[label].clone()
                command[0, bed_ids[label]] = target
                truck.set_joint_position_target(command)
                truck.write_data_to_sim()
            sim.step(render=False)
            for truck in trucks.values():
                truck.update(dt)
            balls.update(dt)
            if state["step"] % steps_per_frame == 0:
                heights = ball_heights()
                lines = []
                for label, _ in TRUCKS:
                    h = heights[label]
                    mean = float(np.mean(h)) if h.size else float("nan")
                    lines.append(f"{label:6s} bed: {h.size:3d} balls in bed   mean height {mean:5.2f} m")
                if all(heights[label].size for label, _ in TRUCKS):
                    gap = float(np.mean(heights["convex"]) - np.mean(heights["sdf"]))
                    lines.append(f"convex bed holds them {gap * 1000:+6.0f} mm higher than the SDF bed")
                writer.write(render(lines))
            state["step"] += 1
        heights = ball_heights()
        summary = {
            label: {
                "balls_in_bed": int(heights[label].size),
                "mean_height_m": round(float(np.mean(heights[label])), 4) if heights[label].size else None,
                "min_height_m": round(float(np.min(heights[label])), 4) if heights[label].size else None,
            }
            for label, _ in TRUCKS
        }
        report["phases"][phase] = summary
        print(f"[balls] {phase}: {json.dumps(summary)}", flush=True)
        return summary

    try:
        run("truck settling", args_cli.settle_s, 0.0)
        stage_balls(active=True)
        run("releasing balls over both beds", args_cli.fall_s, 0.0)
        rest = run("settled on the bed floor", args_cli.rest_s, 0.0)
        run("tipping the body up", args_cli.tip_s, 1.0)
        run("body back down", args_cli.lower_s, 0.0)
    finally:
        writer.release()

    convex = rest["convex"]["mean_height_m"]
    sdf = rest["sdf"]["mean_height_m"]
    report["resting_height_gap_mm"] = round((convex - sdf) * 1000.0, 1) if None not in (convex, sdf) else None
    report["ball_radius_m"] = radius
    report["balls_per_truck"] = per_truck
    report["video"] = video.name
    with open(output_dir / "bed_ball_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "phases"}, indent=2), flush=True)
    print(f"[balls] wrote {video}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
