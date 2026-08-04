"""Record a closed-bucket marble containment and release check.

The MathWorks excavator holds real rigid-body marbles in its authored SDF
bucket while elevated, then opens the bucket under normal PhysX gravity and
contact.  The resulting video and metrics are deterministic public evidence
that the bucket collider is concave, open, and attached to the articulation.

Run through Isaac Lab's launcher::

    isaaclab.bat -p tools/simulation/record/mathscavator9000/marble_dump.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "asset_media" / "isaac" / "dynamics" / "excavator_marbles"
EXCAVATOR_USD = ROOT / "assets" / "mathscavator9000" / "mathscavator9000_runtime.usd"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--marble-radius-m", "--marble_radius_m", dest="marble_radius_m", type=float, default=0.075)
    parser.add_argument("--marble-mass-kg", "--marble_mass_kg", dest="marble_mass_kg", type=float, default=2.0)
    parser.add_argument("--load-s", "--load_s", dest="load_s", type=float, default=2.0)
    parser.add_argument("--closed-hold-s", "--closed_hold_s", dest="closed_hold_s", type=float, default=2.5)
    parser.add_argument("--open-s", "--open_s", dest="open_s", type=float, default=5.0)
    parser.add_argument("--open-hold-s", "--open_hold_s", dest="open_hold_s", type=float, default=3.0)
    parser.add_argument("--warmup-s", "--warmup_s", dest="warmup_s", type=float, default=2.5)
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
    ArticulationCfg,
    RigidObjectCfg,
    RigidObjectCollection,
    RigidObjectCollectionCfg,
)
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: E402

from robots.mathscavator9000.constants import (  # noqa: E402
    BUCKET_LINK,
    BUCKET_LOCAL_BOX_MAX,
    BUCKET_LOCAL_BOX_MIN,
    JOINT_NAMES,
)
from tools.common.recording import tensor_value as _tensor  # noqa: E402

SPAWN_Z_M = 3.42
# Recorded carry/dump geometry from the supplied human teleoperation episode.
# Near-zero bucket angle curls the cavity upward; the negative angle uncurls it.
CLOSED_POSE = np.asarray([0.0, 0.556, -0.319, -0.027], dtype=np.float32)
OPEN_POSE = np.asarray([0.0, 0.556, -0.319, -1.879], dtype=np.float32)


def _camera(width: int, height: int) -> Camera:
    return Camera(
        CameraCfg(
            prim_path="/World/ExcavatorMarbleCamera",
            update_period=0.0,
            width=int(width),
            height=int(height),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=34.0,
                focus_distance=28.0,
                horizontal_aperture=24.0,
                clipping_range=(0.1, 250.0),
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
    in_bucket: int,
    above_ground: int,
    total_count: int,
    bucket_deg: float,
) -> np.ndarray:
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = frame.copy()
    cv2.rectangle(overlay, (22, 22), (1180, 176), (10, 14, 18), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    cv2.putText(
        frame,
        f"EXCAVATOR BUCKET MARBLE CHECK - {phase.upper()}",
        (46, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        (80, 220, 255),
        2,
        cv2.LINE_AA,
    )
    lines = (
        f"t {elapsed_s:5.2f} s | bucket joint {bucket_deg:+6.1f} deg | "
        f"marbles in bucket {in_bucket:3d}/{total_count:3d}",
        f"marbles above ground {above_ground:3d}/{total_count:3d}",
        "authored articulation / SDF bucket / real gravity + contact",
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
    if not EXCAVATOR_USD.is_file():
        raise FileNotFoundError(EXCAVATOR_USD)
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / 120.0

    # A collision-safe 5 x 5 x 4 fill grid, expressed in the bucket link frame.
    local_grid = np.asarray(
        [
            [x, y, z]
            for z in (-0.24, -0.07, 0.10, 0.27)
            for y in (-1.40, -1.13, -0.86, -0.59, -0.32)
            for x in (-0.36, -0.18, 0.0, 0.18, 0.36)
        ],
        dtype=np.float32,
    )
    count = int(local_grid.shape[0])
    radius = float(args_cli.marble_radius_m)

    sim = SimulationContext(SimulationCfg(dt=dt, render_interval=1, device=str(args_cli.device)))
    spawn_ground_plane(prim_path="/World/Ground", cfg=GroundPlaneCfg(size=(80.0, 80.0)))
    light = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.94, 0.95, 1.0))
    light.func("/World/DomeLight", light)
    excavator = Articulation(
        ArticulationCfg(
            prim_path="/World/Excavator",
            spawn=sim_utils.UsdFileCfg(usd_path=str(EXCAVATOR_USD), activate_contact_sensors=False),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, SPAWN_Z_M),
                joint_pos={name: float(value) for name, value in zip(JOINT_NAMES, CLOSED_POSE)},
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=list(JOINT_NAMES),
                    stiffness=5.0e7,
                    damping=5.0e6,
                    effort_limit_sim=5.0e6,
                )
            },
        )
    )
    marble_cfg = sim_utils.SphereCfg(
        radius=radius,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            max_depenetration_velocity=1.5,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=float(args_cli.marble_mass_kg)),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.010, rest_offset=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.78,
            dynamic_friction=0.68,
            restitution=0.06,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.98, 0.23, 0.04), metallic=0.06, roughness=0.34),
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
    sim.reset()
    excavator.reset()
    camera.reset()
    camera.set_world_poses_from_view(
        torch.tensor([[-14.0, -6.0, 12.5]], device=excavator.device, dtype=torch.float32),
        torch.tensor([[0.0, 4.0, 4.2]], device=excavator.device, dtype=torch.float32),
    )

    joint_names = list(excavator.joint_names)
    joint_ids = [joint_names.index(name) for name in JOINT_NAMES]
    bucket_joint_id = joint_ids[-1]
    bucket_body_id = list(excavator.body_names).index(BUCKET_LINK)
    command = torch.as_tensor(CLOSED_POSE[None, :], device=excavator.device, dtype=torch.float32)

    hidden = torch.zeros((1, count, 7), device=marbles.device, dtype=torch.float32)
    hidden[0, :, 2] = -50.0
    hidden[0, :, 3] = 1.0
    marbles.write_object_link_pose_to_sim(hidden)
    marbles.write_object_com_velocity_to_sim(torch.zeros((1, count, 6), device=marbles.device, dtype=torch.float32))

    with torch.inference_mode():
        for _ in range(int(round(float(args_cli.warmup_s) / dt))):
            excavator.set_joint_position_target(command, joint_ids=joint_ids)
            excavator.write_data_to_sim()
            sim.step(render=False)
            excavator.update(dt)

    def stage_above_bucket(drop_height_m: float = 1.0) -> None:
        body_pos = _tensor(excavator.data.body_pos_w)[0, bucket_body_id]
        body_quat = _tensor(excavator.data.body_quat_w)[0, bucket_body_id]
        local = torch.as_tensor(local_grid, device=marbles.device, dtype=torch.float32)
        quat = body_quat[None, :].expand(count, -1)
        world = body_pos[None, :] + quat_apply(quat, local)
        world[:, 2] += float(drop_height_m)
        poses = torch.zeros((1, count, 7), device=marbles.device, dtype=torch.float32)
        poses[0, :, :3] = world
        poses[0, :, 3] = 1.0
        marbles.write_object_link_pose_to_sim(poses)
        marbles.write_object_com_velocity_to_sim(torch.zeros((1, count, 6), device=marbles.device, dtype=torch.float32))

    def marble_counts() -> tuple[int, int]:
        positions = _tensor(marbles.data.object_link_pos_w)[0]
        body_pos = _tensor(excavator.data.body_pos_w)[0, bucket_body_id]
        body_quat = _tensor(excavator.data.body_quat_w)[0, bucket_body_id]
        rel = positions - body_pos[None, :]
        local = quat_apply_inverse(body_quat[None, :].expand(count, -1), rel)
        lower = torch.as_tensor(BUCKET_LOCAL_BOX_MIN, device=positions.device)
        upper = torch.as_tensor(BUCKET_LOCAL_BOX_MAX, device=positions.device)
        in_bucket = torch.all((local >= lower) & (local <= upper), dim=-1)
        above_ground = positions[:, 2] > radius + 0.08
        return int(in_bucket.sum().item()), int(above_ground.sum().item())

    stage_above_bucket()
    video_path = output_dir / "excavator_marble_dump.mp4"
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

    def run_phase(name: str, seconds: float, target_pose: np.ndarray) -> dict[str, object]:
        nonlocal elapsed, global_step, command
        steps = max(int(round(float(seconds) / dt)), 1)
        start = command.clone()
        target = torch.as_tensor(target_pose[None, :], device=excavator.device, dtype=torch.float32)
        for step in range(steps):
            progress = (step + 1) / steps
            smooth = progress * progress * (3.0 - 2.0 * progress)
            command = start + (target - start) * smooth
            excavator.set_joint_position_target(command, joint_ids=joint_ids)
            excavator.write_data_to_sim()
            sim.step(render=False)
            excavator.update(dt)
            marbles.update(dt)
            elapsed += dt
            global_step += 1
            if global_step % capture_stride:
                continue
            in_bucket, above_ground = marble_counts()
            bucket_deg = math.degrees(float(_tensor(excavator.data.joint_pos)[0, bucket_joint_id]))
            sim.render()
            camera.update(dt, force_recompute=True)
            writer.write(_label(_rgb(camera), name, elapsed, in_bucket, above_ground, count, bucket_deg))
        in_bucket, above_ground = marble_counts()
        bucket_deg = math.degrees(float(_tensor(excavator.data.joint_pos)[0, bucket_joint_id]))
        summary = {
            "marbles_in_bucket": in_bucket,
            "marbles_above_ground": above_ground,
            "bucket_joint_deg": bucket_deg,
        }
        sim.render()
        camera.update(dt, force_recompute=True)
        still = _label(_rgb(camera), name, elapsed, in_bucket, above_ground, count, bucket_deg)
        cv2.imwrite(
            str(output_dir / f"phase_{len(report['phases']) + 1:02d}_{name.replace(' ', '_')}.png"),
            still,
        )
        report["phases"][name] = summary
        print(f"[excavator-marbles] {name}: {json.dumps(summary)}", flush=True)
        return summary

    try:
        run_phase("marbles loading", float(args_cli.load_s), CLOSED_POSE)
        loaded = run_phase("closed bucket filled", float(args_cli.closed_hold_s), CLOSED_POSE)
        run_phase("bucket opening", float(args_cli.open_s), OPEN_POSE)
        released = run_phase("marbles released", float(args_cli.open_hold_s), OPEN_POSE)
    finally:
        writer.release()

    loaded_count = int(loaded["marbles_in_bucket"])
    retained_count = int(released["marbles_in_bucket"])
    released_fraction = 1.0 - retained_count / max(loaded_count, 1)
    report.update(
        {
            "asset": "assets/mathscavator9000/mathscavator9000_runtime.usd",
            "bucket_collider": "sdf",
            "marble_count": count,
            "marble_radius_m": radius,
            "closed_bucket_count": loaded_count,
            "open_bucket_count": retained_count,
            "released_fraction": released_fraction,
            "containment_pass": bool(loaded_count >= int(0.75 * count)),
            "release_pass": bool(released_fraction >= 0.90),
            "video": video_path.name,
        }
    )
    (output_dir / "validation_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "phases"}, indent=2), flush=True)
    if not report["containment_pass"] or not report["release_pass"]:
        print("[excavator-marbles] FAIL: bucket containment/release contract not met", flush=True)
        return 1
    print(f"[excavator-marbles] PASS: evidence written to {output_dir}", flush=True)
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
