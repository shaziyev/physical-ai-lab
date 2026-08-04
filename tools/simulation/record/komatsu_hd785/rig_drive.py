"""Record an mp4 of the rigged haul truck driving a set-piece manoeuvre.

Route: forward 50 m, 90 deg right turn, forward another 50 m, then reverse 25 m.

Each leg is closed-loop on measured state rather than open-loop on time, because
the truck slips: distances integrate the travelled path and the turn terminates on
accumulated yaw, so "50 m" and "90 deg" are what actually happens, not what was
commanded.  Each leg eases off as it approaches its target and brakes to rest
before the next one begins.

The frame is composed so every move is legible at two scales at once:

* a fixed overview camera, positioned automatically to fit the whole route;
* a chase camera inset, close enough to see the wheels steer and roll;
* a top-down minimap tracing the path driven so far.

Run through Isaac Lab's Python.  Cameras are enabled automatically::

    isaaclab.bat -p tools/simulation/record/komatsu_hd785/rig_drive.py --headless

Artifacts land in ``artifacts/truck_rig_drive/``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "truck_rig_drive"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--leg1-m", "--leg1_m", dest="leg1_m", type=float, default=50.0)
    parser.add_argument(
        "--turn-deg", "--turn_deg", dest="turn_deg", type=float, default=90.0, help="Right turn, positive degrees."
    )
    parser.add_argument("--leg2-m", "--leg2_m", dest="leg2_m", type=float, default=50.0)
    parser.add_argument("--reverse-m", "--reverse_m", dest="reverse_m", type=float, default=25.0)
    parser.add_argument("--cruise-mps", "--cruise_mps", dest="cruise_mps", type=float, default=5.0)
    parser.add_argument("--turn-mps", "--turn_mps", dest="turn_mps", type=float, default=2.5)
    parser.add_argument("--reverse-mps", "--reverse_mps", dest="reverse_mps", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--phase-timeout-s", "--phase_timeout_s", dest="phase_timeout_s", type=float, default=90.0)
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

from robots.komatsu_hd785 import truck_rig  # noqa: E402
from tools.common.recording import tensor_value as _tensor  # noqa: E402

TRUCK_PRIM = "/World/Truck"
SPAWN_HEIGHT_M = 0.05

# Wide lens on the overview camera: the route is ~60 m on a side, and a 24 mm
# lens would have to sit so far back that the truck became a speck.
OVERVIEW_FOCAL_MM = 14.0
OVERVIEW_APERTURE_MM = 24.0
OVERVIEW_ELEVATION_DEG = 42.0
CHASE_FOCAL_MM = 20.0

# Front camera: sits ahead of the truck along its own heading and looks back at
# it, so the front face, cab and steered wheels stay in shot. Keyed off heading
# rather than travel direction, so it still frames the front while reversing.
FRONT_FOCAL_MM = 24.0
FRONT_STANDOFF_M = 16.0
FRONT_SIDE_OFFSET_M = 5.5  # positive is the truck's left, which is the cab side
FRONT_HEIGHT_M = 5.0
FRONT_TARGET_HEIGHT_M = 2.4

# GroundPlaneCfg's collision plane is infinite but its grid mesh is only 100 m
# square by default, so the truck drives off the *visible* ground partway through
# this route. Make the mesh comfortably larger than anywhere the camera can see.
GROUND_SIZE_M = 400.0

# The route plan exists only to frame the camera, so it should predict the real
# arc rather than the ideal one. With round (cylinder) tyre colliders slip is
# negligible and the turn comes out close to the geometric steer-lock radius;
# this small allowance covers the tyre slip angles that remain.
TURN_SLIP_FACTOR = 1.25
ROUTE_MARGIN_M = 16.0

INSET_FRACTION = 0.29  # chase inset width, as a fraction of the frame
MINIMAP_PX = 300
BRAKE_SPEED_MPS = 0.15
BRAKE_TIMEOUT_S = 12.0


def _wrap_deg(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


def _camera(name: str, width: int, height: int, focal_mm: float) -> Camera:
    cfg = CameraCfg(
        prim_path=f"/World/{name}",
        update_period=0.0,
        height=int(height),
        width=int(width),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=float(focal_mm),
            focus_distance=80.0,
            horizontal_aperture=OVERVIEW_APERTURE_MM,
            clipping_range=(0.2, 4000.0),
        ),
    )
    return Camera(cfg=cfg)


def _rgb(camera: Camera) -> np.ndarray:
    image = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
    if image.dtype != np.uint8:
        image = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(image[..., :3])


def planned_route(leg1_m: float, turn_deg: float, leg2_m: float, reverse_m: float) -> np.ndarray:
    """Waypoints the truck should pass through, for framing the overview camera.

    Forward is -Y and right is -X, so the route runs down the -Y axis, swings
    onto the -X axis, and backs up along +X.  The turn radius uses the asset's
    full steer lock; real slip makes the arc wider, which the camera padding
    absorbs.
    """

    radius = TURN_SLIP_FACTOR * truck_rig.WHEELBASE_M / math.tan(truck_rig.STEER_LIMIT_RAD)
    start = np.array([0.0, 0.0])
    leg1_end = np.array([0.0, -float(leg1_m)])
    # Turning right about a centre one radius to the -X side.
    arc_end = np.array([-radius, -float(leg1_m) - radius])
    leg2_end = arc_end + np.array([-float(leg2_m), 0.0])
    reverse_end = leg2_end + np.array([float(reverse_m), 0.0])
    return np.stack([start, leg1_end, arc_end, leg2_end, reverse_end])


def overview_pose(route: np.ndarray, width: int, height: int, margin_m: float = ROUTE_MARGIN_M):
    """Eye and target that fit ``route`` in the overview camera's frustum."""

    low = route.min(axis=0) - margin_m
    high = route.max(axis=0) + margin_m
    centre = 0.5 * (low + high)
    span = float(np.max(high - low))

    half_h_fov = math.atan(OVERVIEW_APERTURE_MM / (2.0 * OVERVIEW_FOCAL_MM))
    half_v_fov = math.atan((OVERVIEW_APERTURE_MM * height / width) / (2.0 * OVERVIEW_FOCAL_MM))
    elevation = math.radians(OVERVIEW_ELEVATION_DEG)
    # Viewed obliquely, the ground square keeps its width but foreshortens
    # vertically by sin(elevation); take whichever axis needs more standoff. The
    # factor covers the perspective spread the flat approximation ignores.
    safety = 1.15
    distance = safety * max(
        0.5 * span / math.tan(half_h_fov),
        0.5 * span * math.sin(elevation) / math.tan(half_v_fov),
    )

    # Look down the +X/+Y diagonal so both legs of the L read as separate moves.
    horizontal = distance * math.cos(elevation) / math.sqrt(2.0)
    eye = (float(centre[0] + horizontal), float(centre[1] + horizontal), float(distance * math.sin(elevation)))
    return eye, (float(centre[0]), float(centre[1]), 2.0), (low, high)


class MiniMap:
    """Top-down trace of the path driven, drawn straight from world XY."""

    def __init__(self, bounds, size_px: int = MINIMAP_PX):
        low, high = bounds
        self.size = int(size_px)
        self.centre = 0.5 * (np.asarray(low) + np.asarray(high))
        self.span = float(np.max(np.asarray(high) - np.asarray(low)))
        self.scale = (self.size - 2 * 18) / self.span

    def to_px(self, xy) -> tuple[int, int]:
        # Screen +X right, +Y up, so world -Y (the truck's forward) reads downward.
        offset = (np.asarray(xy, dtype=np.float64) - self.centre) * self.scale
        return (int(round(self.size / 2 + offset[0])), int(round(self.size / 2 - offset[1])))

    def render(self, path: list[np.ndarray], heading_deg: float) -> np.ndarray:
        panel = np.full((self.size, self.size, 3), 18, dtype=np.uint8)
        step = 10.0
        for axis in (0, 1):
            first = math.ceil((self.centre[axis] - self.span / 2) / step) * step
            for index in range(int(self.span / step) + 2):
                value = first + index * step
                if axis == 0:
                    x, _ = self.to_px((value, self.centre[1]))
                    cv2.line(panel, (x, 0), (x, self.size), (42, 42, 42), 1)
                else:
                    _, y = self.to_px((self.centre[0], value))
                    cv2.line(panel, (0, y), (self.size, y), (42, 42, 42), 1)
        cv2.rectangle(panel, (0, 0), (self.size - 1, self.size - 1), (90, 90, 90), 1)

        if len(path) > 1:
            points = np.array([self.to_px(point[:2]) for point in path], dtype=np.int32)
            cv2.polylines(panel, [points], False, (90, 235, 255), 2, cv2.LINE_AA)
        if path:
            cv2.circle(panel, self.to_px(path[0][:2]), 5, (120, 255, 140), -1, cv2.LINE_AA)
            here = self.to_px(path[-1][:2])
            cv2.circle(panel, here, 6, (255, 255, 255), -1, cv2.LINE_AA)
            # Heading arrow: yaw 0 faces world -Y, which is downward here.
            angle = math.radians(heading_deg)
            forward = (math.sin(angle), -math.cos(angle))
            tip = (int(here[0] + 20 * forward[0]), int(here[1] - 20 * forward[1]))
            cv2.arrowedLine(panel, here, tip, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.4)

        cv2.putText(
            panel, "route (top-down)", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA
        )
        bar_px = int(round(20.0 * self.scale))
        base = self.size - 16
        cv2.line(panel, (14, base), (14 + bar_px, base), (220, 220, 220), 2)
        cv2.putText(panel, "20 m", (14, base - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(
            panel,
            "+X",
            (self.size - 30, self.size // 2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel, "+Y", (self.size // 2 + 6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA
        )
        return panel


class Driver:
    """Commands the articulation and tracks distance and heading."""

    def __init__(self, truck: Articulation):
        self.truck = truck
        names = list(truck.joint_names)
        self.wheel_ids = [names.index(name) for name in truck_rig.WHEEL_JOINTS]
        self.steer_ids = [names.index(name) for name in truck_rig.STEER_JOINTS]
        self.bed_id = names.index(truck_rig.BED_JOINT)
        self._zero_bed = torch.zeros((1, 1), device=truck.device, dtype=torch.float32)
        self.path: list[np.ndarray] = [self.position.copy()]
        self.distance_m = 0.0
        self.heading_deg = 0.0  # accumulated, so it does not wrap at +/-180
        self._last_yaw = self._raw_yaw
        self._last_pos = self.position.copy()

    @property
    def position(self) -> np.ndarray:
        return _tensor(self.truck.data.root_pos_w)[0].detach().cpu().numpy().copy()

    @property
    def _raw_yaw(self) -> float:
        # Quaternions are XYZW in this Isaac Lab build.
        x, y, z, w = (float(v) for v in _tensor(self.truck.data.root_quat_w)[0].detach().cpu().numpy())
        return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    @property
    def speed_mps(self) -> float:
        return float(np.linalg.norm(_tensor(self.truck.data.root_lin_vel_w)[0, :2].detach().cpu().numpy()))

    @property
    def steer_angles_deg(self) -> tuple[float, float]:
        values = _tensor(self.truck.data.joint_pos)[0].detach().cpu().numpy()[self.steer_ids]
        return (math.degrees(float(values[0])), math.degrees(float(values[1])))

    @property
    def wheel_speed_rad_s(self) -> float:
        return float(np.mean(_tensor(self.truck.data.joint_vel)[0].detach().cpu().numpy()[self.wheel_ids]))

    def observe(self) -> None:
        """Integrate travelled path and unwrapped heading; call once per step."""

        position = self.position
        self.distance_m += float(np.linalg.norm(position[:2] - self._last_pos[:2]))
        self._last_pos = position
        yaw = self._raw_yaw
        self.heading_deg += _wrap_deg(yaw - self._last_yaw)
        self._last_yaw = yaw

    def command(self, ground_speed_mps: float, steer_rad: float) -> None:
        device = self.truck.device
        speed = truck_rig.wheel_speed_for_ground_speed(ground_speed_mps)
        self.truck.set_joint_velocity_target(
            torch.full((1, len(self.wheel_ids)), float(speed), device=device), joint_ids=self.wheel_ids
        )
        left, right = truck_rig.ackermann_steer_angles(steer_rad)
        self.truck.set_joint_position_target(
            torch.tensor([[left, right]], device=device, dtype=torch.float32), joint_ids=self.steer_ids
        )
        self.truck.set_joint_position_target(self._zero_bed, joint_ids=[self.bed_id])
        self.truck.write_data_to_sim()


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    route = planned_route(args_cli.leg1_m, args_cli.turn_deg, args_cli.leg2_m, args_cli.reverse_m)
    eye, target, bounds = overview_pose(route, args_cli.width, args_cli.height)
    print(f"[record] planned route waypoints:\n{np.round(route, 2)}", flush=True)
    print(f"[record] overview camera eye={tuple(round(v, 1) for v in eye)} target={target}", flush=True)

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, render_interval=1, device=args_cli.device))
    spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(size=(GROUND_SIZE_M, GROUND_SIZE_M)))
    light = sim_utils.DomeLightCfg(intensity=2600.0, color=(0.92, 0.92, 0.92))
    light.func("/World/Light", light)

    truck = Articulation(truck_rig.articulation_cfg(TRUCK_PRIM, (0.0, 0.0, SPAWN_HEIGHT_M)))
    inset_w = int(args_cli.width * INSET_FRACTION) // 2 * 2
    inset_h = int(inset_w * 9 / 16) // 2 * 2
    overview = _camera("OverviewCamera", args_cli.width, args_cli.height, OVERVIEW_FOCAL_MM)
    chase = _camera("ChaseCamera", inset_w, inset_h, CHASE_FOCAL_MM)
    front = _camera("FrontCamera", inset_w, inset_h, FRONT_FOCAL_MM)

    # SDF for the dump body, tighter hulls elsewhere: cannot be baked into
    # the asset because the PhysX SDF schema is unavailable to the builder.
    truck_rig.finalize_colliders(TRUCK_PRIM)

    sim.reset()
    truck.reset()
    overview.reset()
    chase.reset()
    front.reset()
    dt = float(sim.get_physics_dt())

    driver = Driver(truck)
    minimap = MiniMap(bounds)
    overview.set_world_poses_from_view(
        torch.tensor([eye], device=truck.device, dtype=torch.float32),
        torch.tensor([target], device=truck.device, dtype=torch.float32),
    )

    video_path = output_dir / "truck_rig_manoeuvre.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args_cli.fps),
        (int(args_cli.width), int(args_cli.height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {video_path}")

    steps_per_frame = max(int(round((1.0 / float(args_cli.fps)) / dt)), 1)
    state = {"step": 0, "phase": "", "detail": "", "stills": 0}
    metrics: dict = {"phases": {}}

    def _look(camera: Camera, eye_xy, eye_z: float, target_xy, target_z: float) -> None:
        camera.set_world_poses_from_view(
            torch.tensor(
                [[float(eye_xy[0]), float(eye_xy[1]), float(eye_z)]], device=truck.device, dtype=torch.float32
            ),
            torch.tensor(
                [[float(target_xy[0]), float(target_xy[1]), float(target_z)]],
                device=truck.device,
                dtype=torch.float32,
            ),
        )

    def capture(save_still: bool = False) -> None:
        position = driver.position
        angle = math.radians(driver.heading_deg)
        forward = np.array([math.sin(angle), -math.cos(angle)])
        left = np.array([-forward[1], forward[0]])

        # Chase camera trails the truck's heading; front camera leads it.
        _look(chase, position[:2] - forward * 20.0 + left * 8.0, 8.0, position[:2], 3.0)
        _look(
            front,
            position[:2] + forward * FRONT_STANDOFF_M + left * FRONT_SIDE_OFFSET_M,
            FRONT_HEIGHT_M,
            position[:2],
            FRONT_TARGET_HEIGHT_M,
        )
        sim.render()
        for camera in (overview, chase, front):
            camera.update(dt, force_recompute=True)

        frame = cv2.cvtColor(_rgb(overview), cv2.COLOR_RGB2BGR)
        panels = [
            (cv2.cvtColor(_rgb(chase), cv2.COLOR_RGB2BGR), "chase view"),
            (cv2.cvtColor(_rgb(front), cv2.COLOR_RGB2BGR), "front view"),
            (minimap.render(driver.path, driver.heading_deg), "route (top-down)"),
        ]
        # Lay the panels along the bottom edge: the two camera insets from the
        # left, the minimap pinned right.
        x = 18
        for index, (panel, label) in enumerate(panels):
            y0 = frame.shape[0] - panel.shape[0] - 18
            x0 = frame.shape[1] - panel.shape[1] - 18 if index == len(panels) - 1 else x
            frame[y0 : y0 + panel.shape[0], x0 : x0 + panel.shape[1]] = panel
            cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + panel.shape[1], y0 + panel.shape[0]), (90, 90, 90), 1)
            if label != "route (top-down)":  # the minimap draws its own caption
                cv2.putText(
                    frame, label, (x0 + 10, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA
                )
            x = x0 + panel.shape[1] + 12

        left, right = driver.steer_angles_deg
        lines = [
            state["detail"],
            f"leg {driver.distance_m - state['leg_start']:6.2f} m    total {driver.distance_m:6.2f} m",
            f"heading {driver.heading_deg:7.2f} deg    speed {driver.speed_mps:5.2f} m/s",
            f"steer {left:6.1f} / {right:6.1f} deg    wheels {driver.wheel_speed_rad_s:6.2f} rad/s",
        ]
        overlay = frame.copy()
        cv2.rectangle(overlay, (18, 18), (700, 78 + 32 * len(lines)), (10, 14, 18), -1)
        cv2.addWeighted(overlay, 0.74, frame, 0.26, 0.0, frame)
        cv2.putText(frame, state["phase"], (38, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 220, 255), 2, cv2.LINE_AA)
        for index, line in enumerate(lines):
            cv2.putText(
                frame, line, (38, 100 + index * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (238, 238, 238), 2, cv2.LINE_AA
            )

        writer.write(frame)
        if save_still:
            name = f"{state['stills']:02d}_{state['phase'].replace(' ', '_').replace('/', '')}.png"
            cv2.imwrite(str(output_dir / name), frame)
            state["stills"] += 1

    def advance(controller, done, phase: str, timeout_s: float, still: bool = True) -> dict:
        """Step until ``done()``, driving with ``controller()`` and recording frames."""

        state["phase"] = phase
        state["leg_start"] = driver.distance_m
        start_pos, start_heading = driver.position, driver.heading_deg
        limit = max(int(round(float(timeout_s) / dt)), 1)
        elapsed = 0
        while elapsed < limit and not done():
            speed, steer, detail = controller()
            state["detail"] = detail
            driver.command(speed, steer)
            sim.step(render=False)
            truck.update(dt)
            driver.observe()
            if state["step"] % steps_per_frame == 0:
                driver.path.append(driver.position.copy())
                capture()
            state["step"] += 1
            elapsed += 1
        capture(save_still=still)
        end_pos = driver.position
        summary = {
            "seconds": round(elapsed * dt, 2),
            "leg_distance_m": round(driver.distance_m - state["leg_start"], 3),
            "heading_change_deg": round(driver.heading_deg - start_heading, 2),
            "straight_line_m": round(float(np.linalg.norm(end_pos[:2] - start_pos[:2])), 3),
            "end_xy": [round(float(end_pos[0]), 2), round(float(end_pos[1]), 2)],
            "end_speed_mps": round(driver.speed_mps, 3),
            "timed_out": elapsed >= limit,
        }
        metrics["phases"][phase] = summary
        print(f"[record] {phase}: {json.dumps(summary)}", flush=True)
        return summary

    def straight_leg(name: str, target_m: float, cruise_mps: float, reverse: bool = False) -> dict:
        start = driver.distance_m
        sign = -1.0 if reverse else 1.0

        def controller():
            remaining = float(target_m) - (driver.distance_m - start)
            # Ease off near the target so a 51.7 t truck does not coast past it.
            speed = min(float(cruise_mps), max(0.7, 0.55 * remaining))
            return sign * speed, 0.0, f"target {float(target_m):.1f} m    remaining {remaining:6.2f} m"

        def done():
            return (driver.distance_m - start) >= float(target_m)

        return advance(controller, done, name, args_cli.phase_timeout_s)

    def brake(name: str) -> dict:
        def controller():
            return 0.0, 0.0, f"braking to rest ({driver.speed_mps:.2f} m/s)"

        def done():
            return driver.speed_mps < BRAKE_SPEED_MPS

        return advance(controller, done, name, BRAKE_TIMEOUT_S, still=False)

    def hold(name: str, seconds: float) -> dict:
        """Stand still for a fixed span, so the clip opens on a settled truck."""

        budget = {"steps": max(int(round(float(seconds) / dt)), 1)}

        def controller():
            return 0.0, 0.0, "settling onto its wheels"

        def done():
            budget["steps"] -= 1
            return budget["steps"] <= 0

        return advance(controller, done, name, float(seconds) + 1.0, still=False)

    def right_turn(name: str, target_deg: float) -> dict:
        start = driver.heading_deg

        def controller():
            # Right turn: heading decreases, steer command is negative.
            turned = start - driver.heading_deg
            remaining = float(target_deg) - turned
            ease = min(1.0, max(0.22, remaining / 22.0))
            steer = -truck_rig.STEER_LIMIT_RAD * ease
            return (
                float(args_cli.turn_mps),
                steer,
                f"target {float(target_deg):.0f} deg    remaining {remaining:6.2f} deg",
            )

        def done():
            return (start - driver.heading_deg) >= float(target_deg)

        return advance(controller, done, name, args_cli.phase_timeout_s)

    try:
        hold("ready", 2.0)
        # Phase names key both the metrics dict and the still filenames, so the
        # two straight legs have to be distinguishable.
        leg1 = straight_leg(f"leg 1 - forward {args_cli.leg1_m:.0f} m", args_cli.leg1_m, args_cli.cruise_mps)
        brake("stop before the turn")
        turn = right_turn(f"turn {args_cli.turn_deg:.0f} deg right", args_cli.turn_deg)
        brake("stop after the turn")
        leg2 = straight_leg(f"leg 2 - forward {args_cli.leg2_m:.0f} m", args_cli.leg2_m, args_cli.cruise_mps)
        brake("stop before reversing")
        reverse = straight_leg(
            f"leg 3 - reverse {args_cli.reverse_m:.0f} m", args_cli.reverse_m, args_cli.reverse_mps, reverse=True
        )
        brake("parked")
    finally:
        writer.release()

    metrics.update(
        {
            "requested": {
                "leg1_m": float(args_cli.leg1_m),
                "turn_deg": float(args_cli.turn_deg),
                "leg2_m": float(args_cli.leg2_m),
                "reverse_m": float(args_cli.reverse_m),
            },
            "achieved": {
                "leg1_m": leg1["leg_distance_m"],
                "turn_deg": round(-turn["heading_change_deg"], 2),
                "leg2_m": leg2["leg_distance_m"],
                "reverse_m": reverse["leg_distance_m"],
            },
            "turn_arc_travel_m": turn["leg_distance_m"],
            "total_path_m": round(driver.distance_m, 2),
            "final_heading_deg": round(driver.heading_deg, 2),
            "video": video_path.name,
            "video_seconds": round(state["step"] / steps_per_frame / float(args_cli.fps), 1),
        }
    )
    with open(output_dir / "drive_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics["achieved"], indent=2), flush=True)

    failures = []
    for key, requested in (("leg1_m", args_cli.leg1_m), ("leg2_m", args_cli.leg2_m), ("reverse_m", args_cli.reverse_m)):
        achieved = metrics["achieved"][key]
        if abs(achieved - float(requested)) > 0.05 * float(requested) + 0.5:
            failures.append(f"{key}: asked {float(requested):.1f} m, drove {achieved:.2f} m")
    if abs(metrics["achieved"]["turn_deg"] - float(args_cli.turn_deg)) > 5.0:
        failures.append(f"turn: asked {float(args_cli.turn_deg):.0f} deg, turned {metrics['achieved']['turn_deg']:.2f}")
    if any(phase.get("timed_out") for phase in metrics["phases"].values()):
        failures.append(
            "a phase hit its timeout: " + ", ".join(k for k, v in metrics["phases"].items() if v.get("timed_out"))
        )
    if not video_path.exists() or video_path.stat().st_size == 0:
        failures.append("no video was written")
    if failures:
        raise RuntimeError("Manoeuvre did not match the request:\n  - " + "\n  - ".join(failures))
    print(f"[record] PASS: {video_path} ({metrics['video_seconds']:.1f} s)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
