"""Diagnose ride vibration on the articulated haul truck.

Drives straight at several speeds and reports the amplitude and dominant
frequency of the chassis's vertical motion, per wheel station.

The decisive signal is how the dominant frequency scales with speed:

* frequency proportional to speed  -> geometric, i.e. the tyre collider is a
  faceted polygon and the truck is riding over its flats;
* frequency independent of speed   -> a structural or numerical mode (drive
  gains, joint stiffness, mass ratios).

Variants can be applied without rebuilding the asset, so one run can compare a
candidate fix against the baseline::

    isaaclab.bat -p tools/diagnostics/komatsu_hd785/ride_vibration.py --headless
    isaaclab.bat -p tools/diagnostics/komatsu_hd785/ride_vibration.py --headless --hull-vertex-limit 255
    isaaclab.bat -p tools/diagnostics/komatsu_hd785/ride_vibration.py --headless --wheel-damping 2e4

Runs headless with no cameras, so it is fast.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "artifacts" / "truck_rig_vibration"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--speeds-mps", "--speeds_mps", dest="speeds_mps", type=float, nargs="+", default=[1.5, 3.0, 4.5]
    )
    parser.add_argument("--settle-s", "--settle_s", dest="settle_s", type=float, default=3.0)
    parser.add_argument(
        "--spinup-s", "--spinup_s", dest="spinup_s", type=float, default=4.0, help="Discarded before measuring."
    )
    parser.add_argument("--measure-s", "--measure_s", dest="measure_s", type=float, default=6.0)
    parser.add_argument("--hull-vertex-limit", "--hull_vertex_limit", dest="hull_vertex_limit", type=int, default=None)
    parser.add_argument("--wheel-damping", "--wheel_damping", dest="wheel_damping", type=float, default=None)
    parser.add_argument("--wheel-armature", "--wheel_armature", dest="wheel_armature", type=float, default=None)
    parser.add_argument(
        "--knuckle-mass",
        "--knuckle_mass",
        dest="knuckle_mass",
        type=float,
        default=None,
        help="Override steering knuckle mass; tests the chassis:knuckle mass ratio.",
    )
    parser.add_argument(
        "--max-depenetration-velocity",
        "--max_depenetration_velocity",
        dest="max_depenetration_velocity",
        type=float,
        default=None,
        help="Cap how fast PhysX pushes an overlapping body out. Unset leaves the PhysX default, "
        "which is effectively unbounded and launches a heavy body out of a deep contact.",
    )
    parser.add_argument(
        "--solver-position-iterations",
        "--solver_position_iterations",
        dest="solver_position_iterations",
        type=int,
        default=None,
    )
    parser.add_argument("--ground-friction", "--ground_friction", dest="ground_friction", type=float, default=None)
    parser.add_argument("--rest-offset", "--rest_offset", dest="rest_offset", type=float, default=None)
    parser.add_argument("--contact-offset", "--contact_offset", dest="contact_offset", type=float, default=None)
    parser.add_argument("--usd", type=str, default=None, help="Override the rigged-truck USD under test.")
    parser.add_argument(
        "--driven-axle", "--driven_axle", dest="driven_axle", type=str, default="rear", choices=["rear", "all"]
    )
    parser.add_argument(
        "--legacy-contacts",
        "--legacy_contacts",
        dest="legacy_contacts",
        action="store_true",
        help="Leave friction/offsets at PhysX defaults.",
    )
    parser.add_argument("--label", type=str, default="baseline")
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = False
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane  # noqa: E402
from pxr import Sdf, UsdPhysics  # noqa: E402

from robots.komatsu_hd785 import truck_rig  # noqa: E402
from tools.common.recording import tensor_value as _tensor  # noqa: E402

TRUCK_PRIM = "/World/Truck"


def _apply_hull_vertex_limit(limit: int) -> int:
    """Raise the PhysX convex-hull budget on the tyre colliders.

    Isaac's default of 64 vertices, spread over a tyre's two rim circles, leaves
    roughly a 32-sided silhouette; the source mesh is a 180-gon.
    """

    stage = omni.usd.get_context().get_stage()
    touched = 0
    for prim in stage.Traverse():
        if "/tyres/" not in str(prim.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        prim.CreateAttribute("physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, custom=False).Set(
            int(limit)
        )
        touched += 1
    return touched


def dump_physics_state() -> dict:
    """Read back what PhysX actually resolved, rather than what we asked for."""

    stage = omni.usd.get_context().get_stage()
    state: dict = {"links": {}, "tyres": {}}
    root = stage.GetPrimAtPath(TRUCK_PRIM)
    for attr in (
        "physxArticulation:enabledSelfCollisions",
        "physxArticulation:solverPositionIterationCount",
        "physxArticulation:solverVelocityIterationCount",
    ):
        a = root.GetAttribute(attr)
        state[attr.split(":")[-1]] = a.Get() if a and a.IsValid() else "unset"
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith(TRUCK_PRIM):
            continue
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            entry = {}
            for attr in ("physxRigidBody:maxDepenetrationVelocity", "physxRigidBody:solverPositionIterationCount"):
                a = prim.GetAttribute(attr)
                entry[attr.split(":")[-1]] = a.Get() if a and a.IsValid() else "unset"
            state["links"][prim.GetName()] = entry
        if "/tyres/" in path and prim.HasAPI(UsdPhysics.CollisionAPI):
            entry = {"approximation": UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()}
            for attr in (
                "physxCollision:contactOffset",
                "physxCollision:restOffset",
                "physxConvexHullCollision:hullVertexLimit",
            ):
                a = prim.GetAttribute(attr)
                entry[attr.split(":")[-1]] = a.Get() if a and a.IsValid() else "unset"
            rel = prim.GetRelationship("material:binding:physics")
            entry["physics_material"] = [t.name for t in rel.GetTargets()] if rel else "none"
            state["tyres"][path.split("/tyres/")[1].split("/")[0]] = entry
    return state


def dominant_frequency(signal: np.ndarray, rate_hz: float) -> tuple[float, float]:
    """Peak frequency and its amplitude, ignoring DC and the lowest bins."""

    values = np.asarray(signal, dtype=np.float64)
    values = values - values.mean()
    if len(values) < 16:
        return 0.0, 0.0
    window = np.hanning(len(values))
    spectrum = np.abs(np.fft.rfft(values * window)) * (2.0 / np.sum(window))
    freqs = np.fft.rfftfreq(len(values), d=1.0 / rate_hz)
    keep = freqs > 1.0  # below 1 Hz is ride height drift, not vibration
    if not keep.any():
        return 0.0, 0.0
    index = int(np.argmax(spectrum[keep]))
    return float(freqs[keep][index]), float(spectrum[keep][index])


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, render_interval=1000, device=args_cli.device))
    ground = GroundPlaneCfg(size=(500.0, 500.0))
    if args_cli.ground_friction is not None:
        ground.physics_material.static_friction = float(args_cli.ground_friction)
        ground.physics_material.dynamic_friction = float(args_cli.ground_friction)
    spawn_ground_plane(prim_path="/World/ground", cfg=ground)

    if args_cli.usd is not None:
        truck_rig.RIGGED_TRUCK_USD = Path(args_cli.usd).resolve()
        print(f"[vib] asset under test: {truck_rig.RIGGED_TRUCK_USD}", flush=True)
    cfg = truck_rig.articulation_cfg(
        TRUCK_PRIM,
        (0.0, 0.0, 0.05),
        driven_axle=args_cli.driven_axle,
        tune_contacts=not args_cli.legacy_contacts,
    )
    drive_group = "wheels" if args_cli.driven_axle == "all" else "drive_wheels"
    if args_cli.wheel_damping is not None:
        cfg.actuators[drive_group].damping = float(args_cli.wheel_damping)
    if args_cli.wheel_armature is not None:
        for group in cfg.actuators.values():
            group.armature = float(args_cli.wheel_armature)
    truck = Articulation(cfg)

    tyres_touched = 0
    if args_cli.hull_vertex_limit is not None:
        tyres_touched = _apply_hull_vertex_limit(args_cli.hull_vertex_limit)
    stage = omni.usd.get_context().get_stage()
    bodies_touched = 0
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(TRUCK_PRIM) or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if args_cli.max_depenetration_velocity is not None:
            prim.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float, custom=False).Set(
                float(args_cli.max_depenetration_velocity)
            )
            bodies_touched += 1
        if args_cli.solver_position_iterations is not None:
            prim.CreateAttribute(
                "physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int, custom=False
            ).Set(int(args_cli.solver_position_iterations))
    for prim in stage.Traverse():
        if "/tyres/" not in str(prim.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        for flag, attr in (
            (args_cli.rest_offset, "physxCollision:restOffset"),
            (args_cli.contact_offset, "physxCollision:contactOffset"),
        ):
            if flag is not None:
                prim.CreateAttribute(attr, Sdf.ValueTypeNames.Float, custom=False).Set(float(flag))

    knuckles_touched = 0
    if args_cli.knuckle_mass is not None:
        for name in truck_rig.KNUCKLE_LINKS:
            prim = stage.GetPrimAtPath(f"{TRUCK_PRIM}/{name}")
            mass_api = UsdPhysics.MassAPI(prim)
            mass_api.GetMassAttr().Set(float(args_cli.knuckle_mass))
            # Scale inertia with the mass so the body stays physically sensible.
            scale = float(args_cli.knuckle_mass) / truck_rig.KNUCKLE_MASS_KG
            inertia = mass_api.GetDiagonalInertiaAttr().Get()
            mass_api.GetDiagonalInertiaAttr().Set(tuple(float(v) * scale for v in inertia))
            knuckles_touched += 1

    sim.reset()
    truck.reset()
    dt = float(sim.get_physics_dt())
    rate = 1.0 / dt

    names = list(truck.joint_names)
    wheel_ids = [names.index(n) for n in truck_rig.WHEEL_JOINTS]
    steer_ids = [names.index(n) for n in truck_rig.STEER_JOINTS]
    bed_id = names.index(truck_rig.BED_JOINT)
    bodies = list(truck.body_names)
    front_ids = [bodies.index(n) for n in ("wheel_fl", "wheel_fr")]
    rear_ids = [bodies.index(n) for n in ("wheel_rl", "wheel_rr")]
    zero_bed = torch.zeros((1, 1), device=truck.device, dtype=torch.float32)
    straight = torch.zeros((1, 2), device=truck.device, dtype=torch.float32)

    report: dict = {
        "label": args_cli.label,
        "driven_axle": args_cli.driven_axle,
        "legacy_contacts": bool(args_cli.legacy_contacts),
        "hull_vertex_limit": args_cli.hull_vertex_limit,
        "tyre_colliders_modified": tyres_touched,
        "knuckle_mass": args_cli.knuckle_mass if args_cli.knuckle_mass is not None else truck_rig.KNUCKLE_MASS_KG,
        "knuckles_modified": knuckles_touched,
        "bodies_modified": bodies_touched,
        "max_depenetration_velocity": args_cli.max_depenetration_velocity,
        "solver_position_iterations": args_cli.solver_position_iterations,
        "ground_friction": args_cli.ground_friction,
        "rest_offset": args_cli.rest_offset,
        "wheel_damping": args_cli.wheel_damping
        if args_cli.wheel_damping is not None
        else truck_rig.WHEEL_DRIVE_DAMPING,
        "wheel_armature": args_cli.wheel_armature if args_cli.wheel_armature is not None else truck_rig.WHEEL_ARMATURE,
        "physics_hz": rate,
        "runs": [],
    }

    def drive(seconds: float, speed_mps: float, record: bool):
        steps = max(int(round(float(seconds) / dt)), 1)
        target = torch.full((1, len(wheel_ids)), truck_rig.wheel_speed_for_ground_speed(speed_mps), device=truck.device)
        log = {k: [] for k in ("z", "vz", "roll_rate", "pitch_rate", "front_z", "rear_z", "wheel_vel", "speed")}
        for _ in range(steps):
            truck.set_joint_velocity_target(target, joint_ids=wheel_ids)
            truck.set_joint_position_target(straight, joint_ids=steer_ids)
            truck.set_joint_position_target(zero_bed, joint_ids=[bed_id])
            truck.write_data_to_sim()
            sim.step(render=False)
            truck.update(dt)
            if not record:
                continue
            log["z"].append(float(_tensor(truck.data.root_pos_w)[0, 2]))
            log["vz"].append(float(_tensor(truck.data.root_lin_vel_w)[0, 2]))
            ang = _tensor(truck.data.root_ang_vel_w)[0].detach().cpu().numpy()
            log["roll_rate"].append(float(ang[0]))
            log["pitch_rate"].append(float(ang[1]))
            body_z = _tensor(truck.data.body_pos_w)[0, :, 2].detach().cpu().numpy()
            log["front_z"].append(float(body_z[front_ids].mean()))
            log["rear_z"].append(float(body_z[rear_ids].mean()))
            log["wheel_vel"].append(float(np.mean(_tensor(truck.data.joint_vel)[0].detach().cpu().numpy()[wheel_ids])))
            log["speed"].append(float(np.linalg.norm(_tensor(truck.data.root_lin_vel_w)[0, :2].detach().cpu().numpy())))
        return {k: np.asarray(v) for k, v in log.items()}

    state = dump_physics_state()
    report["resolved_physics"] = state
    print("[vib] resolved physics state:", json.dumps(state, indent=2, default=str), flush=True)
    print(
        f"[vib] label={args_cli.label} hull_limit={args_cli.hull_vertex_limit} "
        f"damping={report['wheel_damping']:g} armature={report['wheel_armature']:g}",
        flush=True,
    )
    drive(args_cli.settle_s, 0.0, record=False)

    for speed in args_cli.speeds_mps:
        drive(args_cli.spinup_s, speed, record=False)
        log = drive(args_cli.measure_s, speed, record=True)
        vz_freq, vz_amp = dominant_frequency(log["vz"], rate)
        pitch_freq, pitch_amp = dominant_frequency(log["pitch_rate"], rate)
        front_freq, front_amp = dominant_frequency(log["front_z"], rate)
        rear_freq, rear_amp = dominant_frequency(log["rear_z"], rate)
        actual = float(np.mean(log["speed"]))
        # A faceted wheel bumps once per facet, so facets/rev = f * 2*pi*r / v.
        implied_facets = vz_freq * 2.0 * np.pi * truck_rig.WHEEL_RADIUS_M / max(actual, 1e-6)
        run = {
            "commanded_mps": float(speed),
            "actual_mps": round(actual, 3),
            "chassis_z_rms_mm": round(float(np.std(log["z"]) * 1000.0), 3),
            "chassis_vz_rms_mps": round(float(np.std(log["vz"])), 4),
            "chassis_vz_peak_hz": round(vz_freq, 2),
            "chassis_vz_peak_amp_mps": round(vz_amp, 4),
            "pitch_rate_rms_dps": round(float(np.degrees(np.std(log["pitch_rate"]))), 3),
            "pitch_peak_hz": round(pitch_freq, 2),
            "roll_rate_rms_dps": round(float(np.degrees(np.std(log["roll_rate"]))), 3),
            "front_wheel_z_rms_mm": round(float(np.std(log["front_z"]) * 1000.0), 3),
            "front_peak_hz": round(front_freq, 2),
            "front_peak_amp_mm": round(front_amp * 1000.0, 3),
            "rear_wheel_z_rms_mm": round(float(np.std(log["rear_z"]) * 1000.0), 3),
            "rear_peak_hz": round(rear_freq, 2),
            "rear_peak_amp_mm": round(rear_amp * 1000.0, 3),
            "implied_facets_per_rev": round(float(implied_facets), 1),
            "mean_wheel_penetration_mm": round(
                (truck_rig.WHEEL_RADIUS_M - float(np.mean(np.r_[log["front_z"], log["rear_z"]]))) * 1000.0, 2
            ),
        }
        report["runs"].append(run)
        print(f"[vib] {json.dumps(run)}", flush=True)

    # Frequency proportional to speed is the fingerprint of a faceted tyre.
    if len(report["runs"]) >= 2:
        speeds = np.array([r["actual_mps"] for r in report["runs"]])
        freqs = np.array([r["chassis_vz_peak_hz"] for r in report["runs"]])
        ratios = freqs / np.maximum(speeds, 1e-6)
        report["freq_per_speed_hz_per_mps"] = [round(float(v), 2) for v in ratios]
        spread = float(np.std(ratios) / max(np.mean(ratios), 1e-9))
        report["freq_scales_with_speed"] = bool(spread < 0.25)
        report["verdict"] = (
            "geometric: vibration frequency tracks speed, so the tyre collider is faceted"
            if spread < 0.25
            else "structural/numerical: vibration frequency is largely speed-independent"
        )
        print(f"[vib] Hz per m/s: {report['freq_per_speed_hz_per_mps']}  -> {report['verdict']}", flush=True)

    path = output_dir / f"vibration_{args_cli.label}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"[vib] wrote {path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
