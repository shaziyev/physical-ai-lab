"""Compare the haul truck's collision geometry against its visual geometry.

Tennis-ball-sized spheres are thrown at the truck from all six axis directions on
a regular grid, and where each one stops is compared against where the *visual*
mesh surface actually is:

* the **collision** depth along each line comes from the ball: it is thrown inward
  at a steady speed, and the depth at which it first decelerates is the collision
  surface it struck;
* the **visual** depth along the same line comes from a software z-buffer over the
  USD triangles, computed offline and exactly.

The signed difference is the discrepancy at that point:

    ball stops short of the visual surface -> collision protrudes past what is drawn
    ball travels past the visual surface   -> MISSING collision: geometry you can
                                              see and drive straight through
    ball never decelerates                -> nothing there to hit at all

Gravity is zeroed and every truck joint is pinned at zero, so the balls fly
straight and visual and collision geometry are compared in the same pose. PhysX
scene-query raycasts would be more precise, but they return no hits against an
Isaac Lab articulation on this build (on GPU *and* CPU), so the balls are the
measurement rather than a demonstration.

Run through Isaac Lab's Python::

    isaaclab.bat -p tools/simulation/validate/komatsu_hd785/collision_fidelity.py --headless
    isaaclab.bat -p tools/simulation/validate/komatsu_hd785/collision_fidelity.py --headless \
        --usd assets/komatsu_hd785/haul_truck_rigged_lb.usda --label loadbearing

Artifacts land in ``artifacts/truck_collision_fidelity/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "truck_collision_fidelity"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--grid", type=int, default=24, help="Balls per axis, per direction.")
    parser.add_argument(
        "--tolerance-m",
        "--tolerance_m",
        dest="tolerance_m",
        type=float,
        default=0.08,
        help="Allowed |visual - collision| depth error.",
    )
    parser.add_argument("--usd", type=str, default=None, help="Override the rigged-truck USD under test.")
    parser.add_argument(
        "--ball-radius-m", "--ball_radius_m", dest="ball_radius_m", type=float, default=0.0335, help="Tennis ball."
    )
    parser.add_argument("--ball-speed-mps", "--ball_speed_mps", dest="ball_speed_mps", type=float, default=2.0)
    parser.add_argument(
        "--bed-collider",
        "--bed_collider",
        dest="bed_collider",
        type=str,
        default="asis",
        choices=["asis", "sdf", "tuned", "final"],
        help="Re-cook the dump body collider after spawn: SDF, or a tighter convex decomposition.",
    )
    parser.add_argument("--sdf", action="store_true", help="Switch ALL mesh colliders to PhysX SDF after spawn.")
    parser.add_argument("--sdf-resolution", "--sdf_resolution", dest="sdf_resolution", type=int, default=256)
    parser.add_argument(
        "--directions",
        type=str,
        default="+x,-x,+y,-y,+z,-z",
        help="Subset of probe directions, e.g. '-z' for top-down only.",
    )
    parser.add_argument("--label", type=str, default="full")
    AppLauncher.add_app_launcher_args(parser)
    return parser


args_cli = _build_parser().parse_args()
args_cli.enable_cameras = False
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import (  # noqa: E402
    Articulation,
    RigidObjectCfg,
    RigidObjectCollection,
    RigidObjectCollectionCfg,
)
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

from robots.komatsu_hd785 import truck_rig  # noqa: E402
from tools.common.recording import tensor_value as _tensor  # noqa: E402

TRUCK_PRIM = "/World/Truck"
AXIS_NAMES = ("x", "y", "z")
NO_HIT = np.inf


def visual_triangles(stage, root_path: str) -> tuple[np.ndarray, list[str]]:
    """World-space triangles of every *visible* mesh under ``root_path``.

    Invisible prims are skipped: the tyre collision cylinders are invisible, and
    including them would be comparing collision against itself.
    """

    time = Usd.TimeCode.Default()
    tris: list[np.ndarray] = []
    owners: list[str] = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility(time) == UsdGeom.Tokens.invisible:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time), dtype=np.float64).reshape(4, 4)
        world = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        offset = 0
        faces: list[tuple[int, int, int]] = []
        for count in counts:
            fan = indices[offset : offset + count]
            offset += count
            for k in range(1, count - 1):
                faces.append((fan[0], fan[k], fan[k + 1]))
        if not faces:
            continue
        tris.append(world[np.asarray(faces, dtype=np.int64)])
        owners.extend([str(prim.GetPath())] * len(faces))
    return np.concatenate(tris, axis=0), owners


def depth_buffer(triangles: np.ndarray, axis: int, sign: int, lo, hi, grid: int, start: float):
    """Software z-buffer: depth to the nearest visual surface along ``sign * axis``.

    Returns the depth grid measured from ``start``, the index of the triangle hit
    (-1 where nothing was hit), and the two sample-axis coordinate vectors.
    """

    u_axis, v_axis = [a for a in (0, 1, 2) if a != axis]
    us = np.linspace(lo[u_axis], hi[u_axis], grid)
    vs = np.linspace(lo[v_axis], hi[v_axis], grid)
    du = (us[-1] - us[0]) / max(grid - 1, 1)
    dv = (vs[-1] - vs[0]) / max(grid - 1, 1)
    depth = np.full((grid, grid), NO_HIT)
    hit_tri = np.full((grid, grid), -1, dtype=np.int64)

    pu, pv, pa = triangles[:, :, u_axis], triangles[:, :, v_axis], triangles[:, :, axis]
    min_u, max_u = pu.min(axis=1), pu.max(axis=1)
    min_v, max_v = pv.min(axis=1), pv.max(axis=1)
    keep = (max_u >= us[0]) & (min_u <= us[-1]) & (max_v >= vs[0]) & (min_v <= vs[-1])

    for index in np.nonzero(keep)[0]:
        a_u, b_u, c_u = pu[index]
        a_v, b_v, c_v = pv[index]
        area = (b_u - a_u) * (c_v - a_v) - (c_u - a_u) * (b_v - a_v)
        if abs(area) < 1e-14:
            continue  # edge-on to this direction; a neighbouring triangle covers it
        i0 = max(int(np.floor((min_u[index] - us[0]) / du)), 0)
        i1 = min(int(np.ceil((max_u[index] - us[0]) / du)), grid - 1)
        j0 = max(int(np.floor((min_v[index] - vs[0]) / dv)), 0)
        j1 = min(int(np.ceil((max_v[index] - vs[0]) / dv)), grid - 1)
        if i1 < i0 or j1 < j0:
            continue
        gu, gv = np.meshgrid(us[i0 : i1 + 1], vs[j0 : j1 + 1], indexing="ij")
        w0 = ((b_u - gu) * (c_v - gv) - (c_u - gu) * (b_v - gv)) / area
        w1 = ((c_u - gu) * (a_v - gv) - (a_u - gu) * (c_v - gv)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        along = (w0 * pa[index, 0] + w1 * pa[index, 1] + w2 * pa[index, 2] - start) * sign
        valid = inside & (along >= 0.0)
        if not valid.any():
            continue
        block_depth = depth[i0 : i1 + 1, j0 : j1 + 1]
        block_tri = hit_tri[i0 : i1 + 1, j0 : j1 + 1]
        better = valid & (along < block_depth)
        block_depth[better] = along[better]
        block_tri[better] = index
    return depth, hit_tri, us, vs


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args_cli.usd is not None:
        truck_rig.RIGGED_TRUCK_USD = Path(args_cli.usd).resolve()
    print(f"[fidelity] asset under test: {truck_rig.RIGGED_TRUCK_USD}", flush=True)

    grid = int(args_cli.grid)
    radius = float(args_cli.ball_radius_m)
    speed = float(args_cli.ball_speed_mps)
    tolerance = float(args_cli.tolerance_m)
    dt = 1.0 / 120.0
    count = grid * grid

    sim = SimulationContext(SimulationCfg(dt=dt, render_interval=1000, device=args_cli.device, gravity=(0.0, 0.0, 0.0)))
    light = sim_utils.DomeLightCfg(intensity=2000.0)
    light.func("/World/Light", light)

    truck = Articulation(truck_rig.articulation_cfg(TRUCK_PRIM, (0.0, 0.0, 0.0)))
    ball_cfg = sim_utils.SphereCfg(
        radius=radius,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.058),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.004, rest_offset=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.9, restitution=0.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.95, 0.2)),
    )
    balls = RigidObjectCollection(
        RigidObjectCollectionCfg(
            rigid_objects={
                f"ball_{i}": RigidObjectCfg(prim_path=f"/World/balls/ball_{i}", spawn=ball_cfg) for i in range(count)
            }
        )
    )

    if args_cli.sdf:
        truck_rig.apply_sdf_mesh_colliders(TRUCK_PRIM, args_cli.sdf_resolution)
        print(f"[fidelity] applied SDF to all mesh colliders, resolution {args_cli.sdf_resolution}", flush=True)
    bed_path = truck_rig.bed_collider_path(TRUCK_PRIM)
    if args_cli.bed_collider == "sdf":
        touched = truck_rig.apply_sdf_mesh_colliders(bed_path, args_cli.sdf_resolution)
        print(f"[fidelity] bed -> SDF (resolution {args_cli.sdf_resolution}) on {touched}", flush=True)
    elif args_cli.bed_collider == "tuned":
        touched = truck_rig.tune_convex_decomposition(bed_path)
        print(f"[fidelity] bed -> tighter convex decomposition on {touched}", flush=True)
    elif args_cli.bed_collider == "final":
        touched = truck_rig.finalize_colliders(TRUCK_PRIM)
        print(f"[fidelity] finalize_colliders: bed={len(touched['bed'])} chassis={len(touched['chassis'])}", flush=True)

    # Read back what actually landed on the bed collider: setting the token
    # without the PhysX schema, or the schema without the token, both silently
    # leave the old cooking in place.
    import omni.usd as _omni_usd

    _stage = _omni_usd.get_context().get_stage()
    for _prim in Usd.PrimRange(_stage.GetPrimAtPath(bed_path)):
        if _prim.HasAPI(UsdPhysics.CollisionAPI) and _prim.IsA(UsdGeom.Mesh):
            _token = UsdPhysics.MeshCollisionAPI(_prim).GetApproximationAttr().Get()
            _schemas = [s for s in _prim.GetAppliedSchemas() if "Physx" in s or "Physics" in s]
            print(f"[fidelity] bed collider approximation={_token!r} schemas={_schemas}", flush=True)

    sim.reset()
    truck.reset()
    zero_pos = torch.zeros((1, truck.num_joints), device=truck.device)
    truck.write_joint_state_to_sim(zero_pos, zero_pos.clone())
    for _ in range(4):
        truck.set_joint_position_target(zero_pos)
        truck.write_data_to_sim()
        sim.step(render=False)
        truck.update(dt)
    truck.write_joint_state_to_sim(zero_pos, zero_pos.clone())

    import omni.usd

    stage = omni.usd.get_context().get_stage()
    triangles, owners = visual_triangles(stage, TRUCK_PRIM)
    colliders = [
        p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI) and str(p.GetPath()).startswith(TRUCK_PRIM)
    ]
    lo = triangles.reshape(-1, 3).min(axis=0) - 0.6
    hi = triangles.reshape(-1, 3).max(axis=0) + 0.6
    print(f"[fidelity] {len(triangles)} visual triangles, {len(colliders)} colliders", flush=True)
    print(f"[fidelity] probe volume min={np.round(lo, 2)} max={np.round(hi, 2)}", flush=True)

    report: dict = {
        "asset": str(truck_rig.RIGGED_TRUCK_USD).replace("\\", "/"),
        "label": args_cli.label,
        "balls_per_direction": count,
        "ball_radius_m": radius,
        "ball_speed_mps": speed,
        "tolerance_m": tolerance,
        "visual_triangles": int(len(triangles)),
        "collider_count": len(colliders),
        "sdf": bool(args_cli.sdf),
        "bed_collider": args_cli.bed_collider,
        "directions": {},
    }
    heat: dict = {}
    totals = {"both": 0, "missing": 0, "phantom": 0, "within_tol": 0}
    all_dev: list[np.ndarray] = []
    missing_by_group: dict[str, int] = {}

    wanted = {d.strip() for d in args_cli.directions.split(",") if d.strip()}
    for axis in (0, 1, 2):
        for sign in (+1, -1):
            if f"{'+' if sign > 0 else '-'}{AXIS_NAMES[axis]}" not in wanted:
                continue
            u_axis, v_axis = [a for a in (0, 1, 2) if a != axis]
            start = float(lo[axis] if sign > 0 else hi[axis])
            span = float(hi[axis] - lo[axis])
            vis_depth, vis_tri, us, vs = depth_buffer(triangles, axis, sign, lo, hi, grid, start)

            gu, gv = np.meshgrid(us, vs, indexing="ij")
            poses = torch.zeros((1, count, 7), device=balls.device)
            poses[0, :, axis] = start
            poses[0, :, u_axis] = torch.as_tensor(gu.reshape(-1), device=balls.device, dtype=torch.float32)
            poses[0, :, v_axis] = torch.as_tensor(gv.reshape(-1), device=balls.device, dtype=torch.float32)
            poses[0, :, 3] = 1.0
            velocity = torch.zeros((1, count, 6), device=balls.device)
            velocity[0, :, axis] = sign * speed
            balls.write_object_link_pose_to_sim(poses)
            balls.write_object_com_velocity_to_sim(velocity)

            stopped_at = np.full(count, np.nan)
            steps = int(round((span / speed) / dt)) + 20
            for _ in range(steps):
                truck.set_joint_position_target(zero_pos)
                truck.write_data_to_sim()
                sim.step(render=False)
                truck.update(dt)
                balls.update(dt)
                pos = _tensor(balls.data.object_link_pos_w)[0].detach().cpu().numpy()
                vel = _tensor(balls.data.object_com_vel_w)[0].detach().cpu().numpy()
                along = (pos[:, axis] - start) * sign
                # Losing most of the inward speed means it hit something; the
                # contact is at the leading surface of the ball.
                hit = np.isnan(stopped_at) & (vel[:, axis] * sign < 0.35 * speed) & (along > 0.0)
                stopped_at[hit] = along[hit] + radius
                # Hold the launch speed for balls still in free flight, so
                # contact-free travel stays exactly linear.
                free = np.isnan(stopped_at)
                if free.any():
                    current = _tensor(balls.data.object_com_vel_w).clone()
                    index = torch.as_tensor(np.nonzero(free)[0], device=balls.device, dtype=torch.long)
                    current[0, index, :] = 0.0
                    current[0, index, axis] = sign * speed
                    balls.write_object_com_velocity_to_sim(current)

            ball_depth = stopped_at.reshape(grid, grid)
            both = np.isfinite(vis_depth) & np.isfinite(ball_depth)
            missing = np.isfinite(vis_depth) & ~np.isfinite(ball_depth)
            phantom = ~np.isfinite(vis_depth) & np.isfinite(ball_depth)
            delta = np.where(both, ball_depth - vis_depth, np.nan)
            finite = delta[both]

            totals["both"] += int(both.sum())
            totals["missing"] += int(missing.sum())
            totals["phantom"] += int(phantom.sum())
            totals["within_tol"] += int((np.abs(finite) <= tolerance).sum())
            if finite.size:
                all_dev.append(finite)

            for index in np.unique(vis_tri[missing]):
                if index >= 0:
                    parts = owners[int(index)].replace(f"{TRUCK_PRIM}/", "").split("/")
                    name = parts[7] if "Komatsu_hd785_7" in parts else parts[-3]
                    missing_by_group[name] = missing_by_group.get(name, 0) + 1

            name = f"{'+' if sign > 0 else '-'}{AXIS_NAMES[axis]}"
            report["directions"][name] = {
                "visual_hits": int(np.isfinite(vis_depth).sum()),
                "collision_hits": int(np.isfinite(ball_depth).sum()),
                "both": int(both.sum()),
                "missing_collision": int(missing.sum()),
                "phantom_collision": int(phantom.sum()),
                "median_dev_mm": round(float(np.median(finite) * 1000.0), 1) if finite.size else None,
                "p95_abs_dev_mm": (
                    round(float(np.percentile(np.abs(finite), 95) * 1000.0), 1) if finite.size else None
                ),
            }
            heat[name] = (vis_depth, ball_depth, delta)
            print(f"[fidelity] {name}: {json.dumps(report['directions'][name])}", flush=True)

    dev = np.concatenate(all_dev) if all_dev else np.zeros(0)
    probed = totals["both"] + totals["missing"] + totals["phantom"]
    report["summary"] = {
        "lines_hitting_anything": probed,
        "lines_hitting_both": totals["both"],
        "lines_missing_collision": totals["missing"],
        "lines_phantom_collision": totals["phantom"],
        "fraction_missing_collision": round(totals["missing"] / max(probed, 1), 4),
        "fraction_phantom_collision": round(totals["phantom"] / max(probed, 1), 4),
        "fraction_within_tolerance": round(totals["within_tol"] / max(totals["both"], 1), 4),
        "median_dev_mm": round(float(np.median(dev) * 1000.0), 1) if dev.size else None,
        "p95_abs_dev_mm": round(float(np.percentile(np.abs(dev), 95) * 1000.0), 1) if dev.size else None,
        "max_abs_dev_mm": round(float(np.max(np.abs(dev)) * 1000.0), 1) if dev.size else None,
    }
    report["missing_collision_by_visual_group"] = dict(sorted(missing_by_group.items(), key=lambda kv: -kv[1])[:20])

    try:
        import cv2

        def colourise(values):
            mask = np.isfinite(values)
            out = np.zeros(values.shape, dtype=np.uint8)
            if mask.any():
                inner = values[mask]
                span = max(float(np.ptp(inner)), 1e-9)
                out[mask] = np.clip((inner - inner.min()) / span * 255.0, 0, 255).astype(np.uint8)
            return cv2.applyColorMap(out, cv2.COLORMAP_TURBO)

        for name, (vis, ball, delta) in heat.items():
            diff = np.zeros((*delta.shape, 3), dtype=np.uint8)
            diff[np.isfinite(delta) & (np.abs(delta) <= tolerance)] = (60, 170, 60)
            diff[np.isfinite(delta) & (np.abs(delta) > tolerance)] = (40, 190, 240)
            diff[np.isfinite(vis) & ~np.isfinite(ball)] = (60, 60, 235)
            diff[~np.isfinite(vis) & np.isfinite(ball)] = (235, 60, 200)
            panel = np.hstack([colourise(vis), colourise(ball), diff])
            panel = cv2.resize(panel, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
            cv2.putText(
                panel,
                f"{name}: visual | ball | green=match  blue=MISSING  magenta=phantom  cyan=off",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tag = name.replace("+", "p").replace("-", "m")
            cv2.imwrite(str(output_dir / f"probe_{args_cli.label}_{tag}.png"), panel)
    except Exception as exc:  # pragma: no cover - visualisation is a convenience
        print(f"[fidelity] heatmap export skipped: {exc}", flush=True)

    # Raw depth grids, so a deviation figure can be drawn on a shared scale later.
    np.savez(
        output_dir / f"depths_{args_cli.label}.npz",
        **{f"{k}_{n}": v for k, (a, b, d) in heat.items() for n, v in (("visual", a), ("ball", b), ("delta", d))},
    )

    path = output_dir / f"fidelity_{args_cli.label}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"[fidelity] missing by group: {json.dumps(report['missing_collision_by_visual_group'])}", flush=True)
    print(f"[fidelity] wrote {path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
