"""Render the haul truck's collision geometry beside its visual geometry.

Two passes from one camera pose:

1. **visual** -- the truck as a camera sees it;
2. **collision** -- everything without a collider hidden, every collider tinted.
   Mesh colliders glow magenta; the analytic tyre cylinders, which are invisible
   in normal rendering, are unhidden in cyan.

Holes in the collision pass are geometry you can see and drive through.

One caveat the picture cannot show: PhysX *cooks* a mesh collider into a convex
approximation, so the magenta surface is the collision **source**, not the final
convex hull, which bulges further out in concave regions. Use
``tools/simulation/validate/komatsu_hd785/collision_fidelity.py`` to measure that part.

Run through Isaac Lab's Python::

    isaaclab.bat -p tools/simulation/validate/komatsu_hd785/collision_mask.py --headless
    isaaclab.bat -p tools/simulation/validate/komatsu_hd785/collision_mask.py --headless \
        --usd assets/komatsu_hd785/haul_truck_rigged_lb.usda --label loadbearing
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT = ROOT / "artifacts" / "truck_collision_mask"
sys.path.insert(0, str(ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--usd", type=str, default=None)
    parser.add_argument("--label", type=str, default="full")
    parser.add_argument("--width", type=int, default=1100)
    parser.add_argument("--height", type=int, default=760)
    parser.add_argument("--views", type=str, default="front_left,rear_right,top")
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
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from robots.komatsu_hd785 import truck_rig  # noqa: E402
from tools.common.recording import tensor_value as _tensor  # noqa: E402

TRUCK_PRIM = "/World/Truck"

# Eye and target per view, in the truck's own frame (forward is -Y, left is +X).
VIEWS = {
    "front_left": ((14.0, -16.0, 7.5), (0.0, -1.0, 2.6)),
    "rear_right": ((-13.0, 15.0, 8.0), (0.0, 0.5, 2.8)),
    "top": ((0.5, -0.5, 26.0), (0.0, 0.4, 2.0)),
}


def _tint(stage, path: str, colour, emissive) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    usd_path = Path(args_cli.usd).resolve() if args_cli.usd else truck_rig.RIGGED_TRUCK_USD
    print(f"[mask] asset: {usd_path}", flush=True)

    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, render_interval=1, device=args_cli.device))
    dome = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.85, 0.87, 0.9))
    dome.func("/World/Light", dome)
    key = sim_utils.DistantLightCfg(intensity=2200.0, angle=2.0)
    key.func("/World/Key", key, orientation=(0.86, 0.35, 0.30, 0.15))

    spawn = sim_utils.UsdFileCfg(usd_path=str(usd_path))
    spawn.func(TRUCK_PRIM, spawn, translation=(0.0, 0.0, 0.0))

    camera = Camera(
        CameraCfg(
            prim_path="/World/MaskCamera",
            update_period=0.0,
            width=int(args_cli.width),
            height=int(args_cli.height),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=26.0, focus_distance=25.0, horizontal_aperture=24.0, clipping_range=(0.1, 500.0)
            ),
        )
    )
    sim.reset()
    camera.reset()

    import omni.usd

    stage = omni.usd.get_context().get_stage()
    time = Usd.TimeCode.Default()
    root = stage.GetPrimAtPath(TRUCK_PRIM)

    meshes, cylinders, collider_paths = [], [], set()
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collider_paths.add(str(prim.GetPath()))
            if prim.IsA(UsdGeom.Cylinder):
                cylinders.append(prim)
        if prim.IsA(UsdGeom.Mesh):
            meshes.append(prim)
    visible_meshes = [p for p in meshes if UsdGeom.Imageable(p).ComputeVisibility(time) != UsdGeom.Tokens.invisible]
    mesh_colliders = [p for p in meshes if str(p.GetPath()) in collider_paths]
    print(
        f"[mask] {len(visible_meshes)} visible meshes | {len(mesh_colliders)} mesh colliders "
        f"| {len(cylinders)} analytic cylinders",
        flush=True,
    )

    def shoot(name: str) -> dict[str, np.ndarray]:
        frames = {}
        for view in [v.strip() for v in args_cli.views.split(",") if v.strip()]:
            eye, target = VIEWS[view]
            camera.set_world_poses_from_view(
                torch.tensor([eye], device=sim.device, dtype=torch.float32),
                torch.tensor([target], device=sim.device, dtype=torch.float32),
            )
            for _ in range(6):  # let the path tracer settle after any material change
                sim.render()
                camera.update(1.0 / 60.0, force_recompute=True)
            rgb = _tensor(camera.data.output["rgb"])[0].detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
            frames[view] = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2BGR)
            print(f"[mask] rendered {name}/{view}", flush=True)
        return frames

    visual_frames = shoot("visual")

    # --- switch the stage into "show me the collision" state ---------------
    magenta = _tint(stage, "/World/MaskLooks/MeshCollider", (0.95, 0.05, 0.55), (0.30, 0.0, 0.14))
    cyan = _tint(stage, "/World/MaskLooks/AnalyticCollider", (0.10, 0.85, 0.95), (0.02, 0.24, 0.28))
    for prim in visible_meshes:
        if str(prim.GetPath()) in collider_paths:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(magenta)
        else:
            UsdGeom.Imageable(prim).MakeInvisible()
    for prim in cylinders:
        UsdGeom.Imageable(prim).MakeVisible()
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(cyan)

    collision_frames = shoot("collision")

    # --- composite ---------------------------------------------------------
    def annotate(frame: np.ndarray, text: str) -> np.ndarray:
        out = frame.copy()
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (out.shape[1], 46), (12, 14, 18), -1)
        cv2.addWeighted(overlay, 0.72, out, 0.28, 0.0, out)
        cv2.putText(out, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
        return out

    for view in visual_frames:
        cv2.imwrite(str(output_dir / f"{args_cli.label}_{view}_visual.png"), visual_frames[view])
        cv2.imwrite(str(output_dir / f"{args_cli.label}_{view}_collision.png"), collision_frames[view])
        pair = np.hstack(
            [
                annotate(visual_frames[view], f"VISUAL  ({view})"),
                annotate(
                    collision_frames[view], f"COLLISION  ({len(mesh_colliders)} mesh + {len(cylinders)} cylinders)"
                ),
            ]
        )
        cv2.imwrite(str(output_dir / f"{args_cli.label}_{view}_compare.png"), pair)
    print(f"[mask] wrote {output_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
