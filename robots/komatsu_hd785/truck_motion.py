"""Kinematic haul-truck departure and visually correct wheel rolling.

The environment treats the truck as a parked, static obstacle while the
excavator is loading it.  Demonstration videos can then move that same truck
away after loading.  Wheel meshes in the source asset do not have useful
pivots, so this module builds per-wheel pivot/orient/inverse-pivot transforms
from the rendered bounds before animating them.

USD and Isaac imports stay inside runtime functions so pure helpers remain
testable without launching Kit.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from robots.mathscavator9000.constants import TRUCK_LADLE_BED_HI, TRUCK_LADLE_BED_LO


def departure_offset(distance_m: float, progress: float) -> float:
    """Accelerating departure distance for normalized ``progress``."""

    progress = min(max(float(progress), 0.0), 1.0)
    return float(distance_m) * progress * progress


def wheel_angle_degrees(distance_m: float, radius_m: float) -> float:
    """Wheel angle used by this asset for a signed travel distance."""

    return -math.degrees(float(distance_m) / max(float(radius_m), 1.0e-3))


def _tensor(value):
    return value.torch if hasattr(value, "torch") else value


def _truck_root(stage, env_id: int):
    root = stage.GetPrimAtPath(f"/World/envs/env_{int(env_id)}/HaulTruck")
    if not root or not root.IsValid():
        raise RuntimeError(f"HaulTruck prim is missing for environment {env_id}")
    return root


def rig_truck_wheels(stage, env_id: int = 0) -> tuple[list[dict], int]:
    """Add rolling transforms around bounds-derived wheel axle centers.

    Returns ``(rigged_mesh_pieces, physical_wheel_count)``.  A physical wheel
    is a cluster of the tire, hub, and trim meshes sharing the same axle.
    """

    from pxr import Gf, Usd, UsdGeom

    root = _truck_root(stage, env_id)
    for prim in [item for item in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if item.IsInstance()]:
        prim.SetInstanceable(False)

    time = Usd.TimeCode.Default()
    cache = UsdGeom.BBoxCache(time, ["default", "render"])
    tire_pieces: list[tuple] = []
    detail_pieces: list[tuple] = []
    for prim in Usd.PrimRange(root):
        if not re.fullmatch(r"Wheel(Detail)?\d+", prim.GetName()):
            continue
        try:
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            piece = (prim, (bounds.GetMin() + bounds.GetMax()) / 2.0)
            if re.fullmatch(r"Wheel[1-6]", prim.GetName()) and "/Wheels/" in str(prim.GetPath()):
                tire_pieces.append(piece)
            elif prim.GetName().startswith("WheelDetail"):
                detail_pieces.append(piece)
        except Exception:
            continue

    # Seed from the six rendered tire meshes. WheelDetail names also include a
    # spare/decorative cluster, which must not be treated as a rolling wheel.
    clusters: list[dict] = [
        {
            "x": float(center[0]),
            "y": float(center[1]),
            "radius": float(center[2]),
            "members": [(prim, center)],
        }
        for prim, center in tire_pieces
    ]
    for prim, center in detail_pieces:
        if not clusters:
            break
        cluster = min(
            clusters,
            key=lambda item: (float(center[0]) - item["x"]) ** 2 + (float(center[1]) - item["y"]) ** 2,
        )
        if abs(float(center[0]) - cluster["x"]) < 0.8 and abs(float(center[1]) - cluster["y"]) < 0.8:
            cluster["members"].append((prim, center))

    wheels: list[dict] = []
    physical_wheels = 0
    for cluster in clusters:
        radius = float(cluster["radius"])
        if not 0.4 < radius < 2.5:
            continue
        physical_wheels += 1
        axle_world = Gf.Vec3d(cluster["x"], cluster["y"], radius)
        for prim, _ in cluster["members"]:
            try:
                xform = UsdGeom.Xformable(prim)
                world_to_local = xform.ComputeLocalToWorldTransform(time).GetInverse()
                pivot = Gf.Vec3d(world_to_local.Transform(axle_world))
                axis = Gf.Vec3d(world_to_local.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0)).GetNormalized())
                pivot_op = xform.AddTranslateOp(opSuffix="spinPivot")
                orient_op = xform.AddOrientOp(opSuffix="spin")
                inverse_op = xform.AddTranslateOp(opSuffix="spinPivotInv")
                pivot_op.Set(pivot)
                orient_op.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                inverse_op.Set(-pivot)
                wheels.append({"op": orient_op, "axis": axis, "radius": radius})
            except Exception:
                continue
    return wheels, physical_wheels


def spin_truck_wheels(wheels: list[dict], distance_m: float) -> None:
    from pxr import Gf

    for wheel in wheels:
        rotation = Gf.Rotation(
            wheel["axis"],
            wheel_angle_degrees(distance_m, wheel["radius"]),
        ).GetQuat()
        wheel["op"].Set(Gf.Quatf(rotation.GetReal(), *(float(value) for value in rotation.GetImaginary())))


@dataclass
class DepartureState:
    offset_m: float = 0.0
    cargo_count: int = 0


class TruckDepartureController:
    """Move one loaded truck south while keeping its settled cargo aboard."""

    def __init__(self, raw_env, env_id: int = 0):
        import omni.usd
        import torch
        from pxr import UsdGeom

        self.raw_env = raw_env
        self._torch = torch
        self.env_id = int(env_id)
        self.stage = omni.usd.get_context().get_stage()
        root = _truck_root(self.stage, self.env_id)
        self._translate_op = next(
            (
                op
                for op in UsdGeom.Xformable(root).GetOrderedXformOps()
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
            ),
            None,
        )
        if self._translate_op is None or self._translate_op.Get() is None:
            raise RuntimeError("HaulTruck has no authored translate operation")
        self._park_position = self._translate_op.Get()
        self._vector_type = type(self._park_position)
        self.wheels, self.physical_wheel_count = rig_truck_wheels(self.stage, self.env_id)
        self._cargo_ids = self._torch.empty(0, device=raw_env.device, dtype=self._torch.long)
        self._cargo_park_poses = self._torch.empty((1, 0, 7), device=raw_env.device)
        self.state = DepartureState()

    def capture_cargo(self) -> int:
        positions = _tensor(self.raw_env._grains.data.body_link_pos_w)[self.env_id]
        origin = self.raw_env.scene.env_origins[self.env_id]
        local = positions - origin
        mask = (
            (local[:, 0] >= float(TRUCK_LADLE_BED_LO[0]) - 0.15)
            & (local[:, 0] <= float(TRUCK_LADLE_BED_HI[0]) + 0.15)
            & (local[:, 1] >= float(TRUCK_LADLE_BED_LO[1]) - 0.15)
            & (local[:, 1] <= float(TRUCK_LADLE_BED_HI[1]) + 0.15)
            & (local[:, 2] >= 1.8)
        )
        self._cargo_ids = mask.nonzero(as_tuple=False).squeeze(-1)
        self._cargo_park_poses = _tensor(self.raw_env._grains.data.body_link_pose_w)[
            self.env_id : self.env_id + 1, self._cargo_ids
        ].clone()
        self.state.cargo_count = int(self._cargo_ids.numel())
        return self.state.cargo_count

    def sync_cargo(self) -> None:
        """Restore the settled cargo pose relative to the kinematic truck.

        Static PhysX collision shapes cannot follow a post-start USD transform.
        The parked retention test is fully physical; after departure starts, the
        settled cargo is therefore transported as part of the kinematic truck.
        Reconstructing from the parked pose every frame prevents gravity drift.
        """

        if self._cargo_ids.numel() == 0:
            return
        grains = self.raw_env._grains
        poses = self._cargo_park_poses.clone()
        poses[0, :, 1] -= float(self.state.offset_m)
        velocities = self._torch.zeros((1, self._cargo_ids.numel(), 6), device=self.raw_env.device)
        env_ids = self._torch.as_tensor([self.env_id], device=self.raw_env.device, dtype=self._torch.long)
        grains.write_body_link_pose_to_sim_index(
            body_poses=poses,
            body_ids=self._cargo_ids,
            env_ids=env_ids,
        )
        grains.write_body_com_velocity_to_sim_index(
            body_velocities=velocities,
            body_ids=self._cargo_ids,
            env_ids=env_ids,
        )

    def move_to_progress(self, progress: float, distance_m: float) -> DepartureState:
        offset = departure_offset(distance_m, progress)
        park = self._park_position
        self._translate_op.Set(self._vector_type(park[0], park[1] - offset, park[2]))
        spin_truck_wheels(self.wheels, -offset)
        self.state.offset_m = offset
        self.sync_cargo()
        return self.state

    def max_cargo_pose_error_m(self) -> float:
        """Maximum translation error from the captured bed-relative cargo pose."""

        if self._cargo_ids.numel() == 0:
            return 0.0
        actual = _tensor(self.raw_env._grains.data.body_link_pos_w)[self.env_id, self._cargo_ids]
        expected = self._cargo_park_poses[0, :, :3].clone()
        expected[:, 1] -= float(self.state.offset_m)
        return float(self._torch.linalg.vector_norm(actual - expected, dim=1).max().item())
