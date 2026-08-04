"""Offline checks that the truck's collision geometry tracks its visual geometry.

These run on ``usd-core`` alone -- no Isaac, no GPU -- and cover the parts of the
question that can be answered exactly from the asset:

* **coverage**: is there collision behind every visible mesh at all?
* **tyre fidelity**: the tyre colliders are analytic cylinders, so they can be
  compared against the tyre meshes to sub-millimetre precision.
* **enclosure**: does each link's collision cover that link's visual extent?

What they deliberately do *not* claim is that the mesh colliders match the visual
surface everywhere. They cannot: PhysX cooks them to convex approximations, which
fill concavities. ``tools/simulation/validate/komatsu_hd785/collision_fidelity.py`` measures that
residual in the simulator by throwing balls at the truck.
"""

from __future__ import annotations

import unittest

import numpy as np
import pytest

from robots.komatsu_hd785 import truck_rig  # noqa: E402

pytestmark = pytest.mark.usd

try:
    from pxr import Usd, UsdGeom, UsdPhysics

    _PXR_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PXR_AVAILABLE = False

# The tyre mesh is a 180-gon; a cylinder of the measured radius may differ from it
# by up to about one facet's sagitta plus the tread relief.
TYRE_RADIUS_TOLERANCE_M = 0.005
TYRE_WIDTH_TOLERANCE_M = 0.005
TYRE_AXIS_TOLERANCE_DEG = 0.5


class ColliderFinalisationTests(unittest.TestCase):
    """The re-cooking step cannot be baked into the asset, so pin its contract.

    ``PhysxSDFMeshCollisionAPI`` is not available to the offline builder, so the
    dump body only becomes a true open container once
    :func:`robots.komatsu_hd785.truck_rig.finalize_colliders` runs at spawn time. These
    checks cover the argument contract; the geometric result is measured by
    ``tools/simulation/validate/komatsu_hd785/collision_fidelity.py --bed-collider final``.
    """

    def test_defaults_put_the_bed_on_sdf(self):
        import inspect

        signature = inspect.signature(truck_rig.finalize_colliders)
        self.assertEqual(signature.parameters["bed"].default, "sdf")
        self.assertEqual(signature.parameters["chassis"].default, "tuned")

    def test_invalid_modes_are_rejected_before_touching_the_stage(self):
        for bed, chassis in (("hull", "tuned"), ("sdf", "convex"), ("", "")):
            with self.assertRaises(ValueError):
                truck_rig.finalize_colliders("/World/Truck", bed=bed, chassis=chassis)

    def test_decomposition_tuning_enables_shrink_wrap(self):
        """Without shrink_wrap the hulls stand off the surface by ~0.25 m."""

        self.assertTrue(truck_rig.DECOMPOSITION_SHRINK_WRAP)
        self.assertGreaterEqual(truck_rig.DECOMPOSITION_MAX_HULLS, 32)
        self.assertGreaterEqual(truck_rig.SDF_RESOLUTION, 128)


@unittest.skipUnless(_PXR_AVAILABLE, "usd-core (pxr) is required")
class TruckCollisionFidelityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asset = truck_rig.RIGGED_TRUCK_USD
        if not cls.asset.exists():
            raise unittest.SkipTest(
                f"{cls.asset} is missing; run python -m tools.assets.author.build_komatsu_hd785_rig --publish"
            )
        cls.stage = Usd.Stage.Open(str(cls.asset))
        cls.time = Usd.TimeCode.Default()

    # -- helpers ----------------------------------------------------------
    def _world_points(self, prim) -> np.ndarray:
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(self.time), dtype=np.float64).reshape(
            4, 4
        )
        return (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]

    def _visible_meshes(self):
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(f"/{truck_rig.RIGGED_TRUCK_ROOT_PRIM}")):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility(self.time) == UsdGeom.Tokens.invisible:
                continue
            yield prim

    def _cylinders(self):
        """Analytic tyre colliders as (centre, axis, radius, half_width) in world space."""

        out = []
        for prim in self.stage.Traverse():
            if not prim.IsA(UsdGeom.Cylinder):
                continue
            cylinder = UsdGeom.Cylinder(prim)
            matrix = np.asarray(
                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(self.time), dtype=np.float64
            ).reshape(4, 4)
            centre = (np.array([0.0, 0.0, 0.0, 1.0]) @ matrix)[:3]
            axis_index = {"X": 0, "Y": 1, "Z": 2}[cylinder.GetAxisAttr().Get()]
            basis = np.zeros(4)
            basis[axis_index] = 1.0
            axis = (basis @ matrix)[:3]
            axis = axis / np.linalg.norm(axis)
            out.append(
                (centre, axis, float(cylinder.GetRadiusAttr().Get()), 0.5 * float(cylinder.GetHeightAttr().Get()), prim)
            )
        return out

    # -- coverage ---------------------------------------------------------
    def test_every_visible_mesh_has_collision_behind_it(self):
        """Nothing may render without collision: that is the whole requirement."""

        mesh_colliders = {
            str(p.GetPath()) for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh)
        }
        cylinders = self._cylinders()
        uncovered = []
        for prim in self._visible_meshes():
            path = str(prim.GetPath())
            if path in mesh_colliders:
                continue
            points = self._world_points(prim)
            # Otherwise every one of its points must sit inside a tyre cylinder.
            inside = np.zeros(len(points), dtype=bool)
            for centre, axis, radius, half, _ in cylinders:
                delta = points - centre
                along = delta @ axis
                radial = np.linalg.norm(delta - np.outer(along, axis), axis=1)
                inside |= (radial <= radius + 0.02) & (np.abs(along) <= half + 0.02)
            if not inside.all():
                uncovered.append((path.replace(f"/{truck_rig.RIGGED_TRUCK_ROOT_PRIM}/", ""), float(inside.mean())))
        self.assertEqual(
            uncovered,
            [],
            "visible geometry with no collision behind it (path, fraction covered): "
            + ", ".join(f"{p} {f:.2f}" for p, f in uncovered[:12]),
        )

    def test_collider_count_matches_full_coverage(self):
        colliders = [p for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
        cylinders = [p for p in colliders if p.IsA(UsdGeom.Cylinder)]
        meshes = [p for p in colliders if p.IsA(UsdGeom.Mesh)]
        self.assertEqual(len(cylinders), 6, "one analytic collider per tyre")
        # Every visible mesh except the six tyres and their trim is a mesh collider.
        self.assertGreater(len(meshes), 50, "full collision coverage expected; got a load-bearing subset")
        self.assertEqual(len(colliders), len(cylinders) + len(meshes))

    def test_mesh_colliders_use_an_approximation_valid_for_a_dynamic_body(self):
        """PhysX silently falls back to a convex hull for anything else."""

        allowed = {"convexDecomposition", "convexHull", "boundingCube", "boundingSphere", "sdf"}
        for prim in self.stage.Traverse():
            if not (prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh)):
                continue
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            self.assertIn(approximation, allowed, f"{prim.GetPath()} uses {approximation!r}")

    # -- tyre fidelity ----------------------------------------------------
    def test_tyre_cylinders_match_the_tyre_meshes(self):
        """The one part of the collision shell that *is* exact, so hold it exact."""

        cylinders = self._cylinders()
        self.assertEqual(len(cylinders), 6)
        matched = 0
        for prim in self._visible_meshes():
            path = str(prim.GetPath())
            if "/tyres/" not in path:
                continue
            points = self._world_points(prim)
            centre_mesh = points.mean(axis=0)
            # Nearest cylinder by axis distance, which is unambiguous here.
            centre, axis, radius, half, cyl_prim = min(
                cylinders, key=lambda c: float(np.linalg.norm(c[0] - centre_mesh))
            )
            delta = points - centre
            along = delta @ axis
            radial = np.linalg.norm(delta - np.outer(along, axis), axis=1)

            self.assertAlmostEqual(
                float(radial.max()),
                radius,
                delta=TYRE_RADIUS_TOLERANCE_M,
                msg=f"{cyl_prim.GetName()} radius vs tyre tread radius",
            )
            self.assertAlmostEqual(
                float(np.abs(along).max()),
                half,
                delta=TYRE_WIDTH_TOLERANCE_M,
                msg=f"{cyl_prim.GetName()} half-width vs tyre half-width",
            )
            # The cylinder must not sit inside the tread, or the truck sinks.
            self.assertGreaterEqual(radius, float(radial.max()) - TYRE_RADIUS_TOLERANCE_M)

            # Axle direction fitted from the mesh: a tyre is thin along its axle.
            centred = points - points.mean(axis=0)
            _, vectors = np.linalg.eigh(np.cov(centred.T))
            fitted = vectors[:, 0]
            angle = np.degrees(np.arccos(abs(float(np.clip(fitted @ axis, -1.0, 1.0)))))
            self.assertLess(angle, TYRE_AXIS_TOLERANCE_DEG, f"{cyl_prim.GetName()} axis vs fitted axle")
            matched += 1
        self.assertEqual(matched, 6, "expected to check all six tyres")

    def test_tyre_collider_radius_equals_the_rolling_radius(self):
        for centre, _, radius, _, prim in self._cylinders():
            self.assertAlmostEqual(
                radius, truck_rig.WHEEL_RADIUS_M, delta=TYRE_RADIUS_TOLERANCE_M, msg=str(prim.GetPath())
            )
            # Sitting on the ground, the wheel centre is one radius up.
            self.assertAlmostEqual(float(centre[2]), radius, delta=0.01)

    # -- enclosure --------------------------------------------------------
    def test_each_link_collision_covers_its_visual_extent(self):
        """Collision may bulge outwards, but it must not fall short of the visual."""

        for link in truck_rig.LINK_NAMES:
            link_prim = next(
                (p for p in self.stage.Traverse() if p.GetName() == link and p.HasAPI(UsdPhysics.RigidBodyAPI)),
                None,
            )
            self.assertIsNotNone(link_prim, link)
            visual = np.array([[np.inf] * 3, [-np.inf] * 3])
            collision = np.array([[np.inf] * 3, [-np.inf] * 3])
            for prim in Usd.PrimRange(link_prim):
                if (
                    prim.IsA(UsdGeom.Mesh)
                    and UsdGeom.Imageable(prim).ComputeVisibility(self.time) != UsdGeom.Tokens.invisible
                ):
                    points = self._world_points(prim)
                    visual[0] = np.minimum(visual[0], points.min(axis=0))
                    visual[1] = np.maximum(visual[1], points.max(axis=0))
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if prim.IsA(UsdGeom.Cylinder):
                    # Invisible, so the bbox cache will not report it; derive the
                    # extent of the cylinder analytically instead.
                    for centre, axis, radius, half, cyl in self._cylinders():
                        if cyl.GetPath() == prim.GetPath():
                            extent = np.abs(axis) * half + radius * np.sqrt(np.maximum(1.0 - axis**2, 0.0))
                            collision[0] = np.minimum(collision[0], centre - extent)
                            collision[1] = np.maximum(collision[1], centre + extent)
                elif prim.IsA(UsdGeom.Mesh):
                    points = self._world_points(prim)
                    collision[0] = np.minimum(collision[0], points.min(axis=0))
                    collision[1] = np.maximum(collision[1], points.max(axis=0))
            if not np.isfinite(visual).all():
                continue  # knuckles carry no geometry at all
            self.assertTrue(np.isfinite(collision).all(), f"{link} has visual geometry but no collision")
            shortfall = np.maximum(collision[0] - visual[0], 0.0).max(), np.maximum(visual[1] - collision[1], 0.0).max()
            self.assertLess(max(shortfall), 0.05, f"{link} collision falls short of its visual extent by {shortfall} m")


if __name__ == "__main__":
    unittest.main()
