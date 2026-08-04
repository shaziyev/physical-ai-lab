"""Structural and kinematic checks for the articulated haul-truck asset.

Runs offline against the USD with ``pxr`` only -- no Isaac, no GPU.  The suite
covers three things:

1. the generated asset is a valid, non-degenerate PhysX articulation whose
   geometry sits exactly where the original visual asset puts it;
2. the constants in :mod:`robots.komatsu_hd785.truck_rig` still agree with the asset;
3. the original ``haul_truck_kinematic.usd`` was left untouched by the rig work.
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import pytest

from data_pipeline.mathscavator9000.dataset_paths import PROJECT_ROOT
from robots.komatsu_hd785 import (
    rig_builder,  # noqa: E402
    truck_rig,  # noqa: E402
)
from robots.mathscavator9000.constants import KINEMATIC_TRUCK_USD  # noqa: E402

ROOT = PROJECT_ROOT
pytestmark = pytest.mark.usd


try:
    from pxr import Usd, UsdGeom, UsdPhysics

    _PXR_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without usd-core
    _PXR_AVAILABLE = False


@unittest.skipUnless(_PXR_AVAILABLE, "usd-core (pxr) is required")
class TruckRigAssetTests(unittest.TestCase):
    """Checks against the generated USD."""

    @classmethod
    def setUpClass(cls):
        cls.builder = rig_builder
        cls.asset = truck_rig.RIGGED_TRUCK_USD
        if not cls.asset.exists():
            raise unittest.SkipTest(
                f"{cls.asset} is missing; run python -m tools.assets.author.build_komatsu_hd785_rig --publish"
            )
        cls.stage = Usd.Stage.Open(str(cls.asset))
        cls.root = cls.stage.GetPrimAtPath(f"/{truck_rig.RIGGED_TRUCK_ROOT_PRIM}")

    def test_builder_verification_passes(self):
        """Reuse the builder's own structural + geometric parity checks."""

        report = self.builder.verify(self.asset)
        self.assertEqual(report["rigid_bodies"], len(truck_rig.LINK_NAMES))
        self.assertEqual(report["joints"], len(truck_rig.JOINT_NAMES))
        self.assertEqual(report["meshes"], 164)
        self.assertLess(report["max_world_placement_error_m"], 1.0e-6)
        self.assertAlmostEqual(report["total_mass_kg"], truck_rig.TOTAL_MASS_KG, places=1)

    def test_default_prim_is_the_articulation_root(self):
        self.assertEqual(self.stage.GetDefaultPrim(), self.root)
        self.assertTrue(self.root.HasAPI(UsdPhysics.ArticulationRootAPI))

    def test_links_and_joints_are_named_as_the_helper_module_expects(self):
        bodies = {p.GetName() for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        joints = {p.GetName() for p in self.stage.Traverse() if p.IsA(UsdPhysics.Joint)}
        self.assertEqual(bodies, set(truck_rig.LINK_NAMES))
        self.assertEqual(joints, set(truck_rig.JOINT_NAMES))

    def _joint(self, name: str) -> UsdPhysics.RevoluteJoint:
        prim = next(p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Joint) and p.GetName() == name)
        return UsdPhysics.RevoluteJoint(prim)

    def test_joint_tree_is_a_tree_rooted_at_the_chassis(self):
        parent_of: dict[str, str] = {}
        for name in truck_rig.JOINT_NAMES:
            joint = self._joint(name)
            body0 = joint.GetBody0Rel().GetTargets()[0].name
            body1 = joint.GetBody1Rel().GetTargets()[0].name
            self.assertNotIn(body1, parent_of, f"{body1} is driven by more than one joint")
            parent_of[body1] = body0
        # Every link except the chassis has exactly one parent, and walking up
        # from any link terminates at the chassis.
        self.assertEqual(set(parent_of), set(truck_rig.LINK_NAMES) - {truck_rig.CHASSIS_LINK})
        for link in parent_of:
            seen, node = set(), link
            while node != truck_rig.CHASSIS_LINK:
                self.assertNotIn(node, seen, f"joint chain from {link} contains a loop")
                seen.add(node)
                node = parent_of[node]

    def test_front_wheels_steer_through_a_knuckle_and_rear_wheels_do_not(self):
        for side, wheel in zip(("l", "r"), ("wheel_fl", "wheel_fr")):
            steer = self._joint(f"steer_{side}")
            self.assertEqual(steer.GetAxisAttr().Get(), "Z", "steering must rotate about vertical")
            self.assertEqual(steer.GetBody0Rel().GetTargets()[0].name, truck_rig.CHASSIS_LINK)
            self.assertEqual(steer.GetBody1Rel().GetTargets()[0].name, f"knuckle_{side}")
            roll = self._joint(f"roll_f{side}")
            self.assertEqual(roll.GetBody0Rel().GetTargets()[0].name, f"knuckle_{side}")
            self.assertEqual(roll.GetBody1Rel().GetTargets()[0].name, wheel)
        for side in ("l", "r"):
            roll = self._joint(f"roll_r{side}")
            self.assertEqual(roll.GetBody0Rel().GetTargets()[0].name, truck_rig.CHASSIS_LINK)

    def test_wheel_joints_roll_about_the_axle_and_are_unlimited(self):
        for name in truck_rig.WHEEL_JOINTS:
            joint = self._joint(name)
            self.assertEqual(joint.GetAxisAttr().Get(), "X", f"{name} must roll about the axle")
            # No limit is authored, so the schema resolves to (-inf, inf): the
            # wheel spins without end, as a road wheel must.
            self.assertFalse(
                joint.GetLowerLimitAttr().IsAuthored() or joint.GetUpperLimitAttr().IsAuthored(),
                f"{name} must not have an authored rotation limit",
            )
            lower = joint.GetLowerLimitAttr().Get()
            upper = joint.GetUpperLimitAttr().Get()
            self.assertEqual((lower, upper), (-math.inf, math.inf), f"{name} limits are {lower}..{upper}")

    def test_authored_joint_limits_match_the_helper_module(self):
        for side in ("l", "r"):
            joint = self._joint(f"steer_{side}")
            self.assertAlmostEqual(math.radians(joint.GetUpperLimitAttr().Get()), truck_rig.STEER_LIMIT_RAD, places=6)
            self.assertAlmostEqual(math.radians(joint.GetLowerLimitAttr().Get()), -truck_rig.STEER_LIMIT_RAD, places=6)
        bed = self._joint(truck_rig.BED_JOINT)
        self.assertAlmostEqual(bed.GetLowerLimitAttr().Get(), 0.0, places=6)
        self.assertAlmostEqual(math.radians(bed.GetUpperLimitAttr().Get()), truck_rig.BED_TILT_LIMIT_RAD, places=6)

    def test_bed_hinge_sits_where_the_helper_module_says(self):
        bed = self._joint(truck_rig.BED_JOINT)
        hinge = bed.GetLocalPos0Attr().Get()
        for index, expected in enumerate(truck_rig.BED_HINGE_LOCAL_M):
            self.assertAlmostEqual(float(hinge[index]), float(expected), places=3)
        # Both joint frames share one rotation, so the rest pose is unchanged and
        # only the axis direction is relabelled -- that is what makes a positive
        # tilt command raise the front of the body.
        self.assertEqual(bed.GetLocalRot0Attr().Get(), bed.GetLocalRot1Attr().Get())

    def test_link_masses_match_the_asset(self):
        for prim in self.stage.Traverse():
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            expected = truck_rig.LINK_MASS_KG[prim.GetName()]
            actual = float(UsdPhysics.MassAPI(prim).GetMassAttr().Get())
            self.assertAlmostEqual(actual, expected, places=3, msg=f"{prim.GetName()} mass")
        self.assertAlmostEqual(sum(truck_rig.LINK_MASS_KG.values()), truck_rig.TOTAL_MASS_KG, places=3)

    def test_bed_front_top_offset_matches_the_dump_body_geometry(self):
        """The offset the validation tool tracks must be the body's real front-top corner."""

        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        bed = next(p for p in self.stage.Traverse() if p.GetName() == truck_rig.BED_LINK)
        bounds = cache.ComputeWorldBound(bed).ComputeAlignedRange()
        hinge = truck_rig.BED_HINGE_LOCAL_M
        # Front of the body is -Y (the truck's forward side), top is max Z.
        expected = (0.0, float(bounds.GetMin()[1]) - float(hinge[1]), float(bounds.GetMax()[2]) - float(hinge[2]))
        for index, value in enumerate(expected):
            self.assertAlmostEqual(float(truck_rig.BED_FRONT_TOP_LOCAL_M[index]), value, places=2)
        # Far enough from the hinge that a tilt is unmistakable in the metrics.
        self.assertGreater(abs(float(truck_rig.BED_FRONT_TOP_LOCAL_M[1])), 5.0)

    def test_every_actuated_joint_has_an_angular_drive(self):
        for name in truck_rig.JOINT_NAMES:
            prim = self._joint(name).GetPrim()
            drive = UsdPhysics.DriveAPI(prim, "angular")
            self.assertTrue(drive, f"{name} has no angular drive")
            self.assertEqual(drive.GetTypeAttr().Get(), "force")
            self.assertGreater(float(drive.GetMaxForceAttr().Get()), 0.0)
        # Wheels are velocity servos; steering and the bed hold a position.
        for name in truck_rig.WHEEL_JOINTS:
            drive = UsdPhysics.DriveAPI(self._joint(name).GetPrim(), "angular")
            self.assertAlmostEqual(float(drive.GetStiffnessAttr().Get()), 0.0)
        for name in (*truck_rig.STEER_JOINTS, truck_rig.BED_JOINT):
            drive = UsdPhysics.DriveAPI(self._joint(name).GetPrim(), "angular")
            self.assertGreater(float(drive.GetStiffnessAttr().Get()), 0.0)

    def test_wheel_geometry_matches_the_helper_module(self):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        centres = {}
        for name in truck_rig.WHEEL_LINKS:
            prim = next(p for p in self.stage.Traverse() if p.GetName() == name)
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            centres[name] = (bounds.GetMin() + bounds.GetMax()) / 2.0
            # A tyre's vertical half-extent is its rolling radius.
            radius = 0.5 * float(bounds.GetMax()[2] - bounds.GetMin()[2])
            self.assertAlmostEqual(radius, truck_rig.WHEEL_RADIUS_M, places=2)
            self.assertAlmostEqual(float(centres[name][2]), truck_rig.WHEEL_RADIUS_M, places=2)

        wheelbase = float(centres["wheel_rl"][1] - centres["wheel_fl"][1])
        self.assertAlmostEqual(wheelbase, truck_rig.WHEELBASE_M, places=2)
        front_track = float(centres["wheel_fl"][0] - centres["wheel_fr"][0])
        self.assertAlmostEqual(front_track, truck_rig.FRONT_TRACK_M, places=2)
        # +X is the truck's left, which is also the cab side on this asset.
        self.assertGreater(float(centres["wheel_fl"][0]), 0.0)
        self.assertLess(float(centres["wheel_fr"][0]), 0.0)

    def _colliders_by_link(self) -> dict[str, list]:
        owned: dict[str, list] = {}
        for prim in self.stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            owner = next(name for name in truck_rig.LINK_NAMES if f"/{name}/" in str(prim.GetPath()))
            owned.setdefault(owner, []).append(prim)
        return owned

    def test_every_geometry_bearing_link_carries_colliders(self):
        """Collision covers the whole visual model, not just the load-bearing parts.

        tests/test_truck_collision_fidelity.py checks the coverage mesh by mesh;
        this only pins the shape of the result.
        """

        owned = self._colliders_by_link()
        self.assertEqual(sorted(owned), sorted(["chassis", "bed", *truck_rig.WHEEL_LINKS]))
        approximation = UsdPhysics.MeshCollisionAPI(owned["bed"][0]).GetApproximationAttr().Get()
        self.assertEqual(approximation, "convexDecomposition")
        # The chassis holds every visible cab, deck, stair, mirror and lamp mesh.
        self.assertGreater(len(owned["chassis"]), 50)
        # Rear stations carry two bolted tyres, front stations one.
        self.assertEqual(len(owned["wheel_fl"]), 1)
        self.assertEqual(len(owned["wheel_rl"]), 2)

    def test_tyre_colliders_are_round_cylinders_not_faceted_hulls(self):
        """A convex hull of the tyre mesh is a polygon, and the truck rides over its flats.

        PhysX cooks a convex mesh down to a vertex budget, which both loses radius
        (the truck sank ~30 mm) and leaves flats that excite its bounce mode --
        measured at ~8 mm RMS of chassis heave and ~4 deg/s of pitch and roll. An
        analytic cylinder is exactly round, so it rolls without excitation.
        """

        for link, colliders in self._colliders_by_link().items():
            if link not in truck_rig.WHEEL_LINKS:
                continue
            for prim in colliders:
                self.assertTrue(prim.IsA(UsdGeom.Cylinder), f"{prim.GetPath()} must be a cylinder")
                cylinder = UsdGeom.Cylinder(prim)
                self.assertEqual(cylinder.GetAxisAttr().Get(), "X", "cylinder must lie along the axle")
                self.assertAlmostEqual(float(cylinder.GetRadiusAttr().Get()), truck_rig.WHEEL_RADIUS_M, places=2)
                self.assertGreater(float(cylinder.GetHeightAttr().Get()), 0.5)
                # Collision-only geometry: PhysX uses it, the renderer must not.
                self.assertEqual(UsdGeom.Imageable(prim).ComputeVisibility(), UsdGeom.Tokens.invisible)
        # The visual tyre meshes must not also be colliders, or contact doubles up.
        tyre_mesh_colliders = [
            p
            for p in self.stage.Traverse()
            if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI) and "/tyres/" in str(p.GetPath())
        ]
        self.assertEqual(tyre_mesh_colliders, [])

    def test_wheels_and_bed_do_not_collide_with_the_chassis(self):
        for name in (truck_rig.BED_LINK, *truck_rig.WHEEL_LINKS):
            prim = next(p for p in self.stage.Traverse() if p.GetName() == name)
            targets = {t.name for t in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()}
            self.assertIn(truck_rig.CHASSIS_LINK, targets, f"{name} is not filtered against the chassis")

    def test_geometry_is_referenced_from_the_shared_source_not_copied(self):
        """The rig must not duplicate the 4.6 MB source geometry."""

        self.assertLess(self.asset.stat().st_size, 512 * 1024)
        dependencies = {Path(str(asset)).name for asset in self.stage.GetRootLayer().GetCompositionAssetDependencies()}
        self.assertEqual(dependencies, {"haul_truck.usdz"})


@unittest.skipUnless(_PXR_AVAILABLE, "usd-core (pxr) is required")
class OriginalTruckUntouchedTests(unittest.TestCase):
    """The rig is additive: the shipped kinematic asset must be unchanged."""

    def test_original_asset_has_no_articulation(self):
        stage = Usd.Stage.Open(str(KINEMATIC_TRUCK_USD))
        self.assertIsNotNone(stage)
        joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
        roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.assertEqual(joints, [])
        self.assertEqual(roots, [])
        self.assertEqual(bodies, [])

    def test_original_collider_set_is_unchanged(self):
        stage = Usd.Stage.Open(str(KINEMATIC_TRUCK_USD))
        colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
        self.assertEqual(len(colliders), 9)

    def test_rig_is_a_separate_file(self):
        self.assertNotEqual(KINEMATIC_TRUCK_USD.resolve(), truck_rig.RIGGED_TRUCK_USD.resolve())
        self.assertTrue(KINEMATIC_TRUCK_USD.exists())


if __name__ == "__main__":
    unittest.main()
