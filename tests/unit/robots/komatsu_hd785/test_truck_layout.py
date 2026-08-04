from __future__ import annotations

import unittest

import numpy as np

from robots.komatsu_hd785.truck_layout import TruckLayout, sample_truck_layout
from robots.mathscavator9000.constants import BED_COUNT_CENTER, DUMP_POINT, TRUCK_BED_FLOOR_Z, TRUCK_TRANSLATION


class TruckLayoutTests(unittest.TestCase):
    def test_nominal_layout_preserves_existing_geometry(self):
        layout = TruckLayout()
        np.testing.assert_allclose(layout.translation, TRUCK_TRANSLATION, atol=1.0e-6)
        np.testing.assert_allclose(layout.dump_point, DUMP_POINT, atol=1.0e-6)
        self.assertTrue(layout.contains_bed_xy(BED_COUNT_CENTER))

    def test_rotated_layout_round_trip_and_bed_test(self):
        layout = TruckLayout(
            side="right",
            lateral_offset_m=0.35,
            longitudinal_offset_m=-0.4,
            yaw_deg=6.0,
        )
        local_point = np.asarray([0.25, -0.75, 3.0], dtype=np.float32)
        world_point = layout.local_to_world(local_point)
        np.testing.assert_allclose(layout.world_to_local(world_point), local_point, atol=1.0e-5)
        self.assertGreater(float(layout.translation[0]), 0.0)
        self.assertGreater(float(layout.dump_point[0]), 0.0)

    def test_sampler_respects_ranges_and_is_reproducible(self):
        first = sample_truck_layout(np.random.default_rng(17))
        second = sample_truck_layout(np.random.default_rng(17))
        self.assertEqual(first, second)
        self.assertIn(first.side, {"left", "right"})
        self.assertLessEqual(abs(first.lateral_offset_m), 0.60)
        self.assertLessEqual(abs(first.longitudinal_offset_m), 0.80)
        self.assertLessEqual(abs(first.yaw_deg), 7.0)
        self.assertGreaterEqual(first.deck_clearance_m(), 0.15 - 1.0e-6)

    def test_default_sampler_always_preserves_fixed_platform_clearance(self):
        rng = np.random.default_rng(19)
        layouts = [sample_truck_layout(rng) for _ in range(250)]
        self.assertTrue(all(layout.deck_clearance_m() >= 0.15 - 1.0e-6 for layout in layouts))
        self.assertTrue(all(float(layout.translation[2]) == float(TRUCK_TRANSLATION[2]) for layout in layouts))

    def test_sampler_side_choice_is_not_biased_by_pose_rejection(self):
        rng = np.random.default_rng(7)
        layouts = [sample_truck_layout(rng) for _ in range(10_000)]
        right_fraction = sum(layout.side == "right" for layout in layouts) / len(layouts)
        self.assertAlmostEqual(right_fraction, 0.5, delta=0.02)

    def test_signed_body_distance_is_positive_outside_and_negative_inside(self):
        layout = TruckLayout()
        outside = np.asarray([layout.translation + np.asarray([8.0, 0.0, 3.0], dtype=np.float32)])
        inside_body = np.asarray([layout.translation + np.asarray([3.4, -4.0, 1.0], dtype=np.float32)])
        self.assertGreater(float(layout.signed_distance_to_body(outside)[0]), 0.0)
        self.assertLess(float(layout.signed_distance_to_body(inside_body)[0]), 0.0)

    def test_signed_body_distance_treats_open_bed_as_clear(self):
        layout = TruckLayout()
        bed_center = np.asarray([*BED_COUNT_CENTER, 3.0], dtype=np.float32)
        self.assertGreater(float(layout.signed_distance_to_body(bed_center[None, :])[0]), 0.0)

    def test_signed_body_distance_detects_bed_floor_penetration(self):
        layout = TruckLayout()
        below_bed_floor = np.asarray(
            [*BED_COUNT_CENTER, TRUCK_BED_FLOOR_Z - 0.05],
            dtype=np.float32,
        )
        self.assertLessEqual(
            float(layout.signed_distance_to_body(below_bed_floor[None, :])[0]),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
