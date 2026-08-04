from __future__ import annotations

import unittest

from robots.komatsu_hd785.truck_motion import departure_offset, wheel_angle_degrees


class TruckMotionTests(unittest.TestCase):
    def test_departure_uses_clamped_acceleration_curve(self):
        self.assertEqual(departure_offset(20.0, -1.0), 0.0)
        self.assertAlmostEqual(departure_offset(20.0, 0.5), 5.0)
        self.assertEqual(departure_offset(20.0, 2.0), 20.0)

    def test_wheel_rotation_tracks_signed_distance(self):
        self.assertAlmostEqual(wheel_angle_degrees(1.0, 1.0), -57.295779513, places=6)
        self.assertAlmostEqual(wheel_angle_degrees(-1.0, 1.0), 57.295779513, places=6)


if __name__ == "__main__":
    unittest.main()
