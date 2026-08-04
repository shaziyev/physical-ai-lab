from __future__ import annotations

import unittest

import numpy as np

from robots.unitree_g1.controller import (
    DEFAULT29,
    NUM_ACTIONS,
    NUM_JOINTS,
    SINGLE_OBSERVATION_SIZE,
    WBC_JOINT_ORDER,
    build_observation,
)


class G1HumanoidTests(unittest.TestCase):
    def test_joint_contract(self):
        self.assertEqual(len(WBC_JOINT_ORDER), NUM_JOINTS)
        self.assertEqual(DEFAULT29.shape, (NUM_JOINTS,))
        self.assertEqual(len(set(WBC_JOINT_ORDER)), NUM_JOINTS)

    def test_observation_contract(self):
        observation = build_observation(
            np.zeros(3, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.asarray([0.0, 0.0, -1.0], dtype=np.float32),
            DEFAULT29,
            np.zeros(NUM_JOINTS, dtype=np.float32),
            np.zeros(NUM_ACTIONS, dtype=np.float32),
        )
        self.assertEqual(observation.shape, (SINGLE_OBSERVATION_SIZE,))
        self.assertTrue(np.all(np.isfinite(observation)))


if __name__ == "__main__":
    unittest.main()
