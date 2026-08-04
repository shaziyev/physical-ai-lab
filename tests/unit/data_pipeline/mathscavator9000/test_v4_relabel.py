from __future__ import annotations

import unittest

import numpy as np

from data_pipeline.mathscavator9000.transforms.relabel_v4_executed_actions import relabel_transition_arrays


class V4RelabelTests(unittest.TestCase):
    def test_relabels_to_executed_action_and_rescales_progress(self):
        raw = np.asarray([[1.0, -1.0, 0.5, -0.5], [0.0, 0.5, -0.5, 1.0]], dtype=np.float32)
        obs = np.zeros((2, 50), dtype=np.float32)
        obs[:, 30] = np.asarray([0.25, 0.50], dtype=np.float32)
        obs[1, 31:35] = np.asarray([0.42, -0.42, 0.21, -0.21], dtype=np.float32)
        next_obs = obs.copy()
        next_obs[:, 31:35] = 0.58 * obs[:, 31:35] + 0.42 * raw

        obs_v4, next_obs_v4, actions_v4, error = relabel_transition_arrays(
            obs,
            next_obs,
            raw,
            source_filter_alpha=0.58,
            source_progress_horizon_s=45.0,
            target_progress_horizon_s=25.0,
        )

        np.testing.assert_allclose(actions_v4, next_obs[:, 31:35])
        np.testing.assert_allclose(obs_v4[:, 30], np.asarray([0.45, 0.90], dtype=np.float32))
        np.testing.assert_allclose(next_obs_v4[:, 30], np.asarray([0.45, 0.90], dtype=np.float32))
        self.assertEqual(error, 0.0)


if __name__ == "__main__":
    unittest.main()
