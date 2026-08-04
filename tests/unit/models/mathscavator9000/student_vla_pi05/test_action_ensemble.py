from __future__ import annotations

import unittest

import numpy as np

from models.mathscavator9000.student_vla_pi05.action_ensemble import ChunkEnsembler

ACTION_DIM = 4
ACTION_HORIZON = 16


def ramp(offset: float) -> np.ndarray:
    """A chunk whose value encodes (offset, index) so blends are checkable."""

    steps = np.arange(ACTION_HORIZON, dtype=np.float32)[:, None]
    return np.tile(offset + steps / 1000.0, (1, ACTION_DIM)).astype(np.float32)


def rollout(ensembler: ChunkEnsembler, steps: int, chunk_for) -> list[np.ndarray]:
    actions = []
    for step in range(steps):
        if ensembler.should_query:
            ensembler.submit(step, chunk_for(step))
        actions.append(ensembler.action(step))
        ensembler.advance(step + 1)
    return actions


class NonOverlappingTests(unittest.TestCase):
    def test_executes_first_execution_horizon_actions_of_newest_chunk(self):
        ensembler = ChunkEnsembler(ACTION_DIM, ACTION_HORIZON, execution_horizon=8)
        issued: list[int] = []

        def chunk_for(step: int) -> np.ndarray:
            issued.append(step)
            return ramp(0.1 * len(issued))

        actions = rollout(ensembler, 16, chunk_for)
        self.assertEqual(issued, [0, 8])
        # Chunk 1 supplies indices 0..7, then chunk 2 restarts at its index 0.
        np.testing.assert_allclose(
            [float(action[0]) for action in actions],
            [0.1 + i / 1000.0 for i in range(8)] + [0.2 + i / 1000.0 for i in range(8)],
            rtol=0,
            atol=1e-6,
        )

    def test_zero_action_until_the_first_chunk_arrives(self):
        ensembler = ChunkEnsembler(ACTION_DIM, ACTION_HORIZON, execution_horizon=8)
        np.testing.assert_array_equal(ensembler.action(0), np.zeros(ACTION_DIM, dtype=np.float32))


class TemporalEnsembleTests(unittest.TestCase):
    def build(self, decay: float = 0.15) -> ChunkEnsembler:
        return ChunkEnsembler(
            ACTION_DIM,
            ACTION_HORIZON,
            execution_horizon=8,
            temporal_ensemble=True,
            query_every=2,
            ensemble_decay=decay,
        )

    def test_queries_at_the_requested_rate(self):
        ensembler = self.build()
        issued: list[int] = []
        rollout(ensembler, 12, lambda step: (issued.append(step), ramp(0.1))[1])
        self.assertEqual(issued, [0, 2, 4, 6, 8, 10])

    def test_blend_is_a_normalised_recency_weighted_mean(self):
        ensembler = self.build(decay=0.15)
        # Two chunks in flight at step 2: the one issued at 0 (age 2) and the
        # one issued at 2 (age 0).
        ensembler.submit(0, ramp(0.0))
        ensembler.advance(1)
        ensembler.advance(2)
        ensembler.submit(2, ramp(0.5))
        blended = float(ensembler.action(2)[0])

        old = 0.0 + 2 / 1000.0
        new = 0.5 + 0 / 1000.0
        weights = np.exp(-0.15 * np.asarray([2.0, 0.0]))
        weights /= weights.sum()
        self.assertAlmostEqual(blended, weights[0] * old + weights[1] * new, places=5)

    def test_zero_decay_is_a_plain_mean(self):
        ensembler = self.build(decay=0.0)
        ensembler.submit(0, ramp(0.0))
        ensembler.advance(1)
        ensembler.advance(2)
        ensembler.submit(2, ramp(0.5))
        self.assertAlmostEqual(
            float(ensembler.action(2)[0]),
            ((0.0 + 0.002) + 0.5) / 2.0,
            places=5,
        )

    def test_predictions_retire_after_their_action_horizon(self):
        ensembler = self.build()
        ensembler.submit(0, ramp(0.1))
        for step in range(1, ACTION_HORIZON + 1):
            ensembler.advance(step)
        # The chunk issued at 0 covers steps 0..15 only.
        np.testing.assert_array_equal(
            ensembler.action(ACTION_HORIZON),
            np.zeros(ACTION_DIM, dtype=np.float32),
        )

    def test_output_stays_inside_the_action_range(self):
        ensembler = self.build()
        ensembler.submit(0, np.full((ACTION_HORIZON, ACTION_DIM), 5.0, np.float32))
        self.assertTrue(np.all(np.abs(ensembler.action(0)) <= 1.0))

    def test_ensembling_reduces_step_to_step_action_jitter(self):
        """The point of the change: same noisy policy, smoother command.

        Both modes draw from the same noise process, so any difference comes
        from selection alone.
        """

        rng = np.random.default_rng(0)
        signal = np.linspace(-0.5, 0.5, 64, dtype=np.float32)

        def noisy_chunk(step: int) -> np.ndarray:
            index = np.clip(np.arange(step, step + ACTION_HORIZON), 0, len(signal) - 1)
            base = signal[index][:, None]
            noise = rng.normal(0.0, 0.11, size=(ACTION_HORIZON, ACTION_DIM))
            return (base + noise).astype(np.float32)

        baseline = ChunkEnsembler(ACTION_DIM, ACTION_HORIZON, execution_horizon=8)
        ensembled = ChunkEnsembler(
            ACTION_DIM,
            ACTION_HORIZON,
            execution_horizon=8,
            temporal_ensemble=True,
            query_every=2,
            ensemble_decay=0.15,
        )
        rng = np.random.default_rng(0)
        base_actions = np.stack(rollout(baseline, 64, noisy_chunk))
        rng = np.random.default_rng(0)
        ens_actions = np.stack(rollout(ensembled, 64, noisy_chunk))

        base_jitter = float(np.mean(np.abs(np.diff(base_actions, axis=0))))
        ens_jitter = float(np.mean(np.abs(np.diff(ens_actions, axis=0))))
        self.assertLess(ens_jitter, base_jitter)

    def test_averaging_draws_shrinks_spread(self):
        rng = np.random.default_rng(1)
        draws = [rng.normal(0.0, 0.11, size=(ACTION_HORIZON, ACTION_DIM)).astype(np.float32) for _ in range(8)]
        averaged = ChunkEnsembler.average(draws)
        self.assertEqual(averaged.shape, (ACTION_HORIZON, ACTION_DIM))
        self.assertLess(float(np.std(averaged)), float(np.std(draws[0])))

    def test_average_of_nothing_is_none(self):
        self.assertIsNone(ChunkEnsembler.average([]))


if __name__ == "__main__":
    unittest.main()
