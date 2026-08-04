from __future__ import annotations

import numpy as np

from data_pipeline.mathscavator9000.transforms.augmentation import build_plan, split_joint_targets


def test_segment_indexes_are_inclusive() -> None:
    targets = np.arange(40, dtype=np.float32).reshape(10, 4)
    dig, carry, returned = split_joint_targets(targets, dig_end=2, dump_end=6)
    np.testing.assert_array_equal(dig, targets[:3])
    np.testing.assert_array_equal(carry, targets[3:7])
    np.testing.assert_array_equal(returned, targets[7:])


def test_plan_does_not_duplicate_segment_start() -> None:
    start = np.zeros(4, dtype=np.float32)
    segment = np.asarray([[0.5, 0.5, 0.5, -0.5], [0.6, 0.6, 0.6, -0.6]], dtype=np.float32)
    plan = build_plan([segment], start, max_step=0.25)
    duplicate_rows = np.all(np.isclose(plan[1:], plan[:-1]), axis=1)
    assert not np.any(duplicate_rows)
    np.testing.assert_allclose(plan[-2:], segment)
