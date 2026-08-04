from __future__ import annotations

import numpy as np
import pytest

from data_pipeline.mathscavator9000.mimic.mimic_completion import (
    infer_return_phase_completion,
    return_phase_completed,
    return_phase_performed,
)


def test_return_phase_must_be_reached() -> None:
    assert not return_phase_performed(2, 20, 10)


def test_return_phase_requires_enough_executed_steps() -> None:
    assert not return_phase_performed(3, 9, 10)
    assert return_phase_performed(3, 10, 10)


def test_return_completion_rejects_invalid_counts() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        return_phase_performed(3, -1, 10)
    with pytest.raises(ValueError, match="positive"):
        return_phase_performed(3, 10, 0)


def test_capped_episode_does_not_complete_return() -> None:
    assert not return_phase_completed(3, 20, 10, episode_capped=True)
    assert return_phase_completed(3, 20, 10, episode_capped=False)


def test_legacy_return_completion_is_inferred_from_recorded_motion() -> None:
    steps = 23
    load = np.ones(steps, dtype=np.int64)
    in_bed = np.zeros(steps, dtype=np.int64)
    in_bed[10:] = 1
    bucket_mass = np.full(steps, 100.0, dtype=np.float32)
    bucket_mass[10:] = 0.0
    swing = np.linspace(0.0, 0.5, steps, dtype=np.float32)
    bucket = np.zeros(steps, dtype=np.float32)

    return_steps, completed = infer_return_phase_completion(
        load,
        in_bed,
        bucket_mass,
        swing,
        bucket,
        10,
        episode_capped=False,
    )

    assert return_steps == 10
    assert completed
    assert not infer_return_phase_completion(
        load,
        in_bed,
        bucket_mass,
        swing,
        bucket,
        10,
        episode_capped=True,
    )[1]
