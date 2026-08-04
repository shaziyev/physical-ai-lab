from __future__ import annotations

import numpy as np

from data_pipeline.mathscavator9000.contracts.subtasks import detect_boundaries, infer_cycle_phases


def test_subtask_boundaries_are_detected() -> None:
    load = np.asarray([0, 2, 2, 2, 0, 0, 0, 0], dtype=np.int64)
    bed = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    bucket_z = np.asarray([0.2, 1.6, 1.7, 1.8, 2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    boundaries = detect_boundaries(load, bed, bucket_z, hold_steps=3)
    assert boundaries is not None
    assert boundaries.dig_end == 3
    assert boundaries.dump_end == 6


def test_cycle_phases_use_loaded_swing_and_empty_bucket_events() -> None:
    load = np.asarray([0, 2, 4, 4, 4, 4, 3, 1, 1, 1, 1], dtype=np.int64)
    bed = np.asarray([0, 0, 0, 0, 0, 0, 1, 2, 3, 3, 3], dtype=np.int64)
    mass = np.asarray([0, 80, 120, 100, 100, 100, 70, 8, 8, 8, 8], dtype=np.float32)
    swing = np.asarray([0, 0, 0, 0.06, 0.12, 0.18, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    phases, boundaries = infer_cycle_phases(load, bed, mass, swing, hold_steps=3)
    assert boundaries == {"dig_end": 2, "carry_start": 3, "dump_start": 6, "first_delivery": 6, "dump_end": 9}
    assert phases == ["DIG"] * 3 + ["CARRY"] * 3 + ["DUMP"] * 4 + ["RETURN"]

    bucket_angle = np.asarray([-2.0, -1.0, -0.5, -0.1, -0.2, -0.3, -0.4, -0.6, -0.8, -0.8, -0.8])
    phases, boundaries = infer_cycle_phases(
        load,
        bed,
        mass,
        swing,
        bucket_angle_rad=bucket_angle,
        hold_steps=3,
    )
    assert boundaries["dump_start"] == 4
    assert phases == ["DIG"] * 3 + ["CARRY"] + ["DUMP"] * 6 + ["RETURN"]
