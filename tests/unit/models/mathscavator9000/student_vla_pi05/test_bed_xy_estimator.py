from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch", reason="bed X/Y estimator uses Torch")
pytest.importorskip("torchvision", reason="bed X/Y estimator uses TorchVision")
pytestmark = pytest.mark.requires_torch

from models.mathscavator9000.student_vla_pi05.bed_xy_estimator import (
    BED_XY_SCALE_M,
    BED_XY_STATE_DIM,
    BedXYTracker,
    append_bed_xy_state,
)


def test_bed_xy_state_contract() -> None:
    clearance_state = np.zeros((4, 19), np.float32)
    error_m = np.asarray(
        ((1.0, -2.0), (0.0, 0.0), (20.0, -20.0), (-3.0, 4.0)),
        np.float32,
    )
    state = append_bed_xy_state(clearance_state, error_m)
    assert state.shape == (4, BED_XY_STATE_DIM)
    np.testing.assert_allclose(
        state[:, -2:],
        np.clip(error_m / BED_XY_SCALE_M, -2.0, 2.0),
    )


def test_bed_center_tracker_is_causal_and_robust() -> None:
    tracker = BedXYTracker(window=3)
    np.testing.assert_allclose(tracker.update([1.0, 2.0]), [1.0, 2.0])
    np.testing.assert_allclose(tracker.update([1.2, 2.2]), [1.1, 2.1])
    np.testing.assert_allclose(tracker.update([50.0, -50.0]), [1.2, 2.0])
