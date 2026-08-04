"""Inference smoke test for the included Unitree G1 SONIC/WBC policy arrays."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch", reason="G1 policy inference requires PyTorch")
pytestmark = pytest.mark.requires_torch

from robots.unitree_g1.controller import (  # noqa: E402
    DEFAULT29,
    NUM_ACTIONS,
    NUM_JOINTS,
    SonicWbcController,
)


@pytest.mark.parametrize(
    "command",
    (np.zeros(3, dtype=np.float32), np.asarray([0.5, 0.0, 0.0], dtype=np.float32)),
    ids=("balance", "walk"),
)
def test_balance_and_walk_policy_outputs_are_finite(command: np.ndarray) -> None:
    controller = SonicWbcController()
    zeros = np.zeros(NUM_JOINTS, dtype=np.float32)
    gravity = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
    targets = controller.joint_targets(command, np.zeros(3), gravity, DEFAULT29, zeros)
    assert targets.shape == (NUM_ACTIONS,)
    assert np.all(np.isfinite(targets))
