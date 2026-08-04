"""Contracts shared by the multimodal source and the pi0.5 policy."""

from __future__ import annotations

import h5py
import numpy as np

from data_pipeline.mathscavator9000.dataset_paths import MULTIMODAL_INSPECTION_SAMPLE
from models.mathscavator9000.student_vla_pi05 import contracts


def test_student_vla_contract_dimensions() -> None:
    assert contracts.FPS == 10
    assert contracts.STATE_DIM == 18
    assert contracts.ACTION_DIM == 4
    assert len(contracts.PROPRIO_NAMES) == contracts.STATE_DIM
    assert len(contracts.ACTION_NAMES) == contracts.ACTION_DIM
    assert len(contracts.RGB_KEYS) == 3
    assert len(contracts.IMAGE_FEATURES) == 3


def test_committed_multimodal_sample_uses_executed_direct_rate_actions() -> None:
    assert MULTIMODAL_INSPECTION_SAMPLE.is_file(), MULTIMODAL_INSPECTION_SAMPLE
    with h5py.File(MULTIMODAL_INSPECTION_SAMPLE, "r") as source:
        demos = list(source["data"].values())
        assert demos
        for demo in demos:
            actions = np.asarray(demo["actions"], dtype=np.float32)
            executed = np.asarray(demo["actions_executed"], dtype=np.float32)
            assert actions.shape[1:] == (contracts.ACTION_DIM,)
            np.testing.assert_array_equal(actions, executed)
            assert float(np.max(np.abs(actions))) <= 1.0
