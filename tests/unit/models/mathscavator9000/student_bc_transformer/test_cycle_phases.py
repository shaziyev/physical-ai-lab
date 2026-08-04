from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from models.mathscavator9000.student_bc_transformer.contracts import STUDENT_PROPRIO_DIM
from models.mathscavator9000.student_bc_transformer.cycle_phases import infer_student_cycle_phases


def test_student_signals_reconstruct_return_phase(tmp_path: Path) -> None:
    path = tmp_path / "phases.hdf5"
    steps = 12
    with h5py.File(path, "w") as output:
        group = output.create_group("demo")
        obs = group.create_group("obs")
        proprio = np.zeros((steps, STUDENT_PROPRIO_DIM), dtype=np.float32)
        proprio[:, 0] = np.asarray(
            [0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1],
            dtype=np.float32,
        )
        obs.create_dataset("proprio", data=proprio)
        group.create_dataset("delivered_mass_kg", data=np.asarray([0.0] * 6 + [100.0] * 6, dtype=np.float32))
        group.create_dataset("bucket_mass_kg", data=np.asarray([100.0] * 8 + [0.0] * 4, dtype=np.float32))
        phases, boundaries = infer_student_cycle_phases(group)
    assert phases[-1] == "RETURN"
    assert boundaries["first_delivery"] == 6
    assert boundaries["dump_end"] == 10
