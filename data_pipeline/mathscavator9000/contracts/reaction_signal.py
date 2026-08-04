"""Reaction-force contract for the PhysX excavator task."""

from __future__ import annotations

import numpy as np

REACTION_SAMPLE_HZ = 60
REACTION_WINDOW_S = 0.100
REACTION_WINDOW_SAMPLES = int(round(REACTION_SAMPLE_HZ * REACTION_WINDOW_S))
REACTION_SIGNAL_DESCRIPTION = (
    "100 ms RMS of the 60 Hz net soil-to-bucket contact impulse divided by the physics timestep; "
    "excludes gravity, articulation inertia, payload weight, retention corrections, and non-soil contacts"
)


def contact_force_rms(force_vectors_n: np.ndarray) -> np.ndarray:
    """Return RMS force magnitude for one or more 100 ms vector windows.

    The final two dimensions must be ``(samples, xyz)``. Short startup windows
    are accepted, but windows longer than the shared six-sample contract are
    rejected so callers cannot silently use a different filter.
    """

    forces = np.asarray(force_vectors_n, dtype=np.float64)
    if forces.ndim < 2 or forces.shape[-1] != 3:
        raise ValueError("force_vectors_n must end in (samples, 3)")
    samples = int(forces.shape[-2])
    if samples < 1 or samples > REACTION_WINDOW_SAMPLES:
        raise ValueError(f"reaction window must contain 1..{REACTION_WINDOW_SAMPLES} samples")
    return np.sqrt(np.mean(np.sum(np.square(forces), axis=-1), axis=-1))
