"""Pure quality metrics for recorded excavator teleoperation episodes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from data_pipeline.mathscavator9000.contracts.subtasks import carry_commit_index

CARRY_LOAD_REFERENCE_SOURCE = "carry_start"


def retention_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, float | str]:
    """Measure how much of the carried bucket load remains in the truck bed.

    Spill is always ``1 - retained / carried``, where ``carried`` is the bucket
    load at the moment the machine commits to transporting it. That reference is
    resolved by :func:`data_pipeline.mathscavator9000.contracts.subtasks.carry_commit_index` for every
    caller -- teleoperation capture, dataset acceptance, teacher rollouts, and
    student rollouts -- so a spillage ratio means the same thing everywhere.

    Phase labels, when present, only bound where the search may start. They
    cannot move the reference onto a different quantity, which is what the old
    ``peak_bucket_mass_fallback`` and ``pre_delivery_peak_guard`` branches did.
    """

    if not rows:
        return {
            "bucket_load_reference_kg": 0.0,
            "retained_bed_mass_kg": 0.0,
            "current_bucket_mass_kg": 0.0,
            "in_progress_spillage_ratio": 0.0,
            "retention_ratio": 0.0,
            "spillage_ratio": 1.0,
            "load_reference_source": "empty_capture",
        }

    masses = [max(float(row.get("bucket_mass_kg", 0.0)), 0.0) for row in rows]
    delivered = [max(float(row.get("delivered_mass_kg", 0.0)), 0.0) for row in rows]
    phases = [str(row.get("phase", "dig")).strip().lower() for row in rows]
    labeled = next(
        (index for index, phase in enumerate(phases) if phase in {"carry", "dump", "return"}),
        0,
    )

    first_delivery = next(
        (
            index
            for index, value in enumerate(delivered)
            if value > delivered[0] + 1.0e-6
        ),
        len(delivered),
    )

    carry = carry_commit_index(
        np.asarray(masses, dtype=np.float64),
        first_delivery,
        earliest=labeled,
    )
    # Read both the load and the delivered baseline at the same instant. Taking
    # the larger of the bracketing pair, as this used to, reaches back toward
    # the in-pile transient and biases the denominator upward.
    load_reference = masses[carry]
    delivered_baseline = delivered[carry]
    retained_mass = max(delivered[-1] - delivered_baseline, 0.0)
    source = CARRY_LOAD_REFERENCE_SOURCE

    current_bucket_mass = masses[-1]
    in_progress_spillage = (
        0.0
        if load_reference <= 1.0e-6
        else min(max((load_reference - current_bucket_mass - retained_mass) / load_reference, 0.0), 1.0)
    )
    retention_ratio = (
        0.0 if load_reference <= 1.0e-6 else min(max(retained_mass / load_reference, 0.0), 1.0)
    )
    return {
        "bucket_load_reference_kg": float(load_reference),
        "carry_start_step": int(carry),
        "retained_bed_mass_kg": float(retained_mass),
        "current_bucket_mass_kg": float(current_bucket_mass),
        "in_progress_spillage_ratio": float(in_progress_spillage),
        "retention_ratio": float(retention_ratio),
        "spillage_ratio": float(1.0 - retention_ratio),
        "load_reference_source": source,
    }
