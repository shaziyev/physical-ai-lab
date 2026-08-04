"""Pure completion predicates shared by Isaac Mimic generation and tests."""

from __future__ import annotations

import numpy as np

from data_pipeline.mathscavator9000.contracts.subtasks import infer_cycle_phases

RETURN_PHASE_CODE = 3


def return_phase_performed(
    phase_code: int,
    return_steps_executed: int,
    min_return_steps: int,
) -> bool:
    """Return whether enough physical RETURN control steps were executed."""

    phase = int(phase_code)
    executed = int(return_steps_executed)
    required = int(min_return_steps)
    if executed < 0:
        raise ValueError("return_steps_executed must be non-negative")
    if required <= 0:
        raise ValueError("min_return_steps must be positive")
    return phase >= RETURN_PHASE_CODE and executed >= required


def return_phase_completed(
    phase_code: int,
    return_steps_executed: int,
    min_return_steps: int,
    *,
    episode_capped: bool,
) -> bool:
    """Return whether RETURN was executed and the physical trajectory completed."""

    return return_phase_performed(
        phase_code,
        return_steps_executed,
        min_return_steps,
    ) and not bool(episode_capped)


def infer_return_phase_completion(
    load: np.ndarray,
    in_bed: np.ndarray,
    bucket_mass_kg: np.ndarray,
    swing_angle_rad: np.ndarray,
    bucket_angle_rad: np.ndarray,
    min_return_steps: int,
    *,
    episode_capped: bool,
) -> tuple[int, bool]:
    """Infer legacy RETURN coverage from recorded physical trajectory arrays."""

    phases, _ = infer_cycle_phases(
        np.asarray(load),
        np.asarray(in_bed),
        np.asarray(bucket_mass_kg),
        np.asarray(swing_angle_rad),
        np.asarray(bucket_angle_rad),
    )
    return_steps = sum(phase == "RETURN" for phase in phases)
    return (
        int(return_steps),
        return_phase_completed(
            RETURN_PHASE_CODE if return_steps > 0 else RETURN_PHASE_CODE - 1,
            return_steps,
            min_return_steps,
            episode_capped=episode_capped,
        ),
    )
