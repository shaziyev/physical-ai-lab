"""Heuristic split of one cycle into dig / carry-dump / return segments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SubtaskBoundaries:
    dig_end: int
    dump_end: int
    total: int


# One carry definition for the whole project. Spill is always measured against
# the load the machine committed to transporting, never against the transient
# peak reached while the bucket is still buried in the pile: a bucket dragged
# through the pile momentarily contains material that is physically part of the
# pile and sheds the instant it breaks out, which is not spillage.
CARRY_SETTLE_TOLERANCE = 0.05
CARRY_BREAKOUT_STEPS = 10


def carry_commit_index(
    bucket_mass_kg: np.ndarray,
    first_delivery: int,
    *,
    earliest: int = 0,
    settle_tolerance: float = CARRY_SETTLE_TOLERANCE,
    breakout_steps: int = CARRY_BREAKOUT_STEPS,
) -> int:
    """First step where the bucket holds a settled load it is transporting.

    Two facts pin this down without any tunable load threshold:

    * loading cannot end before the bucket is fullest, so the search starts at
      the pre-delivery mass peak; and
    * transport has not begun while material is still falling out, so the first
      sample that is no longer dropping steeply is breakout.

    This replaces the previous ``pre_delivery_peak_guard`` branch. That guard
    detected the same failure -- a carry label raised while the bucket was still
    filling -- but responded by swapping the denominator to the pile-contact
    peak, which silently changed what the ratio measured for those episodes.
    Correcting the carry *time* keeps one formula for every episode.

    Deliberately no fraction-of-peak test: shedding at breakout is unbounded, so
    any such threshold would reject heavily-shedding scoops and fall through to
    the in-pile peak -- reintroducing the bias this exists to remove.

    "No longer dropping" is measured one step ahead, not over a window, and the
    search is capped ``breakout_steps`` past the peak. Both bounds exist for the
    same reason: a bucket leaking steadily through the carry also looks
    unsettled, and a longer look-ahead would walk the reference down to the
    post-leak load and report that spillage as zero.
    """

    mass = np.asarray(bucket_mass_kg, dtype=np.float64)
    if mass.ndim != 1:
        raise ValueError(f"bucket_mass_kg must be one-dimensional; got {mass.shape}")
    total = int(mass.shape[0])
    if total == 0:
        raise ValueError("bucket_mass_kg cannot be empty")
    if int(breakout_steps) < 1:
        raise ValueError(f"breakout_steps must be positive; got {breakout_steps}")

    stop = min(max(int(first_delivery), 1), total)
    peak_index = int(np.argmax(mass[:stop]))
    start = min(max(int(earliest), peak_index), total - 1)
    limit = min(start + int(breakout_steps), stop)

    for index in range(start, max(limit, start + 1)):
        if index + 1 >= stop:
            return index
        drop = float(mass[index]) - float(mass[index + 1])
        if drop <= float(settle_tolerance) * max(float(mass[index]), 1.0e-6):
            return index
    # Still shedding when the breakout window closes: take the last step inside
    # it. Any later sample would be carry-phase loss, not breakout.
    return max(limit - 1, start)


def _sustained_from(mask: np.ndarray, hold: int) -> int:
    if int(hold) <= 0:
        raise ValueError(f"hold must be positive; got {hold}")
    run = 0
    for i, value in enumerate(mask):
        run = run + 1 if bool(value) else 0
        if run >= hold:
            return i - hold + 1
    return -1


def detect_boundaries(
    load: np.ndarray,
    in_bed: np.ndarray,
    bucket_z: np.ndarray,
    dig_load_min: int = 2,
    bed_min: int = 1,
    hold_steps: int = 5,
    lift_z: float = 1.5,
) -> SubtaskBoundaries | None:
    if load.ndim != 1 or in_bed.ndim != 1 or bucket_z.ndim != 1:
        raise ValueError("load, in_bed, and bucket_z must be one-dimensional")
    if not (load.shape == in_bed.shape == bucket_z.shape):
        raise ValueError(
            f"load, in_bed, and bucket_z must have equal shapes; got {load.shape}, {in_bed.shape}, {bucket_z.shape}"
        )
    if int(hold_steps) <= 0:
        raise ValueError(f"hold_steps must be positive; got {hold_steps}")
    total = int(load.shape[0])
    if total < 3:
        return None
    loaded_and_lifted = (load >= int(dig_load_min)) & (bucket_z >= float(lift_z))
    dig_start = _sustained_from(loaded_and_lifted, int(hold_steps))
    if dig_start < 0:
        return None
    dig_end = min(dig_start + int(hold_steps) - 1, total - 1)

    delivered = in_bed >= int(bed_min)
    delivered[: dig_end + 1] = False
    dump_start = _sustained_from(delivered, int(hold_steps))
    if dump_start < 0:
        return None
    dump_end = min(dump_start + int(hold_steps) - 1, total - 1)
    if dump_end <= dig_end + 1:
        return None
    return SubtaskBoundaries(dig_end=int(dig_end), dump_end=int(dump_end), total=total)


def infer_cycle_phases(
    load: np.ndarray,
    in_bed: np.ndarray,
    bucket_mass_kg: np.ndarray,
    swing_angle_rad: np.ndarray,
    bucket_angle_rad: np.ndarray | None = None,
    hold_steps: int = 3,
    swing_start_rad: float = 0.05,
) -> tuple[list[str], dict[str, int]]:
    """Infer dig/carry/dump/return from events that define cycle metrics.

    Carry begins at sustained loaded swing motion. Dump ends after bucket mass
    stays near empty following first truck-bed delivery. Unlike
    :func:`detect_boundaries`, the returned ``dig_end`` means the actual end of
    digging, not the first sustained loaded-and-lifted sample.
    """

    arrays = (load, in_bed, bucket_mass_kg, swing_angle_rad)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("cycle phase inputs must be one-dimensional")
    if len({array.shape for array in arrays}) != 1:
        raise ValueError(f"cycle phase inputs must have equal shapes; got {[array.shape for array in arrays]}")
    if int(hold_steps) <= 0:
        raise ValueError(f"hold_steps must be positive; got {hold_steps}")
    total = int(load.shape[0])
    if total == 0:
        raise ValueError("cycle phase inputs cannot be empty")

    angle_delta = np.arctan2(
        np.sin(swing_angle_rad - swing_angle_rad[0]),
        np.cos(swing_angle_rad - swing_angle_rad[0]),
    )
    bed_steps = np.flatnonzero(in_bed > 0)
    first_delivery = int(bed_steps[0]) if bed_steps.size else total - 1

    # Carry cannot begin before the bucket is full and has stopped shedding.
    # Requiring that first stops a brief loaded wiggle during the dig from being
    # labelled CARRY, which used to put the load reference at a fraction of the
    # real carried mass.
    commit = carry_commit_index(bucket_mass_kg, first_delivery)
    loaded = bucket_mass_kg >= max(0.02 * float(np.max(bucket_mass_kg)), 1.0)
    eligible = (np.abs(angle_delta) >= float(swing_start_rad)) & loaded
    eligible[:commit] = False
    carry_start = _sustained_from(eligible, int(hold_steps))
    if carry_start < 0:
        carry_start = commit
    dig_end = max(carry_start - 1, 0)

    dump_start = first_delivery
    if bucket_angle_rad is not None:
        if bucket_angle_rad.ndim != 1 or bucket_angle_rad.shape != load.shape:
            raise ValueError(f"bucket_angle_rad must have shape {load.shape}; got {bucket_angle_rad.shape}")
        search_stop = max(first_delivery + 1, carry_start + 1)
        curl_segment = bucket_angle_rad[carry_start:search_stop]
        peak_curl_index = carry_start + int(np.argmax(curl_segment))
        peak_curl = float(bucket_angle_rad[peak_curl_index])
        opening = bucket_angle_rad <= peak_curl - 0.05
        opening[: peak_curl_index + 1] = False
        inferred_dump = _sustained_from(opening, int(hold_steps))
        if inferred_dump >= 0:
            dump_start = min(inferred_dump, first_delivery)

    reference_window = bucket_mass_kg[max(carry_start - 2, 0) : carry_start + 3]
    carry_reference = float(np.median(reference_window)) if reference_window.size else 0.0
    near_empty = bucket_mass_kg <= max(0.05 * carry_reference, 10.0)
    near_empty[:first_delivery] = False
    empty_start = _sustained_from(near_empty, int(hold_steps))
    dump_end = min(empty_start + int(hold_steps) - 1, total - 1) if empty_start >= 0 else total - 1

    labels = []
    for step in range(total):
        if step <= dig_end:
            labels.append("DIG")
        elif step < dump_start:
            labels.append("CARRY")
        elif step <= dump_end:
            labels.append("DUMP")
        else:
            labels.append("RETURN")
    return labels, {
        "dig_end": dig_end,
        "carry_start": carry_start,
        "dump_start": dump_start,
        "first_delivery": first_delivery,
        "dump_end": dump_end,
    }
