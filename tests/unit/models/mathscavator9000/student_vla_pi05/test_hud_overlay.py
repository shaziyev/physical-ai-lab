"""The burned-in HUD numbers must agree with the grader, not approximate it."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2", reason="HUD rendering uses OpenCV")
pytestmark = pytest.mark.requires_opencv

from data_pipeline.mathscavator9000.teleop.teleop_quality import retention_metrics
from models.mathscavator9000.student_vla_pi05 import hud_overlay


def _cycle(
    *,
    peak_kg: float = 1200.0,
    leak_kg: float = 0.0,
    delivered_kg: float | None = None,
    strand_kg: float = 0.0,
) -> list[dict[str, float]]:
    """Dig to ``peak_kg``, carry (optionally leaking), then dump into the bed."""

    rows: list[dict[str, float]] = []
    for step in range(6):
        rows.append(
            {
                "bucket_mass_kg": peak_kg * (step + 1) / 6.0,
                "delivered_mass_kg": 0.0,
                "collision_steps": 0.0,
                "clearance": 2.0,
            }
        )
    carried = peak_kg
    for step in range(6):
        carried -= leak_kg / 6.0
        rows.append(
            {
                "bucket_mass_kg": carried,
                "delivered_mass_kg": 0.0,
                "collision_steps": 0.0,
                "clearance": 2.5,
            }
        )
    landed = carried - strand_kg if delivered_kg is None else delivered_kg
    for step in range(6):
        fraction = (step + 1) / 6.0
        rows.append(
            {
                "bucket_mass_kg": max(carried - (carried - strand_kg) * fraction, 0.0),
                "delivered_mass_kg": landed * fraction,
                "collision_steps": 0.0,
                "clearance": 2.5,
            }
        )
    return rows


def _summary(rows: list[dict[str, float]]) -> dict[str, object]:
    metrics = retention_metrics(rows)
    return {
        "carry_start_step": int(metrics["carry_start_step"]),
        "bucket_load_reference_kg": float(metrics["bucket_load_reference_kg"]),
        "spillage_ratio": float(metrics["spillage_ratio"]),
    }


def test_live_spill_matches_the_grader_when_the_bucket_finishes_empty():
    rows = _cycle(leak_kg=180.0)
    summary = _summary(rows)
    track = hud_overlay.spill_track(rows, summary)
    assert track[-1]["spill_ratio"] == pytest.approx(summary["spillage_ratio"], abs=1.0e-9)


def test_live_spill_equals_the_in_progress_definition_at_every_step():
    rows = _cycle(leak_kg=140.0)
    summary = _summary(rows)
    track = hud_overlay.spill_track(rows, summary)
    carry = int(summary["carry_start_step"])
    for index in range(carry, len(rows)):
        expected = retention_metrics(rows[: index + 1])
        # Recomputing on the truncated prefix can relocate the carry commit,
        # so only compare where the prefix agrees on the reference.
        if int(expected["carry_start_step"]) != carry:
            continue
        assert track[index]["spill_ratio"] == pytest.approx(float(expected["in_progress_spillage_ratio"]), abs=1.0e-9)


def test_spill_is_unset_before_carry_rather_than_zero():
    rows = _cycle(leak_kg=0.0)
    summary = _summary(rows)
    track = hud_overlay.spill_track(rows, summary)
    carry = int(summary["carry_start_step"])
    assert carry > 0
    assert all(entry["spill_ratio"] is None for entry in track[:carry])
    assert all(entry["phase"] == "DIG" for entry in track[:carry])
    assert track[carry]["spill_ratio"] is not None


def test_material_still_held_is_not_counted_as_spilled_live():
    """Ending with load in the bucket: live reads lower than the final verdict.

    The grader counts undelivered material as spilled; an operator gauge does
    not, because the load is still in hand. Both are correct for their purpose
    and the end card carries the official number.
    """

    rows = _cycle(leak_kg=0.0, strand_kg=400.0)
    summary = _summary(rows)
    track = hud_overlay.spill_track(rows, summary)
    assert track[-1]["spill_ratio"] < float(summary["spillage_ratio"])


def test_clean_cycle_reports_no_spill():
    rows = _cycle(leak_kg=0.0)
    summary = _summary(rows)
    track = hud_overlay.spill_track(rows, summary)
    assert track[-1]["spill_ratio"] == pytest.approx(0.0, abs=1.0e-9)


def test_missing_carry_reference_leaves_every_step_unset():
    rows = _cycle(leak_kg=0.0)
    track = hud_overlay.spill_track(
        rows,
        {"carry_start_step": None, "bucket_load_reference_kg": None},
    )
    assert all(entry["spill_ratio"] is None for entry in track)


def test_render_frame_produces_the_requested_size():
    rows = _cycle(leak_kg=120.0)
    summary = _summary(rows)
    track = hud_overlay.spill_track(rows, summary)
    front = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    side = np.random.default_rng(1).integers(0, 255, (540, 960, 3), dtype=np.uint8)
    frame = hud_overlay.render_frame(
        front,
        side,
        side,
        entry=track[-1],
        header="checkpoint 17000  episode 01/10  LEFT truck",
        subheader="execution horizon 8",
        elapsed_s=12.3,
        spill_gate=0.2,
        output_size=(1920, 1080),
    )
    assert frame.shape == (1080, 1920, 3)
    assert frame.dtype == np.uint8


def test_render_frame_handles_the_pre_carry_state():
    rows = _cycle(leak_kg=0.0)
    summary = _summary(rows)
    track = hud_overlay.spill_track(rows, summary)
    small = np.zeros((540, 960, 3), dtype=np.uint8)
    frame = hud_overlay.render_frame(
        np.zeros((1080, 1920, 3), dtype=np.uint8),
        small,
        small,
        entry=track[0],
        header="h",
        subheader="s",
        elapsed_s=0.1,
        spill_gate=0.2,
        output_size=(1920, 1080),
    )
    assert frame.shape == (1080, 1920, 3)


def test_end_card_states_the_verdict():
    base = np.zeros((1080, 1920, 3), dtype=np.uint8)
    card = hud_overlay.render_end_card(
        base,
        {
            "cycle_success": True,
            "final_delivered_mass_kg": 1129.0,
            "spillage_ratio": 0.15,
            "bucket_load_reference_kg": 1330.0,
            "collision_steps": 0,
            "return_completed": True,
        },
        header="checkpoint 17000",
    )
    assert card.shape == base.shape
    assert card.any(), "end card should draw something over the dimmed frame"
