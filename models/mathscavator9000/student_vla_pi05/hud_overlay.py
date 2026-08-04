"""Telemetry overlay for recorded pi0.5 excavator rollouts.

The bucket load is a directly measured per-step quantity, so it can be drawn
live. Spill cannot: the carry-referenced spill formula divides by the bucket
load at the instant the machine commits to carrying, and that instant is only
resolvable once the first delivery is known, i.e. after the episode ends. So
frames are buffered during the rollout and the overlay is rendered afterwards,
which also guarantees the number burned into the video is the same number the
grader reports rather than a second, causal approximation that would disagree.

Two spill quantities exist and they are not interchangeable:

``in_progress`` (drawn live)
    ``(load_ref - bucket_now - delivered_since_carry) / load_ref``. Material
    still in the bucket counts as held, not lost. This is what an operator
    would read off a gauge mid-cycle.

``final`` (drawn on the end card)
    ``1 - delivered_since_carry / load_ref``. Anything not in the bed when the
    episode ends is spilled, including material still sitting in the bucket.

They converge whenever the bucket finishes empty. When they do not, the episode
ended holding material and the end card is the number that counts.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import cv2
import numpy as np

BUCKET_LOAD_GAUGE_MAX_KG = 5_000.0
DELIVERED_GAUGE_MAX_KG = 2_000.0

PANEL_BG = (20, 26, 32)
PANEL_EDGE = (58, 74, 88)
TEXT = (232, 240, 245)
TEXT_DIM = (150, 170, 184)
GOOD = (130, 220, 150)
WARN = (70, 195, 245)
BAD = (72, 84, 242)
LOAD_COLOR = (215, 180, 95)


def _text(
    frame: np.ndarray,
    value: str,
    xy: tuple[int, int],
    scale: float = 0.62,
    color: tuple[int, int, int] = TEXT,
    thick: int = 1,
) -> None:
    cv2.putText(
        frame,
        value,
        xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thick,
        cv2.LINE_AA,
    )


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"expected an HWC RGB image; got {image.shape}")
    image = image[..., :3]
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            scale = 255.0 if float(np.nanmax(image)) <= 1.0 else 1.0
            image = np.nan_to_num(image * scale).clip(0, 255).astype(np.uint8)
        else:
            image = image.clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2BGR)


def _letterbox(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    source = _as_bgr(rgb)
    source_height, source_width = source.shape[:2]
    scale = min(float(width) / source_width, float(height) / source_height)
    new_width = max(1, int(round(source_width * scale)))
    new_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        source,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )
    canvas = np.full((height, width, 3), (16, 16, 16), dtype=np.uint8)
    x = (width - new_width) // 2
    y = (height - new_height) // 2
    canvas[y : y + new_height, x : x + new_width] = resized
    return canvas


def _panel(frame: np.ndarray, x: int, y: int, width: int, height: int) -> None:
    """Draw a translucent backing so telemetry stays legible over any scene."""

    region = frame[y : y + height, x : x + width]
    overlay = np.full(region.shape, PANEL_BG, dtype=np.uint8)
    cv2.addWeighted(overlay, 0.78, region, 0.22, 0.0, dst=region)
    cv2.rectangle(frame, (x, y), (x + width, y + height), PANEL_EDGE, 1)


def _gauge(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    *,
    label: str,
    display: str,
    fraction: float | None,
    color: tuple[int, int, int],
    marker: float | None = None,
) -> None:
    _text(frame, label, (x, y), 0.52, TEXT_DIM)
    text_size = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.66, 2)[0]
    _text(frame, display, (x + width - text_size[0], y + 2), 0.66, color, 2)
    top = y + 16
    cv2.rectangle(frame, (x, top), (x + width, top + 18), (44, 58, 70), 1)
    if fraction is not None:
        filled = int((width - 2) * min(max(float(fraction), 0.0), 1.0))
        if filled > 0:
            cv2.rectangle(
                frame,
                (x + 1, top + 1),
                (x + 1 + filled, top + 17),
                color,
                -1,
            )
    if marker is not None:
        mx = x + 1 + int((width - 2) * min(max(float(marker), 0.0), 1.0))
        cv2.line(frame, (mx, top - 3), (mx, top + 21), (245, 245, 245), 1)


def _pip(
    canvas: np.ndarray,
    rgb: np.ndarray,
    *,
    label: str,
    x: int,
    y: int,
    width: int,
    height: int,
) -> None:
    cv2.rectangle(
        canvas,
        (x - 3, y - 3),
        (x + width + 3, y + height + 3),
        (215, 222, 228),
        3,
    )
    canvas[y : y + height, x : x + width] = _letterbox(rgb, width, height)
    cv2.rectangle(canvas, (x, y), (x + width, y + 30), (12, 18, 24), -1)
    _text(canvas, label, (x + 10, y + 21), 0.55, (240, 244, 247))


def spill_track(
    samples: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return per-step telemetry including the live carry-referenced spill.

    Returns one entry per sample. ``spill_ratio`` is ``None`` before the carry
    reference exists, because dividing by a load the machine has not committed
    to carrying yet would be meaningless, not zero.
    """

    masses = [max(float(s.get("bucket_mass_kg", 0.0)), 0.0) for s in samples]
    delivered = [max(float(s.get("delivered_mass_kg", 0.0)), 0.0) for s in samples]
    carry_raw = summary.get("carry_start_step")
    load_reference = summary.get("bucket_load_reference_kg")

    carry: int | None = None
    if carry_raw is not None and load_reference is not None:
        carry = int(carry_raw)
        if not 0 <= carry < len(samples) or float(load_reference) <= 1.0e-6:
            carry = None

    track: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        entry: dict[str, Any] = {
            "bucket_mass_kg": masses[index],
            "delivered_mass_kg": delivered[index],
            "collision_steps": int(float(sample.get("collision_steps", 0.0))),
            "clearance": float(sample.get("clearance", 0.0)),
            "carry_started": bool(carry is not None and index >= carry),
            "spill_ratio": None,
            "spill_mass_kg": None,
            "load_reference_kg": (
                float(load_reference) if carry is not None else None
            ),
        }
        if carry is not None and index >= carry:
            reference = float(load_reference)
            retained = max(delivered[index] - delivered[carry], 0.0)
            lost = reference - masses[index] - retained
            entry["spill_mass_kg"] = max(lost, 0.0)
            entry["spill_ratio"] = min(max(lost / reference, 0.0), 1.0)
        entry["phase"] = _phase_label(entry)
        track.append(entry)
    return track


def _phase_label(entry: Mapping[str, Any]) -> str:
    if not bool(entry.get("carry_started", False)):
        return "DIG"
    if float(entry.get("bucket_mass_kg", 0.0)) > 1.0:
        return "CARRY"
    if float(entry.get("delivered_mass_kg", 0.0)) > 0.0:
        return "RETURN"
    return "CARRY"


def render_frame(
    front_rgb: np.ndarray,
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    *,
    entry: Mapping[str, Any],
    header: str,
    subheader: str,
    elapsed_s: float,
    spill_gate: float | None,
    output_size: tuple[int, int],
) -> np.ndarray:
    width, height = (int(v) for v in output_size)
    canvas = _letterbox(front_rgb, width, height)

    bar_height = 78
    region = canvas[0:bar_height, 0:width]
    cv2.addWeighted(
        np.full(region.shape, (12, 16, 21), dtype=np.uint8),
        0.82,
        region,
        0.18,
        0.0,
        dst=region,
    )
    _text(canvas, header, (28, 34), 0.78, TEXT, 2)
    _text(canvas, subheader, (28, 62), 0.56, TEXT_DIM)
    clock = f"t = {elapsed_s:05.1f} s"
    clock_width = cv2.getTextSize(clock, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)[0][0]
    _text(canvas, clock, (width - clock_width - 28, 46), 0.72, TEXT, 2)

    panel_x, panel_y = 28, bar_height + 22
    panel_w, panel_h = 420, 306
    _panel(canvas, panel_x, panel_y, panel_w, panel_h)
    inner_x = panel_x + 22
    inner_w = panel_w - 44

    bucket_kg = float(entry["bucket_mass_kg"])
    _gauge(
        canvas,
        inner_x,
        panel_y + 38,
        inner_w,
        label="BUCKET LOAD",
        display=f"{bucket_kg:,.0f} kg",
        fraction=bucket_kg / BUCKET_LOAD_GAUGE_MAX_KG,
        color=LOAD_COLOR,
    )

    spill_ratio = entry["spill_ratio"]
    if spill_ratio is None:
        spill_color = TEXT_DIM
        spill_display = "-- pre-carry"
        spill_fraction = None
    else:
        gate = float(spill_gate) if spill_gate is not None else 1.0
        spill_color = GOOD if float(spill_ratio) < gate else BAD
        spill_display = (
            f"{float(spill_ratio) * 100.0:4.1f}%  "
            f"{float(entry['spill_mass_kg']):,.0f} kg"
        )
        spill_fraction = float(spill_ratio)
    _gauge(
        canvas,
        inner_x,
        panel_y + 116,
        inner_w,
        label="SPILL  (from carry start)",
        display=spill_display,
        fraction=spill_fraction,
        color=spill_color,
        marker=spill_gate,
    )

    delivered_kg = float(entry["delivered_mass_kg"])
    _gauge(
        canvas,
        inner_x,
        panel_y + 194,
        inner_w,
        label="DELIVERED TO BED",
        display=f"{delivered_kg:,.0f} kg",
        fraction=delivered_kg / DELIVERED_GAUGE_MAX_KG,
        color=GOOD,
    )

    footer_y = panel_y + 268
    collisions = int(entry["collision_steps"])
    _text(canvas, f"PHASE  {entry['phase']}", (inner_x, footer_y), 0.54, TEXT)
    contact_color = GOOD if collisions == 0 else BAD
    contact = f"BED CONTACT  {collisions}"
    contact_width = cv2.getTextSize(contact, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)[0][0]
    _text(
        canvas,
        contact,
        (inner_x + inner_w - contact_width, footer_y),
        0.54,
        contact_color,
    )

    pip_w = 424
    pip_h = int(round(pip_w * 9 / 16))
    pip_y = height - pip_h - 30
    _pip(
        canvas,
        left_rgb,
        label="LEFT CAB CAM",
        x=30,
        y=pip_y,
        width=pip_w,
        height=pip_h,
    )
    _pip(
        canvas,
        right_rgb,
        label="RIGHT CAB CAM",
        x=width - pip_w - 30,
        y=pip_y,
        width=pip_w,
        height=pip_h,
    )
    return canvas


def render_end_card(
    base: np.ndarray,
    summary: Mapping[str, Any],
    *,
    header: str,
) -> np.ndarray:
    """Dim the last frame and state the grader's verdict for the episode."""

    canvas = base.copy()
    height, width = canvas.shape[:2]
    cv2.addWeighted(
        np.zeros_like(canvas),
        0.72,
        canvas,
        0.28,
        0.0,
        dst=canvas,
    )
    # Opaque backing. The card is drawn over the last live frame, which still
    # carries the telemetry panel and its gauges; dimming alone left the two
    # sets of text overlapping and neither legible.
    card_x, card_y = 60, 96
    card_w = min(1040, width - 2 * card_x)
    card_h = min(500, height - card_y - 60)
    cv2.rectangle(
        canvas,
        (card_x, card_y),
        (card_x + card_w, card_y + card_h),
        PANEL_BG,
        -1,
    )
    cv2.rectangle(
        canvas,
        (card_x, card_y),
        (card_x + card_w, card_y + card_h),
        PANEL_EDGE,
        1,
    )

    cycle = bool(summary.get("cycle_success", False))
    verdict = "CYCLE SUCCESS" if cycle else "CYCLE FAILED"
    color = GOOD if cycle else BAD
    _text(canvas, header, (card_x + 34, card_y + 54), 0.78, TEXT_DIM, 2)
    _text(canvas, verdict, (card_x + 34, card_y + 140), 1.7, color, 4)
    cv2.line(
        canvas,
        (card_x + 34, card_y + 172),
        (card_x + card_w - 34, card_y + 172),
        PANEL_EDGE,
        1,
    )

    spill = summary.get("spillage_ratio")
    rows = [
        ("delivered", f"{float(summary.get('final_delivered_mass_kg', 0.0)):,.0f} kg"),
        (
            "spill (final)",
            "n/a" if spill is None else f"{float(spill) * 100.0:.1f}%",
        ),
        (
            "carry reference",
            "n/a"
            if summary.get("bucket_load_reference_kg") is None
            else f"{float(summary['bucket_load_reference_kg']):,.0f} kg",
        ),
        ("bed contact steps", f"{int(summary.get('collision_steps', 0))}"),
        ("return completed", "yes" if summary.get("return_completed") else "no"),
    ]
    for index, (label, value) in enumerate(rows):
        y = card_y + 214 + index * 46
        _text(canvas, label, (card_x + 38, y), 0.68, TEXT_DIM)
        _text(canvas, value, (card_x + 470, y), 0.68, TEXT, 2)
    return canvas
