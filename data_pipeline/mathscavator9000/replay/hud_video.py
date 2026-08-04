"""Engine-neutral compositor for the excavator replay HUD."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from robots.mathscavator9000.hydraulics import CYLINDER_PRESSURE_LIMIT_BAR

JOINT_SHORT = ("swing", "boom", "stick", "bucket")
BUCKET_LOAD_GAUGE_MAX_KG = 5_000.0


def _text(frame, text: str, xy: tuple[int, int], scale: float = 0.48, color=(225, 235, 241), thick=1):
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _gauge(frame, x: int, y: int, width: int, label: str, value: float, maximum: float, display: str, color):
    _text(frame, label, (x, y), 0.42, (180, 196, 207))
    _text(frame, display, (x + width - 94, y), 0.42, (242, 246, 248))
    top = y + 8
    cv2.rectangle(frame, (x, top), (x + width, top + 12), (39, 53, 63), 1)
    fraction = min(max(float(value) / max(float(maximum), 1.0e-6), 0.0), 1.0)
    cv2.rectangle(frame, (x + 1, top + 1), (x + 1 + int((width - 2) * fraction), top + 11), color, -1)


def _draw_digital_twin(
    frame: np.ndarray,
    row: dict[str, object],
    side_rgb: np.ndarray,
    top_rgb: np.ndarray,
) -> None:
    """Composite live-model renders and measured joint values."""

    actual = np.asarray([float(row[f"actual_{joint}"]) for joint in JOINT_SHORT], dtype=np.float32)
    target = np.asarray([float(row[f"target_{joint}"]) for joint in JOINT_SHORT], dtype=np.float32)
    for x, image in ((5, side_rgb), (310, top_rgb)):
        rendered = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), (300, 169), interpolation=cv2.INTER_AREA)
        frame[546:715, x : x + 300] = rendered
        cv2.rectangle(frame, (x, 546), (x + 299, 714), (70, 86, 98), 1)

    _text(frame, "LIVE TWIN  /  ACTUAL JOINTS", (620, 566), 0.43, (175, 195, 208))
    _text(frame, "JOINT", (620, 594), 0.35, (140, 160, 173))
    _text(frame, "ACTUAL", (732, 594), 0.35, (140, 160, 173))
    _text(frame, "TARGET", (846, 594), 0.35, (140, 160, 173))
    for index, joint in enumerate(JOINT_SHORT):
        y = 620 + index * 25
        _text(frame, joint.capitalize(), (620, y), 0.40)
        _text(frame, f"{np.degrees(actual[index]):+6.1f} deg", (718, y), 0.38, (242, 246, 248))
        _text(frame, f"{np.degrees(target[index]):+6.1f} deg", (834, y), 0.38, (150, 171, 184))


def render_hud_frame(
    rgb: np.ndarray,
    twin_side_rgb: np.ndarray,
    twin_top_rgb: np.ndarray,
    row: dict[str, object],
    phase: str,
    spill_ratio: float,
    replay_title: str,
    *,
    full_hd: bool = False,
) -> np.ndarray:
    """Render one frame with the same layout used by the PhysX replay."""

    canvas = np.full((720, 1280, 3), (14, 10, 7), dtype=np.uint8)
    camera = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (960, 540), interpolation=cv2.INTER_AREA)
    canvas[:540, :960] = camera
    cv2.rectangle(canvas, (960, 0), (1279, 719), (22, 16, 11), -1)
    cv2.rectangle(canvas, (0, 540), (959, 719), (27, 20, 14), -1)
    colors = {"DIG": (35, 145, 255), "CARRY": (255, 205, 60), "DUMP": (90, 220, 130), "RETURN": (190, 150, 255)}
    cv2.rectangle(canvas, (16, 16), (420, 52), (13, 18, 23), -1)
    _text(canvas, f"{replay_title}  |  {phase}", (28, 41), 0.57, colors[phase], 2)
    _text(canvas, f"t={float(row['time_s']):05.1f}s  step={int(row['step']):03d}", (978, 35), 0.52, thick=2)
    _text(canvas, "ESTIMATED HYDRAULIC LOAD", (978, 70), 0.47, (170, 190, 205))
    pressure = [float(row[f"pressure_{joint}_bar"]) for joint in ("boom", "stick", "bucket")]
    for offset, (name, value, pressure_max) in enumerate(
        zip(("Boom", "Stick", "Bucket"), pressure, CYLINDER_PRESSURE_LIMIT_BAR)
    ):
        _gauge(
            canvas,
            978,
            100 + 55 * offset,
            280,
            name,
            value,
            pressure_max,
            f"{value:6.1f} bar",
            (35, 170, 245),
        )
    mass = float(row["bucket_mass_kg"])
    delivered = float(row["delivered_mass_kg"])
    reaction_kn = float(row["bucket_reaction_force_n"]) / 1000.0
    _text(canvas, "MATERIAL / CYCLE", (978, 280), 0.47, (170, 190, 205))
    _gauge(canvas, 978, 310, 280, "Bucket load", mass, BUCKET_LOAD_GAUGE_MAX_KG, f"{mass:7.0f} kg", (65, 215, 255))
    _gauge(
        canvas,
        978,
        365,
        280,
        "Delivered",
        delivered,
        BUCKET_LOAD_GAUGE_MAX_KG,
        f"{delivered:7.0f} kg",
        (100, 210, 105),
    )
    _gauge(canvas, 978, 420, 280, "Reaction", reaction_kn, 1000.0, f"{reaction_kn:7.1f} kN", (45, 130, 245))
    _gauge(canvas, 978, 475, 280, "Spillage ratio", spill_ratio, 1.0, f"{100 * spill_ratio:6.1f} %", (45, 90, 230))
    _draw_digital_twin(canvas, row, twin_side_rgb, twin_top_rgb)
    _text(canvas, f"STONES  bucket={int(row['load_count'])}  truck={int(row['bed_count'])}", (978, 565), 0.50)
    status = None
    if bool(row["truck_collision"]):
        status = ("TRUCK COLLISION", (35, 35, 198))
    elif bool(row["in_material"]) or float(row["bucket_low_z"]) <= 0.02:
        status = ("GROUND / SOIL CONTACT", (43, 90, 139))
    elif any(value >= 0.99 * limit for value, limit in zip(pressure, CYLINDER_PRESSURE_LIMIT_BAR)):
        status = (
            ("ACTUATOR SATURATED" if bool(row.get("hydraulic_limits_enforced", False)) else "PRESSURE PROXY AT LIMIT"),
            (20, 115, 215),
        )
    if status is not None:
        label, color = status
        cv2.rectangle(canvas, (970, 632), (1270, 704), color, -1)
        _text(canvas, label, (980, 674), 0.43, (255, 255, 255))
    if not full_hd:
        return canvas

    fhd = cv2.resize(canvas, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    native_camera = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (1440, 810), interpolation=cv2.INTER_AREA)
    fhd[:810, :1440] = native_camera
    cv2.rectangle(fhd, (24, 24), (630, 78), (13, 18, 23), -1)
    _text(fhd, f"{replay_title}  |  {phase}", (42, 62), 0.86, colors[phase], 3)
    for x, image in ((8, twin_side_rgb), (465, twin_top_rgb)):
        rendered = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), (450, 254), interpolation=cv2.INTER_AREA)
        fhd[819:1073, x : x + 450] = rendered
        cv2.rectangle(fhd, (x, 819), (x + 449, 1072), (70, 86, 98), 2)
    return fhd


def write_hud_video(
    path: Path,
    encoded_frames: list[bytes],
    encoded_twin_side_frames: list[bytes],
    encoded_twin_top_frames: list[bytes],
    rows: list[dict[str, object]],
    phases: list[str],
    spill: np.ndarray,
    replay_title: str,
    *,
    fps: float,
    full_hd: bool = False,
) -> dict[str, object]:
    """Compose synchronized view bundles and atomically encode an MP4."""

    lengths = {
        len(encoded_frames),
        len(encoded_twin_side_frames),
        len(encoded_twin_top_frames),
        len(rows),
        len(phases),
        len(spill),
    }
    if len(lengths) != 1 or not rows:
        raise ValueError(f"HUD inputs are not synchronized: lengths={sorted(lengths)}")
    temp_path = path.with_name(f".{path.stem}.tmp{path.suffix}")
    output_size = (1920, 1080) if full_hd else (1280, 720)
    writer = None
    frame_dir = path.with_name(f".{path.stem}_frames") if full_hd else None
    if frame_dir is None:
        writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), output_size)
        if not writer.isOpened():
            raise RuntimeError(f"Unable to open video writer: {temp_path}")
    else:
        if frame_dir.exists():
            shutil.rmtree(frame_dir)
        frame_dir.mkdir(parents=True)

    first_delivery = next((index for index, row in enumerate(rows) if int(row["bed_count"]) > 0), len(rows) // 2)
    phase_starts = [0] + [index for index in range(1, len(phases)) if phases[index] != phases[index - 1]]
    contact_indices = set((phase_starts + [len(phases) - 1])[:6])
    contact_frames: list[np.ndarray] = []
    preview = None
    try:
        for index, (jpeg, side_jpeg, top_jpeg, row, phase) in enumerate(
            zip(encoded_frames, encoded_twin_side_frames, encoded_twin_top_frames, rows, phases)
        ):
            decoded = [
                cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_COLOR)
                for value in (jpeg, side_jpeg, top_jpeg)
            ]
            if any(image is None for image in decoded):
                raise RuntimeError(f"Unable to decode captured frame {index}")
            rgb, side_rgb, top_rgb = (cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in decoded)
            frame = render_hud_frame(
                rgb, side_rgb, top_rgb, row, phase, float(spill[index]), replay_title, full_hd=full_hd
            )
            if writer is not None:
                writer.write(frame)
            else:
                frame_path = frame_dir / f"frame_{index:06d}.jpg"
                if not cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 96]):
                    raise RuntimeError(f"Unable to write Full HD frame {frame_path}")
            if index in contact_indices:
                contact_frames.append(cv2.resize(frame, (426, 240), interpolation=cv2.INTER_AREA))
            if index == first_delivery:
                preview = frame.copy()
    finally:
        if writer is not None:
            writer.release()

    if frame_dir is not None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Full HD encoding requires ffmpeg on PATH")
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                f"{float(fps):g}",
                "-i",
                str(frame_dir / "frame_%06d.jpg"),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temp_path),
            ],
            check=True,
        )
        shutil.rmtree(frame_dir)
    os.replace(temp_path, path)

    if preview is not None:
        cv2.imwrite(str(path.with_name("episode_hud_preview.jpg")), preview, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    contact_path = path.with_name("episode_hud_contact_sheet.jpg")
    if contact_frames:
        sheet = np.zeros((488, 1290, 3), dtype=np.uint8)
        for index, frame in enumerate(contact_frames):
            row_index, column = divmod(index, 3)
            y, x = 4 + row_index * 244, 4 + column * 430
            sheet[y : y + 240, x : x + 426] = frame
        cv2.imwrite(str(contact_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

    capture = cv2.VideoCapture(str(path))
    try:
        return {
            "path": str(path),
            "bytes": int(path.stat().st_size),
            "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "contact_sheet": str(contact_path),
        }
    finally:
        capture.release()
