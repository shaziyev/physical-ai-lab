"""Shared deterministic GIF palette, encoding, and verification helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def global_palette(
    frames: list[Image.Image],
    colors: int,
    *,
    sample_count: int = 12,
    reserved_color: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Build one palette from representative frames to avoid per-frame flicker."""

    if not frames:
        raise ValueError("at least one frame is required")
    sample_indices = np.linspace(0, len(frames) - 1, min(sample_count, len(frames)), dtype=np.int64)
    width, height = frames[0].size
    thumbnail_size = (max(1, width // 4), max(1, height // 4))
    contact = Image.new("RGB", (thumbnail_size[0] * len(sample_indices), thumbnail_size[1]))
    for column, index in enumerate(sample_indices):
        contact.paste(
            frames[int(index)].resize(thumbnail_size, Image.Resampling.LANCZOS),
            (column * thumbnail_size[0], 0),
        )
    palette = contact.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    if reserved_color is not None:
        palette_data = palette.getpalette()
        palette_data[-3:] = reserved_color
        palette.putpalette(palette_data)
    return palette


def write_gif(
    frames: list[Image.Image],
    path: Path,
    *,
    duration_ms: int,
    colors: int,
    sample_count: int = 12,
    reserved_color: tuple[int, int, int] | None = None,
) -> None:
    """Encode frames with a shared palette and deterministic loop settings."""

    palette = global_palette(
        frames,
        colors,
        sample_count=sample_count,
        reserved_color=reserved_color,
    )
    quantized = [frame.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG) for frame in frames]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=int(duration_ms),
        loop=0,
        disposal=1,
        optimize=True,
    )


def verify_gif(path: Path, *, expected_frames: int, expected_size: tuple[int, int]) -> dict[str, object]:
    """Validate the published frame count and resolution."""

    with Image.open(path) as image:
        frame_count = int(getattr(image, "n_frames", 1))
        resolution = tuple(image.size)
        duration_ms = int(image.info.get("duration", 0))
    if frame_count != expected_frames:
        raise RuntimeError(f"{path} has {frame_count} frames; expected {expected_frames}")
    if resolution != expected_size:
        raise RuntimeError(f"{path} has resolution {resolution}; expected {expected_size}")
    return {
        "frames": frame_count,
        "resolution": list(resolution),
        "frame_duration_ms": duration_ms,
        "bytes": path.stat().st_size,
    }
