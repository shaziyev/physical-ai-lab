"""Build four-column SimReady evidence GIFs for the public assets.

The layout follows NVIDIA Content Agents' public teaser convention:

1. neutral-gray input;
2. authored materials;
3. color-coded rigid bodies plus authoritative USD properties;
4. recorded Isaac/PhysX behavior.

This compositor is intentionally ordinary Python.  Isaac Sim is only required
to regenerate the input captures; Pillow and OpenCV are sufficient to rebuild
the GIFs from existing evidence.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.common.gif_encoding import verify_gif, write_gif  # noqa: E402
from tools.common.paths import ASSET_MEDIA_ROOT  # noqa: E402
from tools.common.reports import write_json_report  # noqa: E402

DEFAULT_OUTPUT = ASSET_MEDIA_ROOT / "gifs" / "simready"
PUBLISHED_OUTPUT = ROOT / "assets" / "simready"
VIEW_NAMES = (
    "azimuth_m045",
    "azimuth_p045",
    "azimuth_p135",
    "elevated_m035",
)
PANEL_WIDTH = 400
PANEL_HEIGHT = 300
TITLE_HEIGHT = 40
HEADER_HEIGHT = 64
FOOTER_HEIGHT = 52
FRAME_WIDTH = PANEL_WIDTH * 4
FRAME_HEIGHT = TITLE_HEIGHT + HEADER_HEIGHT + PANEL_HEIGHT + FOOTER_HEIGHT


ASSETS = {
    "excavator": {
        "display": "MATHWORKS EXCAVATOR",
        "dynamic": ROOT
        / "artifacts"
        / "asset_media"
        / "isaac"
        / "dynamics"
        / "excavator"
        / "excavator_teleop_replay.mp4",
        "physics": ("5 bodies / 5 colliders", "172,520 kg / 4 driven joints"),
        "simulation": ("recorded human teleop", "dig / carry / dump / return"),
    },
    "haul_truck": {
        "display": "KOMATSU HAUL TRUCK",
        "dynamic": ROOT
        / "artifacts"
        / "asset_media"
        / "isaac"
        / "dynamics"
        / "haul_truck"
        / "truck_rig_drive_and_dump.mp4",
        "physics": ("8 bodies / 72 colliders", "51,720 kg / 7 driven joints"),
        "simulation": ("real wheel contact", "settle / drive / steer / dump"),
    },
    "stone": {
        "display": "SIMULATION STONE",
        "dynamic": ROOT / "artifacts" / "asset_media" / "isaac" / "dynamics" / "stone" / "stone_drop_and_settle.mp4",
        "physics": ("1 body / convex hull", "density 2500 kg/m3 / friction 0.90"),
        "simulation": ("real gravity + contact", "drop / impact / settle"),
    },
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--publish", action="store_true", help="Write the tracked GIFs under assets/simready.")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--duration-ms", type=int, default=100)
    parser.add_argument("--colors", type=int, default=256)
    parser.add_argument("--asset", action="append", choices=tuple(ASSETS))
    args = parser.parse_args()
    if args.publish and args.output_dir is not None:
        parser.error("--publish and --output-dir are mutually exclusive")
    args.output_dir = PUBLISHED_OUTPUT if args.publish else (args.output_dir or DEFAULT_OUTPUT)
    if args.frames < 12:
        parser.error("--frames must be at least 12")
    if not 32 <= args.colors <= 256:
        parser.error("--colors must be between 32 and 256")
    return args


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    filename = "segoeuib.ttf" if bold else "segoeui.ttf"
    path = Path("C:/Windows/Fonts") / filename
    if path.is_file():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


FONT_TITLE = _font(19, True)
FONT_HEADER = _font(18, True)
FONT_SUBTITLE = _font(14)
FONT_FOOTER = _font(14)
FONT_STEP = _font(20, True)


def _open_rgb(path: Path) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        return image.convert("RGB")


def _fit(image: Image.Image, size: tuple[int, int], fill=(22, 25, 29)) -> Image.Image:
    target_width, target_height = size
    scale = min(target_width / image.width, target_height / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", size, fill)
    canvas.paste(
        resized,
        ((target_width - resized.width) // 2, (target_height - resized.height) // 2),
    )
    return canvas


def _load_views(asset: str, kind: str) -> list[Image.Image]:
    if kind == "material":
        directory = ASSET_MEDIA_ROOT / "isaac" / asset
    else:
        directory = ASSET_MEDIA_ROOT / "isaac" / "workflow" / asset / kind
    return [_fit(_open_rgb(directory / f"{name}.png"), (PANEL_WIDTH, PANEL_HEIGHT)) for name in VIEW_NAMES]


def _turntable_frame(views: list[Image.Image], frame_index: int, frame_count: int) -> Image.Image:
    # A ping-pong sequence avoids a hard elevated-to-front camera jump at loop.
    sequence = (0, 1, 2, 3, 2, 1, 0)
    progress = frame_index / max(frame_count - 1, 1) * (len(sequence) - 1)
    segment = min(int(progress), len(sequence) - 2)
    fraction = progress - segment
    first = views[sequence[segment]]
    second = views[sequence[segment + 1]]
    # Brief crossfades make the multi-view evidence read as one looping panel.
    blend = min(max((fraction - 0.68) / 0.32, 0.0), 1.0)
    return Image.blend(first, second, blend)


def _video_frames(path: Path, count: int) -> tuple[list[Image.Image], dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {path}")
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if source_frames <= 1 or source_fps <= 0.0:
        raise RuntimeError(f"Invalid video metadata for {path}")
    indices = np.linspace(0, source_frames - 1, count, dtype=np.int64)
    frames: list[Image.Image] = []
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {index} from {path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(_fit(Image.fromarray(rgb), (PANEL_WIDTH, PANEL_HEIGHT)))
    finally:
        capture.release()
    return frames, {
        "source_frames": source_frames,
        "source_fps": source_fps,
        "source_duration_s": source_frames / source_fps,
    }


def _draw_header(
    canvas: Image.Image,
    panel_index: int,
    step: int,
    title: str,
    subtitle: str,
) -> None:
    draw = ImageDraw.Draw(canvas)
    x = panel_index * PANEL_WIDTH
    top = TITLE_HEIGHT
    draw.rectangle((x, top, x + PANEL_WIDTH, top + HEADER_HEIGHT), fill=(17, 20, 24))
    draw.rectangle((x + 16, top + 12, x + 56, top + 52), fill=(32, 172, 210))
    draw.text((x + 36, top + 32), str(step), font=FONT_STEP, anchor="mm", fill=(8, 18, 22))
    draw.text((x + 70, top + 10), title, font=FONT_HEADER, fill=(242, 245, 247))
    draw.text((x + 70, top + 34), subtitle, font=FONT_SUBTITLE, fill=(154, 164, 174))
    if panel_index:
        draw.line((x, TITLE_HEIGHT, x, FRAME_HEIGHT), fill=(55, 61, 68), width=1)


def _draw_footer(
    canvas: Image.Image,
    panel_index: int,
    lines: tuple[str, str],
) -> None:
    draw = ImageDraw.Draw(canvas)
    x = panel_index * PANEL_WIDTH
    top = TITLE_HEIGHT + HEADER_HEIGHT + PANEL_HEIGHT
    draw.rectangle((x, top, x + PANEL_WIDTH, top + FOOTER_HEIGHT), fill=(17, 20, 24))
    draw.text((x + 16, top + 6), lines[0], font=FONT_FOOTER, fill=(220, 225, 230))
    draw.text((x + 16, top + 29), lines[1], font=FONT_FOOTER, fill=(145, 158, 170))


def _compose_frames(asset: str, count: int) -> tuple[list[Image.Image], dict[str, object]]:
    config = ASSETS[asset]
    gray = _load_views(asset, "input_gray")
    material = _load_views(asset, "material")
    physics = _load_views(asset, "physics_bodies")
    dynamic, video_metadata = _video_frames(config["dynamic"], count)

    frames: list[Image.Image] = []
    for index in range(count):
        canvas = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), (12, 15, 18))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (18, TITLE_HEIGHT // 2),
            f"SIMREADY EVIDENCE  /  {config['display']}",
            font=FONT_TITLE,
            anchor="lm",
            fill=(228, 233, 238),
        )
        draw.text(
            (FRAME_WIDTH - 18, TITLE_HEIGHT // 2),
            "ISAAC SIM + PHYSX",
            font=FONT_SUBTITLE,
            anchor="rm",
            fill=(90, 200, 225),
        )

        panels = (
            _turntable_frame(gray, index, count),
            _turntable_frame(material, index, count),
            _turntable_frame(physics, index, count),
            dynamic[index],
        )
        for panel_index, panel in enumerate(panels):
            canvas.paste(
                panel,
                (panel_index * PANEL_WIDTH, TITLE_HEIGHT + HEADER_HEIGHT),
            )

        headers = (
            (1, "INPUT", "neutral gray override"),
            (2, "MATERIAL", "authored USD appearance"),
            (3, "PHYSICS", "rigid-body structure"),
            (4, "SIMULATION", "recorded behavior"),
        )
        for panel_index, (step, title, subtitle) in enumerate(headers):
            _draw_header(canvas, panel_index, step, title, subtitle)

        _draw_footer(canvas, 0, ("source geometry", "same USD / no source edits"))
        _draw_footer(canvas, 1, ("authored materials", "RTX RaytracedLighting"))
        _draw_footer(canvas, 2, config["physics"])
        _draw_footer(canvas, 3, config["simulation"])
        frames.append(canvas)
    return frames, video_metadata


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = args.asset or list(ASSETS)
    manifest: dict[str, object] = {
        "layout": ["input_gray", "authored_material", "physics_bodies", "physx_simulation"],
        "assets": [],
    }
    for asset in selected:
        print(f"[gif] composing {asset}", flush=True)
        frames, video_metadata = _compose_frames(asset, int(args.frames))
        gif_path = output_dir / f"{asset}_simready.gif"
        write_gif(
            frames,
            gif_path,
            duration_ms=int(args.duration_ms),
            colors=int(args.colors),
            sample_count=8,
        )
        verification = verify_gif(
            gif_path,
            expected_frames=int(args.frames),
            expected_size=(FRAME_WIDTH, FRAME_HEIGHT),
        )
        record = {
            "asset": asset,
            "gif": gif_path.resolve().relative_to(ROOT).as_posix(),
            "dynamic_source": ASSETS[asset]["dynamic"].resolve().relative_to(ROOT).as_posix(),
            "video": video_metadata,
            "gif_verification": verification,
        }
        manifest["assets"].append(record)
        print(
            f"[gif] wrote {gif_path.name}: {verification['frames']} frames, "
            f"{verification['bytes'] / (1024 * 1024):.1f} MiB",
            flush=True,
        )

    manifest_path = output_dir / "gif_manifest.json"
    write_json_report(manifest_path, manifest)
    print(f"[gif] wrote {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
