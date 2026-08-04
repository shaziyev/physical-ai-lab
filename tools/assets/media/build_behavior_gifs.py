"""Build full-frame behavior GIFs from the native Isaac Sim recordings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.common.gif_encoding import verify_gif, write_gif  # noqa: E402
from tools.common.paths import ASSET_MEDIA_ROOT  # noqa: E402
from tools.common.reports import write_json_report  # noqa: E402

DEFAULT_OUTPUT = ASSET_MEDIA_ROOT / "gifs" / "previews"
PUBLISHED_OUTPUT = ROOT / "assets" / "previews"
WIDTH = 1200
HEIGHT = 675
TITLE_COLOR_RGB = (255, 215, 0)
RECORDINGS = {
    "excavator_simulation": ROOT
    / "artifacts"
    / "asset_media"
    / "isaac"
    / "dynamics"
    / "excavator"
    / "excavator_teleop_replay.mp4",
    "haul_truck_simulation": ROOT
    / "artifacts"
    / "asset_media"
    / "isaac"
    / "dynamics"
    / "haul_truck"
    / "truck_rig_drive_and_dump.mp4",
    "stone_simulation": ROOT
    / "artifacts"
    / "asset_media"
    / "isaac"
    / "dynamics"
    / "stone"
    / "stone_drop_and_settle.mp4",
    "unitree_g1_simulation": ROOT
    / "artifacts"
    / "asset_media"
    / "isaac"
    / "dynamics"
    / "unitree_g1"
    / "unitree_g1_wbc_walk.mp4",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--publish", action="store_true", help="Write the tracked GIFs under assets/previews.")
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--duration-ms", type=int, default=90)
    parser.add_argument("--colors", type=int, default=256)
    parser.add_argument("--asset", action="append", choices=tuple(RECORDINGS))
    args = parser.parse_args()
    if args.publish and args.output_dir is not None:
        parser.error("--publish and --output-dir are mutually exclusive")
    args.output_dir = PUBLISHED_OUTPUT if args.publish else (args.output_dir or DEFAULT_OUTPUT)
    if args.frames < 24:
        parser.error("--frames must be at least 24")
    if not 64 <= args.colors <= 256:
        parser.error("--colors must be between 64 and 256")
    return args


def _fit_frame(rgb: np.ndarray) -> Image.Image:
    image = Image.fromarray(rgb)
    image.thumbnail((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (12, 15, 18))
    canvas.paste(image, ((WIDTH - image.width) // 2, (HEIGHT - image.height) // 2))
    return canvas


def _read_frames(path: Path, count: int) -> tuple[list[Image.Image], dict[str, object]]:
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
            frames.append(_fit_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    return frames, {
        "source_frames": source_frames,
        "source_fps": source_fps,
        "source_duration_s": source_frames / source_fps,
    }


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = args.asset or list(RECORDINGS)
    manifest: dict[str, object] = {"recordings": []}
    for name in selected:
        source = RECORDINGS[name]
        print(f"[behavior-gif] sampling {source.name}", flush=True)
        frames, video = _read_frames(source, int(args.frames))
        destination = output_dir / f"{name}.gif"
        write_gif(
            frames,
            destination,
            duration_ms=int(args.duration_ms),
            colors=int(args.colors),
            reserved_color=TITLE_COLOR_RGB,
        )
        verification = verify_gif(
            destination,
            expected_frames=int(args.frames),
            expected_size=(WIDTH, HEIGHT),
        )
        manifest["recordings"].append(
            {
                "asset": name.removesuffix("_simulation"),
                "gif": destination.relative_to(ROOT).as_posix(),
                "dynamic_source": source.relative_to(ROOT).as_posix(),
                "video": video,
                "gif_verification": verification,
            }
        )
        print(
            f"[behavior-gif] wrote {destination.name}: "
            f"{verification['frames']} frames, "
            f"{verification['bytes'] / (1024 * 1024):.1f} MiB",
            flush=True,
        )
    manifest_path = output_dir / "simulation_gif_manifest.json"
    write_json_report(manifest_path, manifest)
    print(f"[behavior-gif] wrote {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
