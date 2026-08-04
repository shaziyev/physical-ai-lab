"""Export RGB and depth-control MP4s for the working Cosmos transfer pipeline.

This runs with normal system Python; it does not launch Isaac Sim.  Generated
clips are appearance variants only.  The matching geometry streams remain in
the HDF5 source and are rejoined by :mod:`build_cosmos_dataset`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.mathscavator9000.student_bc_transformer.contracts import DEFAULT_DATASET, POLICY_HZ

DEFAULT_PROMPTS = {
    "overcast": "same excavator worksite, overcast sky, diffuse realistic daylight, wet soil",
    "late_afternoon": "same excavator worksite in realistic late afternoon sunlight, long soft shadows",
    "night_floodlit": "same excavator worksite at night under industrial floodlights, realistic exposure",
    "red_soil": "same excavator worksite with realistic red clay soil, unchanged geometry and machinery",
}


def _resize_frame(frame: np.ndarray, resolution: int) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    if image.size != (resolution, resolution):
        image = image.resize((resolution, resolution), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def _depth_control(depth: np.ndarray, resolution: int) -> np.ndarray:
    """Convert normalized range+validity to stable inverse-depth RGB."""

    normalized_range = np.asarray(depth[:, 0], dtype=np.float32)
    validity = np.asarray(depth[:, 1] > 0.5)
    inverse = np.where(validity, 1.0 / np.maximum(normalized_range, 0.005), 0.0)
    finite = inverse[validity]
    low, high = (
        np.percentile(finite, (2.0, 98.0))
        if finite.size
        else (0.0, 1.0)
    )
    scaled = np.clip((inverse - low) / max(float(high - low), 1.0e-6), 0.0, 1.0)
    gray = (scaled * 255.0).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    return np.stack([_resize_frame(frame, resolution) for frame in rgb])


def _write_mp4(path: Path, frames: np.ndarray, fps: int) -> None:
    import imageio.v2 as imageio

    writer = imageio.get_writer(
        str(path),
        fps=int(fps),
        codec="libx264",
        pixelformat="yuv420p",
        output_params=["-crf", "14", "-preset", "medium"],
        macro_block_size=1,
    )
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Cosmos RGB/depth controls.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--output_dir",
        default=str(Path(__file__).resolve().parent / "cosmos_work" / "controls"),
    )
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if int(args.limit) <= 0 or int(args.stride) <= 0 or int(args.resolution) <= 0:
        raise ValueError("--limit, --stride, and --resolution must be positive")

    destination = Path(args.output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "source_dataset": str(Path(args.dataset).resolve()),
        "resolution": int(args.resolution),
        "fps": int(POLICY_HZ),
        "prompts": DEFAULT_PROMPTS,
        "demos": {},
    }
    with h5py.File(args.dataset, "r") as source:
        train = list(source["mask/train"].asstr()[()])
        selected = train[:: int(args.stride)][: int(args.limit)]
        for index, name in enumerate(selected, start=1):
            output = destination / name
            output.mkdir(parents=True, exist_ok=True)
            vision_path = output / "vision.mp4"
            depth_path = output / "depth.mp4"
            if args.overwrite or not (vision_path.is_file() and depth_path.is_file()):
                demo = source[f"data/{name}"]
                rgb = np.asarray(demo["obs/rgb"])
                rgb_512 = np.stack(
                    [_resize_frame(frame, int(args.resolution)) for frame in rgb]
                )
                depth_512 = _depth_control(
                    np.asarray(demo["obs/depth"]),
                    int(args.resolution),
                )
                _write_mp4(vision_path, rgb_512, POLICY_HZ)
                _write_mp4(depth_path, depth_512, POLICY_HZ)
            manifest["demos"][name] = {
                "vision_path": str(vision_path),
                "depth_control_path": str(depth_path),
                "truck_side": str(source[f"data/{name}"].attrs.get("truck_side", "")),
                "num_samples": int(source[f"data/{name}"].attrs["num_samples"]),
            }
            print(f"[cosmos-export] {index}/{len(selected)} {name}", flush=True)

    # The proven Cosmos-Transfer2.5 driver calls this mapping ``clips``.
    # Keep ``demos`` for the project-local schema and publish both names so
    # the same controls can be consumed without a conversion step.
    manifest["clips"] = manifest["demos"]
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[cosmos-export] wrote {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
