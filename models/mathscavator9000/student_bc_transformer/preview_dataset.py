"""Render synchronized front/left/right RGB from a completed student HDF5."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.mathscavator9000.student_bc_transformer.multicam_video import compose_multicam_frame


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--demo", default="demo_0")
    parser.add_argument("--output", required=True)
    parser.add_argument("--contact_sheet", default="")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--video_width", type=int, default=1280)
    parser.add_argument("--video_height", type=int, default=720)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _atomic_target(path: Path, overwrite: bool) -> Path:
    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {path}; pass --overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.stem}.partial{path.suffix}")
    if partial.exists():
        partial.unlink()
    return partial


def main() -> None:
    args = _parser().parse_args()
    dataset = Path(args.dataset).resolve()
    output = Path(args.output).resolve()
    partial_video = _atomic_target(output, bool(args.overwrite))
    if float(args.fps) <= 0:
        raise ValueError("--fps must be positive")

    sheet = Path(args.contact_sheet).resolve() if args.contact_sheet else None
    partial_sheet = _atomic_target(sheet, bool(args.overwrite)) if sheet else None
    writer = cv2.VideoWriter(
        str(partial_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args.fps),
        (int(args.video_width), int(args.video_height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"unable to open video writer: {partial_video}")

    selected_frames: dict[int, np.ndarray] = {}
    try:
        with h5py.File(dataset, "r") as hdf5_file:
            path = f"data/{args.demo}"
            if path not in hdf5_file:
                raise KeyError(f"demonstration does not exist: {path}")
            demo = hdf5_file[path]
            for key in ("rgb", "rgb_left", "rgb_right"):
                if f"obs/{key}" not in demo:
                    raise KeyError(f"{path} is missing obs/{key}")
            count = int(demo.attrs.get("num_samples", len(demo["obs/rgb"])))
            if count <= 0:
                raise ValueError(f"{path} contains no samples")
            side = str(demo.attrs.get("truck_side", "unknown"))
            sheet_indices = {
                0,
                max(0, count // 3),
                max(0, (2 * count) // 3),
                count - 1,
            }
            for index in range(count):
                delivered = float(demo["delivered_mass_kg"][index])
                bucket = float(demo["bucket_mass_kg"][index])
                collisions = int(demo["collision_steps"][index])
                frame = compose_multicam_frame(
                    demo["obs/rgb"][index],
                    demo["obs/rgb_left"][index],
                    demo["obs/rgb_right"][index],
                    title=(
                        f"Student dataset | {args.demo} | "
                        f"front + side RGB | truck {side}"
                    ),
                    status=(
                        f"t={index / float(args.fps):05.1f}s  "
                        f"bucket={bucket:7.1f} kg  "
                        f"delivered={delivered:7.1f} kg  "
                        f"collisions={collisions}"
                    ),
                    output_size=(int(args.video_width), int(args.video_height)),
                )
                writer.write(frame)
                if index in sheet_indices:
                    selected_frames[index] = frame.copy()
    finally:
        writer.release()

    os.replace(partial_video, output)
    if sheet is not None and partial_sheet is not None:
        ordered = [selected_frames[index] for index in sorted(selected_frames)]
        while len(ordered) < 4:
            ordered.append(ordered[-1].copy())
        tile_width = 640
        tile_height = 360
        tiles = [
            cv2.resize(frame, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
            for frame in ordered[:4]
        ]
        contact = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
        if not cv2.imwrite(str(partial_sheet), contact):
            raise RuntimeError(f"unable to write contact sheet: {partial_sheet}")
        os.replace(partial_sheet, sheet)

    print(f"[student-preview] video={output}", flush=True)
    if sheet is not None:
        print(f"[student-preview] contact_sheet={sheet}", flush=True)


if __name__ == "__main__":
    main()
