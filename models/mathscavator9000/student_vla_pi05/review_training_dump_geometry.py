"""Create a dump-focused visual and geometry audit of random training episodes."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.mathscavator9000.student_bc_transformer.multicam_video import compose_multicam_frame
from robots.komatsu_hd785.truck_layout import TruckLayout
from robots.mathscavator9000.constants import (
    BED_RIM_Z,
    DUMP_POINT,
    TRUCK_LADLE_BED_HI,
    TRUCK_LADLE_BED_LO,
    TRUCK_TRANSLATION,
)

BED_RIM_Z_M = float(BED_RIM_Z)
DUMP_TARGET_Z_M = float(DUMP_POINT[2])
OPEN_BED_CENTER_LOCAL_XY = (
    0.5 * (TRUCK_LADLE_BED_LO + TRUCK_LADLE_BED_HI)
    - np.asarray(TRUCK_TRANSLATION[:2], dtype=np.float32)
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17500)
    return parser


def _names(values: np.ndarray) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ]


def _release_index(group: h5py.Group) -> int:
    obs = np.asarray(group["teacher_obs"], dtype=np.float32)
    mass = np.asarray(group["bucket_mass_kg"], dtype=np.float32)
    over_bed = obs[:, 28] > 0.5
    delta = np.diff(mass, prepend=mass[0])
    for threshold in (-10.0, -1.0):
        indices = np.flatnonzero(
            (delta < threshold) & over_bed & (mass > 100.0)
        )
        if indices.size:
            return int(indices[0])
    delivered = np.asarray(group["delivered_mass_kg"], dtype=np.float32)
    indices = np.flatnonzero(
        (np.diff(delivered, prepend=delivered[0]) > 1.0) & over_bed
    )
    if indices.size:
        return int(indices[0])
    return int(np.argmin(obs[:, 24]))


def _row(group: h5py.Group, name: str) -> dict[str, object]:
    index = _release_index(group)
    obs = np.asarray(group["teacher_obs"][index], dtype=np.float32)
    dump_dx = float(obs[21] * 10.0)
    dump_dy = float(obs[22] * 10.0)
    dump_dz = float(obs[23] * 8.0)
    bucket_z = float(obs[10] * 8.0)
    bucket_low_z = float(obs[14] * 5.0)
    side = str(group.attrs.get("truck_side", "unknown"))
    layout = TruckLayout(
        side=side,
        lateral_offset_m=float(group.attrs["truck_lateral_offset_m"]),
        longitudinal_offset_m=float(group.attrs["truck_longitudinal_offset_m"]),
        yaw_deg=float(group.attrs["truck_yaw_deg"]),
    )
    bed_center_xy = layout.local_to_world(
        np.asarray(
            [
                OPEN_BED_CENTER_LOCAL_XY[0],
                OPEN_BED_CENTER_LOCAL_XY[1],
                0.0,
            ],
            dtype=np.float32,
        )
    )[:2]
    # teacher_obs is canonical-left, including right-side demonstrations.
    if side == "right":
        bed_center_xy[0] *= -1.0
    bucket_xy = np.asarray([obs[8] * 10.0, obs[9] * 10.0])
    return {
        "demo": name,
        "truck_side": side,
        "release_frame": index,
        "release_time_s": index / 10.0,
        "bucket_center_z_m": bucket_z,
        "bucket_low_z_m": bucket_low_z,
        "bucket_center_minus_privileged_reference_z_m": (
            bucket_z - DUMP_TARGET_Z_M
        ),
        "bucket_low_clearance_above_rim_m": bucket_low_z - BED_RIM_Z_M,
        "privileged_reference_delta_xyz_m": [dump_dx, dump_dy, dump_dz],
        "horizontal_offset_to_privileged_reference_m": float(
            np.hypot(dump_dx, dump_dy)
        ),
        "distance_to_privileged_reference_m": float(
            np.sqrt(dump_dx**2 + dump_dy**2 + dump_dz**2)
        ),
        "horizontal_offset_to_bed_center_m": float(
            np.linalg.norm(bucket_xy - bed_center_xy)
        ),
        "bucket_mass_kg": float(group["bucket_mass_kg"][index]),
        "final_delivered_mass_kg": float(group["delivered_mass_kg"][-1]),
    }


def _summary(rows: list[dict[str, object]]) -> dict[str, object]:
    keys = (
        "bucket_center_z_m",
        "bucket_low_z_m",
        "bucket_center_minus_privileged_reference_z_m",
        "bucket_low_clearance_above_rim_m",
        "horizontal_offset_to_privileged_reference_m",
        "distance_to_privileged_reference_m",
        "horizontal_offset_to_bed_center_m",
    )
    result: dict[str, object] = {"num_episodes": len(rows)}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows])
        result[key] = {
            "mean": float(values.mean()),
            "p05": float(np.percentile(values, 5)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
        }
    return result


def main() -> None:
    args = _parser().parse_args()
    if args.count <= 0:
        raise ValueError("--count must be positive")
    dataset = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_rows: list[dict[str, object]] = []
    all_rows: list[dict[str, object]] = []
    tiles: list[np.ndarray] = []
    with h5py.File(dataset, "r") as hdf5_file:
        mask_path = f"mask/{args.split}"
        if mask_path not in hdf5_file:
            raise KeyError(f"missing split: {mask_path}")
        split_names = _names(hdf5_file[mask_path][...])
        if args.count > len(split_names):
            raise ValueError("--count exceeds the selected split")
        selected = random.Random(args.seed).sample(split_names, args.count)

        for name in split_names:
            all_rows.append(_row(hdf5_file["data"][name], name))

        for name in selected:
            group = hdf5_file["data"][name]
            row = _row(group, name)
            selected_rows.append(row)
            index = int(row["release_frame"])
            frame = compose_multicam_frame(
                group["obs/rgb"][index],
                group["obs/rgb_left"][index],
                group["obs/rgb_right"][index],
                title=(
                    f"{name}  {str(row['truck_side']).upper()}  "
                    f"teacher release at t={float(row['release_time_s']):.1f}s"
                ),
                status=(
                    f"bucket low/rim={float(row['bucket_low_clearance_above_rim_m']):.2f}m  "
                    f"bucket center z={float(row['bucket_center_z_m']):.2f}m"
                ),
                output_size=(640, 360),
            )
            image_path = output_dir / f"{name}_dump.jpg"
            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError(f"unable to write {image_path}")
            tiles.append(frame)

    columns = 2
    rows_needed = int(np.ceil(len(tiles) / columns))
    blank = np.zeros_like(tiles[0])
    while len(tiles) < rows_needed * columns:
        tiles.append(blank.copy())
    montage = np.vstack(
        [
            np.hstack(tiles[row * columns : (row + 1) * columns])
            for row in range(rows_needed)
        ]
    )
    montage_path = output_dir / "random10_dump_montage.jpg"
    if not cv2.imwrite(str(montage_path), montage):
        raise RuntimeError(f"unable to write {montage_path}")

    report = {
        "dataset": str(dataset),
        "split": args.split,
        "seed": args.seed,
        "selected_demo_names": [row["demo"] for row in selected_rows],
        "configured_bed_rim_z_m": BED_RIM_Z_M,
        "privileged_dump_reference_z_m": DUMP_TARGET_Z_M,
        "privileged_dump_reference_note": (
            "observation/reference feature only; not a desired bucket-center "
            "pose and not a teacher-quality metric"
        ),
        "release_definition": (
            "first >10 kg bucket-mass decline while loaded and over bed; "
            "fallbacks use >1 kg decline, delivery onset, then closest target"
        ),
        "selected_summary": _summary(selected_rows),
        "training_split_summary": _summary(all_rows),
        "selected_episodes": selected_rows,
    }
    report_path = output_dir / "dump_geometry_report.json"
    temporary = report_path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, report_path)
    print(f"[dump-review] montage={montage_path}")
    print(f"[dump-review] report={report_path}")


if __name__ == "__main__":
    main()
