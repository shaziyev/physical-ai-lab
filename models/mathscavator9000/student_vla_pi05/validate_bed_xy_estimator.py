"""Validate raw and causal-tracked bed-center perception by held-out episode."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from models.mathscavator9000.student_vla_pi05.bed_xy_estimator import (
    BED_XY_DOWNSAMPLE,
    BED_XY_IMAGE_DOWNSAMPLE,
    BED_XY_SCALE_M,
    BED_XY_TRACKER_WINDOW,
    BedXYTracker,
    load_estimator,
    truth_bed_center_xy_from_group,
)


def _metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = prediction - target
    absolute = np.abs(error)
    radial = np.linalg.norm(error, axis=1)
    return {
        "mae_x_m": float(np.mean(absolute[:, 0])),
        "mae_y_m": float(np.mean(absolute[:, 1])),
        "radial_mean_m": float(np.mean(radial)),
        "radial_p95_m": float(np.percentile(radial, 95)),
        "radial_max_m": float(np.max(radial)),
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--estimator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tracker-window",
        type=int,
        default=BED_XY_TRACKER_WINDOW,
    )
    parser.add_argument("--critical-start-step", type=int, default=80)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device("cuda")
    model, metadata = load_estimator(args.estimator, device=device)
    tracker = BedXYTracker(args.tracker_window)
    raw_all: list[np.ndarray] = []
    tracked_all: list[np.ndarray] = []
    target_all: list[np.ndarray] = []
    raw_critical: list[np.ndarray] = []
    tracked_critical: list[np.ndarray] = []
    target_critical: list[np.ndarray] = []
    episodes = []
    with h5py.File(args.input, "r") as handle:
        names = [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in handle["mask/valid"][:]
        ]
        for name in names:
            group = handle[f"data/{name}"]
            vertical, horizontal = BED_XY_DOWNSAMPLE
            scan = torch.as_tensor(
                np.asarray(
                    group["obs/scan"][
                        :,
                        :,
                        ::vertical,
                        ::horizontal,
                    ],
                    np.float32,
                ),
                device=device,
            )
            proprio = torch.as_tensor(
                np.asarray(group["obs/proprio"], np.float32),
                device=device,
            )
            images = torch.as_tensor(
                np.stack(
                    [
                        np.asarray(
                            group[f"obs/{key}"][
                                :,
                                ::BED_XY_IMAGE_DOWNSAMPLE,
                                ::BED_XY_IMAGE_DOWNSAMPLE,
                                :,
                            ],
                            np.uint8,
                        ).transpose(0, 3, 1, 2)
                        for key in ("rgb", "rgb_left", "rgb_right")
                    ],
                    axis=1,
                ),
                device=device,
                dtype=torch.float32,
            ) / 255.0
            raw = (
                model(scan, proprio, images).cpu().numpy()
                * BED_XY_SCALE_M
            )
            truth = truth_bed_center_xy_from_group(group)
            tracker.reset()
            tracked = np.stack(
                [tracker.update(value) for value in raw],
                axis=0,
            )
            start = min(int(args.critical_start_step), len(raw) - 1)
            raw_all.append(raw)
            tracked_all.append(tracked)
            target_all.append(truth)
            raw_critical.append(raw[start:])
            tracked_critical.append(tracked[start:])
            target_critical.append(truth[start:])
            episodes.append(
                {
                    "demo": name,
                    "truck_side": str(group.attrs["truck_side"]),
                    "raw": _metrics(raw, truth),
                    "tracked": _metrics(tracked, truth),
                    "tracked_critical": _metrics(
                        tracked[start:],
                        truth[start:],
                    ),
                }
            )
    payload = {
        "contract_version": 1,
        "source": str(args.input.resolve()),
        "estimator": str(args.estimator.resolve()),
        "estimator_metadata": metadata,
        "tracker_window": args.tracker_window,
        "critical_start_step": args.critical_start_step,
        "raw_all_frames": _metrics(
            np.concatenate(raw_all),
            np.concatenate(target_all),
        ),
        "tracked_all_frames": _metrics(
            np.concatenate(tracked_all),
            np.concatenate(target_all),
        ),
        "raw_critical_frames": _metrics(
            np.concatenate(raw_critical),
            np.concatenate(target_critical),
        ),
        "tracked_critical_frames": _metrics(
            np.concatenate(tracked_critical),
            np.concatenate(target_critical),
        ),
        "acceptance": {
            "tracked_critical_radial_mean_m_max": 0.12,
            "tracked_critical_radial_p95_m_max": 0.30,
        },
        "episodes": episodes,
    }
    critical = payload["tracked_critical_frames"]
    payload["passed"] = bool(
        critical["radial_mean_m"] <= 0.12
        and critical["radial_p95_m"] <= 0.30
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    temporary.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, args.output)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
