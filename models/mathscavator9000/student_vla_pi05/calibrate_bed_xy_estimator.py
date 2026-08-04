"""Fit train-only side-specific affine calibration for bed-center X/Y."""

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
    load_estimator,
    truth_bed_center_xy_from_group,
)


def _decode(values) -> list[str]:
    return [
        value.decode() if isinstance(value, bytes) else str(value)
        for value in values
    ]


@torch.inference_mode()
def _predict_episode(model, group: h5py.Group) -> np.ndarray:
    vertical, horizontal = BED_XY_DOWNSAMPLE
    scan = torch.as_tensor(
        np.asarray(
            group["obs/scan"][:, :, ::vertical, ::horizontal],
            np.float32,
        ),
        device="cuda",
    )
    proprio = torch.as_tensor(
        np.asarray(group["obs/proprio"], np.float32),
        device="cuda",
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
        device="cuda",
        dtype=torch.float32,
    ) / 255.0
    parts = []
    for start in range(0, len(proprio), 64):
        stop = min(start + 64, len(proprio))
        parts.append(
            model(
                scan[start:stop],
                proprio[start:stop],
                images[start:stop],
            ).cpu().numpy()
            * BED_XY_SCALE_M
        )
    return np.concatenate(parts).astype(np.float32)


def _fit_affine(
    predictions: np.ndarray,
    targets: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack(
        (predictions, np.ones(len(predictions), np.float64))
    )
    regularizer = np.diag((ridge, ridge, 0.0))
    coefficients = np.linalg.solve(
        design.T @ design + regularizer,
        design.T @ targets,
    )
    return (
        coefficients[:2].T.astype(np.float32),
        coefficients[2].astype(np.float32),
    )


def _quadratic_features(values: np.ndarray) -> np.ndarray:
    x = values[:, 0]
    y = values[:, 1]
    return np.column_stack(
        (x, y, x * x, x * y, y * y, np.ones(len(values)))
    )


def _fit_quadratic(
    predictions: np.ndarray,
    targets: np.ndarray,
    ridge: float,
) -> np.ndarray:
    design = _quadratic_features(
        predictions / BED_XY_SCALE_M
    )
    normalized_targets = targets / BED_XY_SCALE_M
    regularizer = np.diag((ridge, ridge, ridge, ridge, ridge, 0.0))
    coefficients = np.linalg.solve(
        design.T @ design + regularizer,
        design.T @ normalized_targets,
    )
    return coefficients.T.astype(np.float32)


def _metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    radial = np.linalg.norm(prediction - target, axis=1)
    return {
        "radial_mean_m": float(np.mean(radial)),
        "radial_p95_m": float(np.percentile(radial, 95)),
        "radial_max_m": float(np.max(radial)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--estimator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--critical-start-step", type=int, default=80)
    parser.add_argument("--ridge", type=float, default=1.0e-3)
    parser.add_argument(
        "--method",
        choices=("affine", "quadratic"),
        default="affine",
    )
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("calibrated output/report already exists")
    model, metadata = load_estimator(args.estimator, device="cuda")
    rows: dict[str, list[tuple[np.ndarray, np.ndarray, str]]] = {
        "left": [],
        "right": [],
    }
    with h5py.File(args.input, "r") as handle:
        for name in _decode(handle["mask/train"][:]):
            group = handle[f"data/{name}"]
            prediction = _predict_episode(model, group)
            start = min(args.critical_start_step, len(prediction) - 1)
            predicted_center = np.median(
                prediction[start:],
                axis=0,
            )
            target_center = truth_bed_center_xy_from_group(group)[0]
            side = str(group.attrs["truck_side"])
            rows[side].append((predicted_center, target_center, name))

    fitted = {}
    for side in ("left", "right"):
        predictions = np.stack([row[0] for row in rows[side]])
        targets = np.stack([row[1] for row in rows[side]])
        if args.method == "affine":
            matrix, bias_m = _fit_affine(
                predictions.astype(np.float64),
                targets.astype(np.float64),
                args.ridge,
            )
            calibrated = predictions @ matrix.T + bias_m
            parameters = {
                "matrix": matrix.tolist(),
                "bias_m": bias_m.tolist(),
            }
            getattr(model, f"{side}_calibration_matrix").copy_(
                torch.as_tensor(matrix, device="cuda")
            )
            getattr(model, f"{side}_calibration_bias").copy_(
                torch.as_tensor(
                    bias_m / BED_XY_SCALE_M,
                    device="cuda",
                )
            )
        else:
            coefficients = _fit_quadratic(
                predictions.astype(np.float64),
                targets.astype(np.float64),
                args.ridge,
            )
            calibrated = (
                _quadratic_features(
                    predictions / BED_XY_SCALE_M
                )
                @ coefficients.T
                * BED_XY_SCALE_M
            )
            parameters = {
                "coefficients_normalized": coefficients.tolist(),
            }
            getattr(
                model,
                f"{side}_polynomial_coefficients",
            ).copy_(
                torch.as_tensor(coefficients, device="cuda")
            )
        fitted[side] = {
            **parameters,
            "before": _metrics(predictions, targets),
            "after": _metrics(calibrated, targets),
            "episodes": len(predictions),
        }

    calibrated_metadata = {
        **metadata,
        "calibration": {
            "source_split": "train",
            "critical_start_step": args.critical_start_step,
            "method": (
                f"side_specific_{args.method}_on_episode_medians"
            ),
            "ridge": args.ridge,
            "fits": fitted,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    torch.save(
        {
            "model": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "metadata": calibrated_metadata,
        },
        temporary,
    )
    os.replace(temporary, args.output)
    report = {
        "source": str(args.input.resolve()),
        "input_estimator": str(args.estimator.resolve()),
        "output_estimator": str(args.output.resolve()),
        "source_split": "train",
        "method": args.method,
        "fits": fitted,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report_temp = args.report.with_name(args.report.name + ".partial")
    report_temp.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(report_temp, args.report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
