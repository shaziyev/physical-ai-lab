"""Train and validate the deployable LiDAR/proprio bed X/Y estimator."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.mathscavator9000.student_vla_pi05.bed_xy_estimator import (
    BED_XY_DOWNSAMPLE,
    BED_XY_IMAGE_DOWNSAMPLE,
    BED_XY_SCALE_M,
    BedXYEstimator,
    normalized_bed_error,
    truth_bed_center_xy_from_group,
)


def _decode_names(values: Any) -> list[str]:
    return [
        value.decode() if isinstance(value, bytes) else str(value)
        for value in values
    ]


class BedXYDataset(Dataset):
    def __init__(self, path: Path, demo_names: list[str]) -> None:
        self.path = path
        self.entries: list[tuple[str, int]] = []
        self.targets: list[np.ndarray] = []
        self._handle: h5py.File | None = None
        with h5py.File(path, "r") as handle:
            for name in demo_names:
                group = handle[f"data/{name}"]
                target = normalized_bed_error(
                    truth_bed_center_xy_from_group(group)
                )
                for index in range(int(group.attrs["num_samples"])):
                    self.entries.append((name, index))
                    self.targets.append(target[index])
        self.target = np.asarray(self.targets, np.float32)

    def _file(self) -> h5py.File:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r", swmr=True)
        return self._handle

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        name, frame = self.entries[index]
        group = self._file()[f"data/{name}"]
        vertical, horizontal = BED_XY_DOWNSAMPLE
        scan = np.asarray(
            group["obs/scan"][
                frame,
                :,
                ::vertical,
                ::horizontal,
            ],
            np.float32,
        )
        proprio = np.asarray(group["obs/proprio"][frame], np.float32)
        images = np.stack(
            [
                np.asarray(
                    group[f"obs/{key}"][
                        frame,
                        ::BED_XY_IMAGE_DOWNSAMPLE,
                        ::BED_XY_IMAGE_DOWNSAMPLE,
                        :,
                    ],
                    np.uint8,
                ).transpose(2, 0, 1)
                for key in ("rgb", "rgb_left", "rgb_right")
            ],
            axis=0,
        ).astype(np.float32) / 255.0
        return (
            torch.from_numpy(scan),
            torch.from_numpy(proprio),
            torch.from_numpy(images),
            torch.from_numpy(self.target[index]),
        )


def _metrics(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict[str, Any]:
    error_m = (prediction - target) * BED_XY_SCALE_M
    absolute = np.abs(error_m)
    radial = np.linalg.norm(error_m, axis=1)
    return {
        "mae_x_m": float(np.mean(absolute[:, 0])),
        "mae_y_m": float(np.mean(absolute[:, 1])),
        "p95_abs_x_m": float(np.percentile(absolute[:, 0], 95)),
        "p95_abs_y_m": float(np.percentile(absolute[:, 1], 95)),
        "radial_mean_m": float(np.mean(radial)),
        "radial_p95_m": float(np.percentile(radial, 95)),
        "radial_max_m": float(np.max(radial)),
    }


@torch.inference_mode()
def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    model.eval()
    loss_fn = nn.SmoothL1Loss()
    losses: list[float] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for scan, proprio, images, target in loader:
        scan = scan.to(device, non_blocking=True)
        proprio = proprio.to(device, non_blocking=True)
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        prediction = model(scan, proprio, images)
        losses.append(float(loss_fn(prediction, target).item()))
        predictions.append(prediction.cpu().numpy())
        targets.append(target.cpu().numpy())
    return (
        float(np.mean(losses)),
        _metrics(np.concatenate(predictions), np.concatenate(targets)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()

    if args.output.exists() or args.report.exists():
        raise FileExistsError("estimator output/report already exists")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    source = args.input.resolve()
    with h5py.File(source, "r") as handle:
        train_names = _decode_names(handle["mask/train"][:])
        valid_names = _decode_names(handle["mask/valid"][:])
    train = BedXYDataset(source, train_names)
    valid = BedXYDataset(source, valid_names)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train,
        shuffle=True,
        drop_last=True,
        **loader_options,
    )
    valid_loader = DataLoader(valid, shuffle=False, **loader_options)
    device = torch.device("cuda")
    model = BedXYEstimator(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1.0e-4,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate * 0.05,
    )
    loss_fn = nn.SmoothL1Loss()
    history: list[dict[str, Any]] = []
    best = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for scan, proprio, images, target in train_loader:
            scan = scan.to(device, non_blocking=True)
            proprio = proprio.to(device, non_blocking=True)
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(scan, proprio, images)
            loss = loss_fn(prediction, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        schedule.step()
        valid_loss, valid_metrics = _evaluate(
            model,
            valid_loader,
            device,
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "valid_loss": valid_loss,
            **valid_metrics,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if valid_loss < best:
            best = valid_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    _, final_metrics = _evaluate(model, valid_loader, device)
    metadata = {
        "contract_version": 2,
        "architecture": (
            "shared_imagenet_resnet18_spatial_6x10_plus_lidar_conv"
        ),
        "input": (
            "normalized_range_and_validity_2x64x512_plus_"
            "front_left_right_rgb320x192_plus_proprio18"
        ),
        "scan_downsample": list(BED_XY_DOWNSAMPLE),
        "image_downsample": BED_XY_IMAGE_DOWNSAMPLE,
        "output": (
            "physical_bed_center_xy_div_10m; "
            "bucket FK is subtracted online"
        ),
        "scale_m": BED_XY_SCALE_M,
        "source": str(source),
        "train_demos": len(train_names),
        "valid_demos": len(valid_names),
        "train_frames": len(train),
        "valid_frames": len(valid),
        "seed": args.seed,
        "best_valid_loss": best,
        "valid_metrics": final_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    torch.save(
        {"model": best_state, "metadata": metadata},
        temporary,
    )
    os.replace(temporary, args.output)
    report = {
        **metadata,
        "history": history,
        "passed": (
            final_metrics["radial_p95_m"] <= 0.25
            and final_metrics["radial_mean_m"] <= 0.12
        ),
        "acceptance": {
            "radial_p95_m_max": 0.25,
            "radial_mean_m_max": 0.12,
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report_temp = args.report.with_name(args.report.name + ".partial")
    report_temp.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(report_temp, args.report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
