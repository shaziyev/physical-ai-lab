"""Deployable RGB/LiDAR/proprio estimator for bed-relative bucket X/Y."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from robots.mathscavator9000.constants import (
    BED_COUNT_CENTER,
    TRUCK_TRANSLATION,
)

BED_XY_SCALE_M = 10.0
BED_XY_DOWNSAMPLE = (4, 4)
BED_XY_IMAGE_DOWNSAMPLE = 1
BED_XY_TRACKER_WINDOW = 250
BASE_STATE_DIM = 18
CLEARANCE_STATE_DIM = 19
BED_XY_STATE_DIM = 21
BED_XY_FEATURE_NAMES = (
    "estimated_bed_center_minus_bucket_x_div_10m",
    "estimated_bed_center_minus_bucket_y_div_10m",
)

_BED_CENTER_LOCAL = np.asarray(BED_COUNT_CENTER, np.float32) - np.asarray(
    TRUCK_TRANSLATION[:2],
    np.float32,
)


class BedXYEstimator(nn.Module):
    """Spatial image/range regressor that is practical at 10 Hz."""

    def __init__(self, *, pretrained: bool = False) -> None:
        super().__init__()
        self.scan_encoder = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=(3, 7), stride=(1, 2), padding=(1, 3)),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)),
            nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 8)),
            nn.Flatten(),
        )
        backbone = resnet18(
            weights=(
                ResNet18_Weights.DEFAULT
                if pretrained
                else None
            )
        )
        # Retain a spatial grid: global-average ResNet features discard the
        # image-location signal needed to distinguish bed-center X/Y.
        self.image_encoder = nn.Sequential(
            *list(backbone.children())[:-2],
            nn.Conv2d(512, 64, kernel_size=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 10)),
            nn.Flatten(),
        )
        self.register_buffer(
            "image_mean",
            torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[
                None, :, None, None
            ],
        )
        self.register_buffer(
            "image_std",
            torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[
                None, :, None, None
            ],
        )
        self.head = nn.Sequential(
            nn.Linear(
                48 * 2 * 8 + 64 * 6 * 10 * 3 + BASE_STATE_DIM,
                512,
            ),
            nn.SiLU(),
            nn.Dropout(p=0.10),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, 2),
        )
        self.register_buffer(
            "left_calibration_matrix",
            torch.eye(2, dtype=torch.float32),
        )
        self.register_buffer(
            "left_calibration_bias",
            torch.zeros(2, dtype=torch.float32),
        )
        self.register_buffer(
            "right_calibration_matrix",
            torch.eye(2, dtype=torch.float32),
        )
        self.register_buffer(
            "right_calibration_bias",
            torch.zeros(2, dtype=torch.float32),
        )
        identity_polynomial = torch.tensor(
            (
                (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            ),
            dtype=torch.float32,
        )
        self.register_buffer(
            "left_polynomial_coefficients",
            identity_polynomial.clone(),
        )
        self.register_buffer(
            "right_polynomial_coefficients",
            identity_polynomial.clone(),
        )

    def forward(
        self,
        scan: torch.Tensor,
        proprio: torch.Tensor,
        images: torch.Tensor,
    ) -> torch.Tensor:
        scan_encoded = self.scan_encoder(scan)
        if images.ndim != 5 or images.shape[1:3] != (3, 3):
            raise ValueError(
                "images must have shape [batch, 3 cameras, 3, H, W]; "
                f"got {images.shape}"
            )
        batch = images.shape[0]
        flattened = images.reshape(
            batch * 3,
            3,
            images.shape[-2],
            images.shape[-1],
        )
        flattened = (flattened - self.image_mean) / self.image_std
        image_encoded = self.image_encoder(flattened).reshape(batch, -1)
        raw = self.head(
            torch.cat((scan_encoded, image_encoded, proprio), dim=-1)
        )
        left_affine = (
            raw @ self.left_calibration_matrix.T
            + self.left_calibration_bias
        )
        right_affine = (
            raw @ self.right_calibration_matrix.T
            + self.right_calibration_bias
        )

        def polynomial(values: torch.Tensor, coefficients) -> torch.Tensor:
            x = values[:, 0]
            y = values[:, 1]
            features = torch.stack(
                (x, y, x * x, x * y, y * y, torch.ones_like(x)),
                dim=1,
            )
            return features @ coefficients.T

        left = polynomial(
            left_affine,
            self.left_polynomial_coefficients,
        )
        right = polynomial(
            right_affine,
            self.right_polynomial_coefficients,
        )
        return torch.where((raw[:, :1] < 0.0), left, right)


@dataclass(frozen=True)
class BedXYEstimate:
    bed_center_xy_m: np.ndarray
    error_xy_m: np.ndarray
    normalized_error_xy: np.ndarray


class BedXYTracker:
    """Causal robust tracker for the static bed center within an episode."""

    def __init__(self, window: int = BED_XY_TRACKER_WINDOW) -> None:
        if int(window) < 1:
            raise ValueError("tracker window must be positive")
        self.window = int(window)
        self._values: deque[np.ndarray] = deque(maxlen=self.window)

    def reset(self) -> None:
        self._values.clear()

    def update(self, bed_center_xy_m: np.ndarray) -> np.ndarray:
        value = np.asarray(bed_center_xy_m, np.float32)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError(f"invalid bed center estimate {value}")
        self._values.append(value.copy())
        return np.median(
            np.stack(tuple(self._values), axis=0),
            axis=0,
        ).astype(np.float32)


def bed_center_from_metadata(attrs: Any) -> np.ndarray:
    """Return physical-world bed center from one episode's truck metadata."""

    translation = np.asarray(
        json.loads(str(attrs["truck_translation_m"])),
        np.float32,
    )
    yaw = np.deg2rad(float(attrs["truck_yaw_deg"]))
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    rotation = np.asarray(((c, -s), (s, c)), np.float32)
    return translation[:2] + rotation @ _BED_CENTER_LOCAL


def bed_center_from_layout(layout: Any) -> np.ndarray:
    return np.asarray(
        layout.local_to_world(_BED_CENTER_LOCAL),
        np.float32,
    )[:2]


def physical_bucket_xy_from_group(group: Any) -> np.ndarray:
    """Recover physical bucket X/Y from stored canonical teacher observations."""

    bucket_xy = np.asarray(group["teacher_obs"][:, 8:10], np.float32)
    bucket_xy *= np.asarray((10.0, 10.0), np.float32)
    if str(group.attrs["truck_side"]).strip().lower() == "right":
        bucket_xy[:, 0] *= -1.0
    return bucket_xy


def truth_bed_error_xy_from_group(group: Any) -> np.ndarray:
    center = bed_center_from_metadata(group.attrs)
    return (center[None, :] - physical_bucket_xy_from_group(group)).astype(
        np.float32
    )


def truth_bed_center_xy_from_group(group: Any) -> np.ndarray:
    center = bed_center_from_metadata(group.attrs)
    count = int(group.attrs["num_samples"])
    return np.broadcast_to(center, (count, 2)).copy().astype(np.float32)


def bucket_xy_from_fk(raw_env: Any) -> np.ndarray:
    """Return physical bucket X/Y from encoder-driven articulation FK."""

    values = raw_env._robot.data.body_pos_w
    values = (
        values.torch()
        if callable(getattr(values, "torch", None))
        else values
    )
    position = torch.as_tensor(values)[:, raw_env._bucket_id, :2]
    origins = raw_env.scene.env_origins[:, :2]
    return (
        position - origins
    ).detach().cpu().numpy().astype(np.float32)


def normalized_bed_error(error_xy_m: np.ndarray | float) -> np.ndarray:
    values = np.asarray(error_xy_m, np.float32)
    return np.clip(
        values / BED_XY_SCALE_M,
        -2.0,
        2.0,
    ).astype(np.float32)


def append_bed_xy_state(
    clearance_state: np.ndarray,
    error_xy_m: np.ndarray,
) -> np.ndarray:
    state = np.asarray(clearance_state, np.float32)
    error = normalized_bed_error(error_xy_m)
    if state.shape[-1] != CLEARANCE_STATE_DIM:
        raise ValueError(
            f"expected {CLEARANCE_STATE_DIM}-D clearance state, "
            f"got {state.shape}"
        )
    if error.shape != (*state.shape[:-1], 2):
        raise ValueError(
            f"bed X/Y shape must be {(*state.shape[:-1], 2)}, "
            f"got {error.shape}"
        )
    return np.concatenate((state, error), axis=-1)


def downsample_scan(scan: torch.Tensor) -> torch.Tensor:
    vertical, horizontal = BED_XY_DOWNSAMPLE
    return scan[..., ::vertical, ::horizontal].contiguous()


def load_estimator(
    path: str | Path,
    *,
    device: str | torch.device,
) -> tuple[BedXYEstimator, dict[str, Any]]:
    checkpoint = torch.load(
        Path(path),
        map_location=device,
        weights_only=False,
    )
    metadata = dict(checkpoint["metadata"])
    if int(metadata.get("contract_version", 0)) != 2:
        raise ValueError("unsupported bed X/Y estimator contract")
    model = BedXYEstimator(pretrained=False).to(device)
    incompatible = model.load_state_dict(
        checkpoint["model"],
        strict=False,
    )
    allowed_missing = {
        "left_calibration_matrix",
        "left_calibration_bias",
        "right_calibration_matrix",
        "right_calibration_bias",
        "left_polynomial_coefficients",
        "right_polynomial_coefficients",
    }
    if (
        set(incompatible.missing_keys) - allowed_missing
        or incompatible.unexpected_keys
    ):
        raise ValueError(
            "incompatible bed X/Y estimator state: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    model.eval()
    return model, metadata


@torch.inference_mode()
def estimate_bed_xy(
    model: BedXYEstimator,
    scan: torch.Tensor,
    proprio: np.ndarray | torch.Tensor,
    rgb: np.ndarray | torch.Tensor,
    rgb_left: np.ndarray | torch.Tensor,
    rgb_right: np.ndarray | torch.Tensor,
    bucket_xy_m: np.ndarray | torch.Tensor,
) -> BedXYEstimate:
    device = next(model.parameters()).device
    scan_tensor = torch.as_tensor(scan, device=device, dtype=torch.float32)
    proprio_tensor = torch.as_tensor(
        proprio,
        device=device,
        dtype=torch.float32,
    )
    image_tensors = []
    for image in (rgb, rgb_left, rgb_right):
        value = torch.as_tensor(image, device=device)
        if value.ndim == 3:
            value = value[None]
        if value.shape[-1] == 3:
            value = value.permute(0, 3, 1, 2)
        if value.shape[1] != 3:
            raise ValueError(f"unexpected RGB shape {value.shape}")
        image_tensors.append(
            value[
                ...,
                ::BED_XY_IMAGE_DOWNSAMPLE,
                ::BED_XY_IMAGE_DOWNSAMPLE,
            ].float()
            / 255.0
        )
    images = torch.stack(image_tensors, dim=1).contiguous()
    if scan_tensor.ndim == 3:
        scan_tensor = scan_tensor[None]
    if proprio_tensor.ndim == 1:
        proprio_tensor = proprio_tensor[None]
    if scan_tensor.shape[1:] == (2, 64, 512):
        scan_tensor = downsample_scan(scan_tensor)
    if scan_tensor.shape[1:] != (2, 16, 128):
        raise ValueError(f"unexpected scan shape {scan_tensor.shape}")
    if proprio_tensor.shape[-1] != BASE_STATE_DIM:
        raise ValueError(f"unexpected proprio shape {proprio_tensor.shape}")
    if images.shape[1:] != (3, 3, 192, 320):
        raise ValueError(f"unexpected estimator image shape {images.shape}")
    normalized_center = model(scan_tensor, proprio_tensor, images)
    center_m = (
        normalized_center.detach().cpu().numpy().astype(np.float32)
        * BED_XY_SCALE_M
    )
    bucket_xy = np.asarray(
        torch.as_tensor(bucket_xy_m).detach().cpu(),
        np.float32,
    )
    if bucket_xy.ndim == 1:
        bucket_xy = bucket_xy[None]
    if bucket_xy.shape != center_m.shape:
        raise ValueError(
            f"bucket X/Y shape {bucket_xy.shape} does not match "
            f"bed center {center_m.shape}"
        )
    error_m = center_m - bucket_xy
    return BedXYEstimate(
        bed_center_xy_m=center_m,
        error_xy_m=error_m,
        normalized_error_xy=normalized_bed_error(error_m),
    )
