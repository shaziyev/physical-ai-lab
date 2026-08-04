"""Robomimic encoders and augmentations used by student checkpoints.

Import this module before building or loading a student policy.  Robomimic
serializes class names in checkpoints and discovers these classes through the
base-class registration hooks.
"""

from __future__ import annotations

import robomimic.models.obs_core as ObsCore
import torch
import torch.nn as nn


class ColorCropRandomizer(ObsCore.Randomizer):
    """Color jitter followed by spatial crop for RGB sim-to-real training.

    This is adapted from the previously validated Cosmos BC experiment.  At
    evaluation, color jitter becomes identity and the crop becomes a center
    crop through the child randomizers' standard Robomimic behavior.
    """

    def __init__(
        self,
        input_shape,
        crop_height=176,
        crop_width=304,
        num_crops=1,
        pos_enc=False,
        brightness=0.4,
        contrast=0.4,
        saturation=0.4,
        hue=0.08,
        num_samples=1,
    ):
        super().__init__()
        self.color = ObsCore.ColorRandomizer(
            input_shape,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
            num_samples=num_samples,
        )
        self.crop = ObsCore.CropRandomizer(
            input_shape,
            crop_height=crop_height,
            crop_width=crop_width,
            num_crops=num_crops,
            pos_enc=pos_enc,
        )

    def output_shape_in(self, input_shape=None):
        return self.crop.output_shape_in(self.color.output_shape_in(input_shape))

    def output_shape_out(self, input_shape=None):
        return self.color.output_shape_out(self.crop.output_shape_out(input_shape))

    def forward_in(self, inputs):
        return self.crop.forward_in(self.color.forward_in(inputs))

    def forward_out(self, inputs):
        return self.color.forward_out(self.crop.forward_out(inputs))

    def _forward_in(self, inputs):
        return self.forward_in(inputs)

    def _forward_out(self, inputs):
        return self.forward_out(inputs)

    def _visualize(self, pre_random_input, randomized_input, num_samples_to_visualize=2):
        return None


class RangeImageRandomizer(ObsCore.Randomizer):
    """Conservative normalized range noise and missing-return simulation."""

    def __init__(
        self,
        input_shape,
        noise_std=0.005,
        dropout_prob=0.01,
    ):
        super().__init__()
        if len(input_shape) != 3 or int(input_shape[0]) != 2:
            raise ValueError(
                "RangeImageRandomizer expects [range, validity] CHW input; "
                f"got {input_shape}"
            )
        self.input_shape = tuple(int(value) for value in input_shape)
        self.noise_std = float(noise_std)
        self.dropout_prob = float(dropout_prob)

    def output_shape_in(self, input_shape=None):
        return list(input_shape or self.input_shape)

    def output_shape_out(self, input_shape=None):
        return list(input_shape)

    def _forward_in(self, inputs):
        result = inputs.clone()
        valid = result[..., 1:2, :, :] > 0.5
        if self.noise_std > 0.0:
            noise = torch.randn_like(result[..., 0:1, :, :]) * self.noise_std
            result[..., 0:1, :, :] = torch.where(
                valid,
                (result[..., 0:1, :, :] + noise).clamp(0.0, 1.0),
                result[..., 0:1, :, :],
            )
        if self.dropout_prob > 0.0:
            dropped = (torch.rand_like(result[..., 0:1, :, :]) < self.dropout_prob) & valid
            result[..., 0:1, :, :] = torch.where(
                dropped,
                torch.ones_like(result[..., 0:1, :, :]),
                result[..., 0:1, :, :],
            )
            result[..., 1:2, :, :] = torch.where(
                dropped,
                torch.zeros_like(result[..., 1:2, :, :]),
                result[..., 1:2, :, :],
            )
        return result

    def _forward_out(self, inputs):
        return inputs

    def _visualize(self, pre_random_input, randomized_input, num_samples_to_visualize=2):
        return None


class RangeImageCore(ObsCore.EncoderCore):
    """Small 2-D CNN for depth and cylindrical LiDAR range images."""

    def __init__(
        self,
        input_shape,
        channels=(16, 32, 64),
        feature_dimension=64,
    ):
        super().__init__(input_shape=input_shape)
        if len(input_shape) != 3 or int(input_shape[0]) != 2:
            raise ValueError(
                f"RangeImageCore expects [range, validity] CHW input; got {input_shape}"
            )
        widths = [int(value) for value in channels]
        layers: list[nn.Module] = []
        in_channels = 2
        for out_channels in widths:
            layers.extend(
                (
                    nn.Conv2d(in_channels, out_channels, kernel_size=5, stride=2, padding=2),
                    nn.GroupNorm(num_groups=max(1, min(8, out_channels)), num_channels=out_channels),
                    nn.SiLU(inplace=True),
                )
            )
            in_channels = out_channels
        layers.extend(
            (
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(start_dim=1),
                nn.Linear(in_channels, int(feature_dimension)),
                nn.LayerNorm(int(feature_dimension)),
            )
        )
        self.nets = nn.Sequential(*layers)
        self.feature_dimension = int(feature_dimension)

    def output_shape(self, input_shape):
        return [self.feature_dimension]

    def forward(self, inputs):
        ndim = len(self.input_shape)
        if tuple(inputs.shape[-ndim:]) != tuple(self.input_shape):
            raise ValueError(
                f"RangeImageCore input is {tuple(inputs.shape[-ndim:])}, "
                f"expected {tuple(self.input_shape)}"
            )
        return self.nets(inputs)

    def __repr__(self):
        return (
            f"RangeImageCore(input_shape={tuple(self.input_shape)}, "
            f"feature_dimension={self.feature_dimension})"
        )


def registered_class_names() -> dict[str, str]:
    """A tiny smoke-test hook that does not depend on private registries."""

    return {
        "rgb_randomizer": ColorCropRandomizer.__name__,
        "range_randomizer": RangeImageRandomizer.__name__,
        "range_core": RangeImageCore.__name__,
    }
