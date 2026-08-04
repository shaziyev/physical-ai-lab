"""OpenPI transforms for the final 21-D Phase-3 excavator policy."""

from __future__ import annotations

import dataclasses

import einops
import numpy as np
from openpi import transforms
from openpi.models import model as _model

ACTION_DIM = 4
STATE_DIM = 21


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"expected a three-dimensional image, got {image.shape}")
    if image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
        image = einops.rearrange(image, "c h w -> h w c")
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).clip(0, 255).astype(np.uint8)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    if image.shape[-1] != 3:
        raise ValueError(f"expected one or three image channels, got {image.shape}")
    return image


def make_student_excavator_phase3_example() -> dict:
    image = np.zeros((192, 320, 3), dtype=np.uint8)
    return {
        "observation/state": np.zeros(STATE_DIM, dtype=np.float32),
        "observation/image": image,
        "observation/image_left": image.copy(),
        "observation/image_right": image.copy(),
        "prompt": "load one scoop of soil into the haul truck",
    }


@dataclasses.dataclass(frozen=True)
class StudentExcavatorPhase3Inputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        images = {
            "base_0_rgb": _parse_image(data["observation/image"]),
            "left_wrist_0_rgb": _parse_image(data["observation/image_left"]),
            "right_wrist_0_rgb": _parse_image(data["observation/image_right"]),
        }
        shapes = {value.shape[:2] for value in images.values()}
        if len(shapes) != 1:
            raise ValueError(f"camera resolution mismatch: {shapes}")
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape[-1] != STATE_DIM:
            raise ValueError(f"expected {STATE_DIM}-D state, got {state.shape}")
        result = {
            "state": state,
            "image": images,
            "image_mask": {key: np.True_ for key in images},
        }
        if "actions" in data:
            result["actions"] = np.asarray(
                data["actions"],
                dtype=np.float32,
            )
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class StudentExcavatorPhase3Outputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :ACTION_DIM])}
