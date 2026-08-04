"""Video composition helpers for front/left/right policy-camera rollouts."""

from __future__ import annotations

import cv2
import numpy as np


def _as_rgb(frame: np.ndarray, name: str) -> np.ndarray:
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"{name} must be an HWC RGB image; got {image.shape}")
    image = image[..., :3]
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            scale = 255.0 if float(np.nanmax(image)) <= 1.0 else 1.0
            image = np.nan_to_num(image * scale).clip(0, 255).astype(np.uint8)
        else:
            image = image.clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _letterbox_bgr(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    source = _as_rgb(rgb, "frame")
    source_height, source_width = source.shape[:2]
    scale = min(float(width) / source_width, float(height) / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        cv2.cvtColor(source, cv2.COLOR_RGB2BGR),
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )
    canvas = np.full((height, width, 3), (18, 18, 18), dtype=np.uint8)
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas


def _overlay_pip(
    canvas: np.ndarray,
    rgb: np.ndarray,
    *,
    label: str,
    x: int,
    y: int,
    width: int,
    height: int,
) -> None:
    border = 4
    cv2.rectangle(
        canvas,
        (x - border, y - border),
        (x + width + border, y + height + border),
        (238, 238, 238),
        border,
    )
    canvas[y : y + height, x : x + width] = _letterbox_bgr(rgb, width, height)
    label_height = 30
    cv2.rectangle(
        canvas,
        (x, y),
        (x + width, y + label_height),
        (12, 18, 24),
        -1,
    )
    cv2.putText(
        canvas,
        label,
        (x + 10, y + 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )


def compose_multicam_frame(
    front_rgb: np.ndarray,
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    *,
    title: str,
    status: str,
    output_size: tuple[int, int] = (1280, 720),
) -> np.ndarray:
    """Return a BGR video frame with the front view and two labeled PiPs."""

    width, height = (int(value) for value in output_size)
    if width < 640 or height < 360:
        raise ValueError(f"output_size is too small for two PiPs: {output_size}")
    canvas = _letterbox_bgr(front_rgb, width, height)

    pip_width = max(240, int(round(width * 0.25)))
    source = _as_rgb(left_rgb, "left_rgb")
    pip_height = max(1, int(round(pip_width * source.shape[0] / source.shape[1])))
    margin = 18
    pip_y = height - pip_height - margin
    _overlay_pip(
        canvas,
        left_rgb,
        label="LEFT RGB",
        x=margin,
        y=pip_y,
        width=pip_width,
        height=pip_height,
    )
    _overlay_pip(
        canvas,
        right_rgb,
        label="RIGHT RGB",
        x=width - pip_width - margin,
        y=pip_y,
        width=pip_width,
        height=pip_height,
    )

    cv2.rectangle(canvas, (0, 0), (width, 72), (10, 16, 22), -1)
    cv2.putText(
        canvas,
        title,
        (22, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (248, 248, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        status,
        (22, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (145, 218, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas
