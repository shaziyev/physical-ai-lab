"""Pure helpers for normalizing Kit keyboard event values across Isaac versions."""

from __future__ import annotations

import numpy as np


def _event_token(value: object) -> str:
    """Return an uppercase enum-like token from an enum member or string."""

    named = getattr(value, "name", None)
    text = str(named if named is not None else value).strip()
    # Depending on the carb/Kit binding, strings may arrive as "A",
    # "KeyboardInput.A", or "carb::input::KeyboardInput::A".
    text = text.rsplit("::", 1)[-1].rsplit(".", 1)[-1]
    return text.upper()


def keyboard_input_name(value: object) -> str:
    """Normalize a keyboard input enum or string to names such as ``W``."""

    return _event_token(value)


def keyboard_event_kind(value: object) -> str:
    """Normalize a keyboard event type to ``press``, ``release``, or ``other``."""

    token = _event_token(value)
    if token in {"KEY_PRESS", "PRESS"}:
        return "press"
    if token in {"KEY_RELEASE", "RELEASE"}:
        return "release"
    return "other"


class TeleopRateSmoother:
    """Acceleration-limit selected teleop joint-rate commands.

    Reversals decelerate to zero before accelerating in the opposite
    direction. Unselected axes pass through unchanged.
    """

    def __init__(
        self,
        acceleration_rad_s2: np.ndarray,
        deceleration_rad_s2: np.ndarray,
        *,
        smoothed_axes: tuple[int, ...] = (0, 1, 2),
    ):
        acceleration = np.asarray(acceleration_rad_s2, dtype=np.float32)
        deceleration = np.asarray(deceleration_rad_s2, dtype=np.float32)
        if acceleration.shape != (4,) or deceleration.shape != (4,):
            raise ValueError(
                "teleop acceleration and deceleration limits must each have shape (4,); "
                f"got {acceleration.shape} and {deceleration.shape}"
            )
        axes = tuple(int(axis) for axis in smoothed_axes)
        if len(set(axes)) != len(axes) or any(axis < 0 or axis >= 4 for axis in axes):
            raise ValueError(f"smoothed_axes must contain unique indexes in [0, 3]; got {axes}")
        if any(acceleration[axis] <= 0.0 or deceleration[axis] <= 0.0 for axis in axes):
            raise ValueError("teleop acceleration and deceleration limits must be positive on smoothed axes")
        self.acceleration = acceleration
        self.deceleration = deceleration
        self.smoothed_axes = axes
        self.rate = np.zeros(4, dtype=np.float32)

    def reset(self) -> None:
        """Clear all stored command velocity."""

        self.rate.fill(0.0)

    @staticmethod
    def _approach(current: float, target: float, maximum_delta: float) -> float:
        delta = float(np.clip(target - current, -maximum_delta, maximum_delta))
        return current + delta

    def update(self, desired_rate_rad_s: np.ndarray, dt: float) -> np.ndarray:
        """Return the next limited four-axis command rate."""

        desired = np.asarray(desired_rate_rad_s, dtype=np.float32)
        if desired.shape != (4,):
            raise ValueError(f"desired teleop rate must have shape (4,); got {desired.shape}")
        if not np.all(np.isfinite(desired)):
            raise ValueError("desired teleop rate contains NaN or infinite values")
        if not np.isfinite(dt) or float(dt) <= 0.0:
            raise ValueError(f"teleop smoothing dt must be positive and finite; got {dt}")

        output = desired.copy()
        for axis in self.smoothed_axes:
            current = float(self.rate[axis])
            target = float(desired[axis])
            reversing = current * target < 0.0
            if reversing:
                # Do not cross zero in the same update. This produces a
                # predictable neutral point instead of a sharp sign change.
                target_for_step = 0.0
                limit = float(self.deceleration[axis])
            elif abs(target) > abs(current):
                target_for_step = target
                limit = float(self.acceleration[axis])
            else:
                target_for_step = target
                limit = float(self.deceleration[axis])
            output[axis] = self._approach(current, target_for_step, limit * float(dt))

        self.rate[:] = output
        return output.copy()
