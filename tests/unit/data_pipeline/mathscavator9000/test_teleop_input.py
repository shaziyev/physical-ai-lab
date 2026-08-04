"""Tests for Isaac/Kit keyboard event compatibility helpers."""

from __future__ import annotations

from enum import Enum

import numpy as np
import pytest

from data_pipeline.mathscavator9000.teleop.teleop_input import (
    TeleopRateSmoother,
    keyboard_event_kind,
    keyboard_input_name,
)


class FakeInput(Enum):
    W = 1


class FakeEventType(Enum):
    KEY_PRESS = 1
    KEY_RELEASE = 2


def test_keyboard_input_accepts_enum_and_string_bindings() -> None:
    assert keyboard_input_name(FakeInput.W) == "W"
    assert keyboard_input_name("W") == "W"
    assert keyboard_input_name("KeyboardInput.W") == "W"
    assert keyboard_input_name("carb::input::KeyboardInput::W") == "W"


def test_keyboard_event_kind_accepts_enum_and_string_bindings() -> None:
    assert keyboard_event_kind(FakeEventType.KEY_PRESS) == "press"
    assert keyboard_event_kind("KeyboardEventType.KEY_RELEASE") == "release"
    assert keyboard_event_kind("carb::input::KeyboardEventType::KEY_PRESS") == "press"
    assert keyboard_event_kind("KEY_REPEAT") == "other"


def make_smoother() -> TeleopRateSmoother:
    return TeleopRateSmoother(
        np.asarray([1.5, 2.0, 2.0, 1.0], dtype=np.float32),
        np.asarray([3.0, 4.0, 4.0, 1.0], dtype=np.float32),
    )


def test_rate_smoother_limits_acceleration_and_passes_bucket_through() -> None:
    smoother = make_smoother()
    desired = np.asarray([0.65, 0.55, -0.55, -0.55], dtype=np.float32)

    first = smoother.update(desired, 0.1)
    second = smoother.update(desired, 0.1)

    np.testing.assert_allclose(first, [0.15, 0.20, -0.20, -0.55], atol=1.0e-6)
    np.testing.assert_allclose(second, [0.30, 0.40, -0.40, -0.55], atol=1.0e-6)


def test_rate_smoother_stops_faster_on_release() -> None:
    smoother = make_smoother()
    desired = np.asarray([0.65, 0.55, 0.55, 0.0], dtype=np.float32)
    for _ in range(4):
        moving = smoother.update(desired, 0.1)
    assert moving[0] == pytest.approx(0.60)
    assert moving[1] == pytest.approx(0.55)

    released = smoother.update(np.zeros(4, dtype=np.float32), 0.1)
    stopped = smoother.update(np.zeros(4, dtype=np.float32), 0.1)

    np.testing.assert_allclose(released[:3], [0.30, 0.15, 0.15], atol=1.0e-6)
    np.testing.assert_allclose(stopped, np.zeros(4), atol=1.0e-6)


def test_rate_smoother_reversal_passes_through_neutral() -> None:
    smoother = make_smoother()
    positive = np.asarray([0.65, 0.0, 0.0, 0.0], dtype=np.float32)
    negative = -positive
    for _ in range(3):
        smoother.update(positive, 0.1)

    slowing = smoother.update(negative, 0.1)
    neutral = smoother.update(negative, 0.1)
    reversing = smoother.update(negative, 0.1)

    assert slowing[0] == pytest.approx(0.15)
    assert neutral[0] == pytest.approx(0.0)
    assert reversing[0] == pytest.approx(-0.15)


def test_rate_smoother_reset_discards_pending_motion() -> None:
    smoother = make_smoother()
    smoother.update(np.asarray([0.65, 0.55, 0.55, 0.55], dtype=np.float32), 0.1)
    smoother.reset()

    np.testing.assert_array_equal(smoother.rate, np.zeros(4, dtype=np.float32))
