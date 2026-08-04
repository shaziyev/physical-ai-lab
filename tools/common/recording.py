"""Small runtime-neutral helpers shared by Isaac recording commands."""

from __future__ import annotations

from typing import Any


def tensor_value(value: Any) -> Any:
    """Unwrap Isaac's tensor proxy while accepting ordinary Torch tensors."""

    return value.torch if hasattr(value, "torch") else value
