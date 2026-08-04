"""Pure configuration parsing and validation helpers shared by CLI scripts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def parse_value(text: str) -> Any:
    """Parse a CLI override as JSON, falling back to the original string."""
    stripped = str(text).strip()
    lower = stripped.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        return stripped


def set_nested_attr(obj: object, dotted_key: str, value: Any) -> None:
    """Set a dotted config attribute, accepting an optional ``env.`` prefix."""
    parts = [part for part in str(dotted_key).split(".") if part]
    if parts and parts[0] == "env":
        parts = parts[1:]
    if not parts:
        raise ValueError(f"Invalid empty override key: {dotted_key!r}")

    target = obj
    for part in parts[:-1]:
        if not hasattr(target, part):
            raise ValueError(f"Unknown override path {dotted_key!r}: missing {part!r}")
        target = getattr(target, part)
    if not hasattr(target, parts[-1]):
        raise ValueError(f"Unknown override key: {dotted_key!r}")
    setattr(target, parts[-1], value)


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """Parse repeatable ``KEY=VALUE`` CLI overrides."""
    overrides: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected --env_override KEY=VALUE, got {item!r}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Expected a non-empty override key, got {item!r}")
        overrides[key] = parse_value(raw_value)
    return overrides


def load_task_config(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a task configuration JSON file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Task config must contain a JSON object: {config_path}")
    if not config.get("gym_task"):
        raise ValueError(f"Task config is missing 'gym_task': {config_path}")
    config.setdefault("register_imports", [])
    config.setdefault("environment", {})
    return config


def validate_fraction(name: str, value: float, *, allow_one: bool = False) -> float:
    """Validate a fraction and return it as a float."""
    number = float(value)
    upper_ok = number <= 1.0 if allow_one else number < 1.0
    if number < 0.0 or not upper_ok:
        bound = "[0, 1]" if allow_one else "[0, 1)"
        raise ValueError(f"{name} must be in {bound}; got {value}")
    return number


def validate_positive(name: str, value: int | float) -> None:
    """Require a strictly positive numeric CLI value."""
    if value <= 0:
        raise ValueError(f"{name} must be positive; got {value}")


def validate_nonnegative(name: str, value: int | float) -> None:
    """Require a non-negative numeric CLI value."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative; got {value}")


def write_json_atomic(path: str | Path, payload: Any) -> None:
    """Write JSON through a temporary sibling and atomically replace the target."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
        text=True,
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temp_name, output_path)
    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise
