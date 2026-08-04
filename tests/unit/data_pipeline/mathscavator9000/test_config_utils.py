from __future__ import annotations

import pytest

from data_pipeline.common.config_utils import parse_overrides, set_nested_attr, validate_fraction


class _Nested:
    def __init__(self) -> None:
        self.value = 1


class _Config:
    def __init__(self) -> None:
        self.nested = _Nested()


def test_config_overrides_are_typed_and_validated() -> None:
    overrides = parse_overrides(["env.nested.value=3", "enabled=true", 'name="demo"'])
    assert overrides == {"env.nested.value": 3, "enabled": True, "name": "demo"}
    config = _Config()
    set_nested_attr(config, "env.nested.value", 7)
    assert config.nested.value == 7
    with pytest.raises(ValueError):
        set_nested_attr(config, "env.missing.value", 1)
    with pytest.raises(ValueError):
        validate_fraction("fraction", 1.0)
