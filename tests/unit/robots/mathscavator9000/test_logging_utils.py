from __future__ import annotations

import logging

from robots.mathscavator9000.logging_utils import GrainDetailLogFilter, install_grain_log_filter


def _record(message: str) -> logging.LogRecord:
    return logging.LogRecord("test", logging.INFO, __file__, 1, message, (), None)


def test_grain_detail_filter_only_removes_grain_enumeration() -> None:
    grain_filter = GrainDetailLogFilter()
    assert not grain_filter.filter(_record("Body names: ['grain_0', 'grain_1']"))
    assert not grain_filter.filter(
        _record("Read '1' mesh prims under path '/World/envs/env_0/grain_2400' with 12 vertices and 20 faces.")
    )
    assert grain_filter.filter(_record("Number of distinct bodies: 3000"))
    assert grain_filter.filter(_record("Read '164' mesh prims under path '/World/envs/env_0/HaulTruck'"))


def test_grain_detail_filter_installation_is_idempotent() -> None:
    install_grain_log_filter()
    install_grain_log_filter()
    logger = logging.getLogger("isaaclab_physx.assets.rigid_object_collection.rigid_object_collection")
    matching = [item for item in logger.filters if item.name == "excavator_grain_detail_filter"]
    assert len(matching) == 1
