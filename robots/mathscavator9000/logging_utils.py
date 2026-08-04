"""Project-specific filters for excessively verbose Isaac Lab startup logs."""

from __future__ import annotations

import logging

_FILTER_NAME = "excavator_grain_detail_filter"
_NOISY_LOGGERS = (
    "isaaclab_physx.assets.rigid_object_collection.rigid_object_collection",
    "isaaclab.sensors.ray_caster.base_multi_mesh_ray_caster",
)


class GrainDetailLogFilter(logging.Filter):
    """Hide per-grain names and mesh reads while retaining summary messages."""

    def __init__(self) -> None:
        super().__init__(_FILTER_NAME)

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if message.startswith("Body names:") and "'grain_" in message:
            return False
        return not ("mesh prims under path" in message and "/grain_" in message)


def install_grain_log_filter() -> None:
    """Install the filter once on the two Isaac Lab sources that enumerate grains."""

    for logger_name in _NOISY_LOGGERS:
        logger = logging.getLogger(logger_name)
        if not any(getattr(item, "name", None) == _FILTER_NAME for item in logger.filters):
            logger.addFilter(GrainDetailLogFilter())
