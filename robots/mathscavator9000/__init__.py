"""Standalone Isaac Lab registration for the excavator BC-Transformer task."""

from __future__ import annotations

try:
    import gymnasium as gym
except ModuleNotFoundError:
    gym = None

TASK_ID = "Isaac-Excavator-BC-Transformer-v0"


def register_tasks() -> None:
    if gym is None or TASK_ID in gym.registry:
        return
    gym.register(
        id=TASK_ID,
        entry_point="robots.mathscavator9000.env:ExcavatorDigEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "robots.mathscavator9000.env_cfg:ExcavatorDigEnvCfg",
        },
    )


register_tasks()
