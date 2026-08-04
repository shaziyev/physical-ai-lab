# Task presets

Task presets are project-owned JSON files consumed by the Python launchers.
Isaac Sim does not read them directly. A launcher uses a preset to import the
robot package, select its registered Gym task, apply shared environment
overrides, and then create the Isaac Lab environment.

```text
JSON preset
  -> repository launcher
  -> Gym task registration
  -> Isaac Lab environment configuration
  -> Isaac Sim
```

## Available tasks

| Preset | Purpose |
|---|---|
| [`mathscavator9000/loading.json`](mathscavator9000/loading.json) | MathScavator digging, loading, replay, collection, and evaluation environment. |

Single-robot presets belong under the robot name. When a scenario coordinates
multiple machines, place it under `multi_robot/` instead of assigning it to one
robot.

## Schema

| Field | Meaning |
|---|---|
| `name` | Repository-facing task-preset name. |
| `gym_task` | Gym ID registered by the robot package. |
| `register_imports` | Python packages imported to register the Gym task. |
| `environment.default_overrides` | Shared overrides applied to the Isaac Lab environment configuration. |

Command-line `--env_override` values are applied after these defaults and take
precedence for an individual run.
