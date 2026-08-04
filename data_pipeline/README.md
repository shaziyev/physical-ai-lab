# Data pipelines

This package contains the code between simulation and model training. It
collects demonstrations, checks their quality, replays them in Isaac Lab,
generates augmented episodes, and converts the results into model-ready
datasets. Dataset artifacts themselves live under [`datasets`](../datasets/).

| Package | Responsibility |
|---|---|
| [`common`](common/) | Robot-independent configuration and rollout-recording utilities. |
| [`mathscavator9000`](mathscavator9000/README.md) | MathScavator collection, replay, Mimic, transformation, and task contracts. |

Add another robot package only when that robot has its own collection or
dataset-processing workflow. Cross-robot utilities belong in `common/` only
when they do not import robot-specific code or assume a robot-specific schema.
