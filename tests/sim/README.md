# Simulator smoke tests

This tier is reserved for short, deterministic headless checks that launch
Isaac Sim or PhysX—for example loading the main scene, resetting once, taking
a few bounded actions, and checking observation shapes and finite values.

## Current test cases

None. The offline USD and policy checks do not launch a simulator and remain
under `tests/integration/`.

Do not place training, long rollouts, checkpoint sweeps, or media generation
in this directory. Those are validation workflows rather than unit tests.
