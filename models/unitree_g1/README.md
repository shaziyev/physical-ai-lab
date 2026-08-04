# Unitree G1 models

[`sonic_wbc`](sonic_wbc/) contains the NVIDIA GR00T/SONIC decoupled-WBC neural
policy exports:

- `sonic_wbc/balance.npz` for standing balance;
- `sonic_wbc/walk.npz` for commanded locomotion.

The files contain actor and estimator network tensors, not recorded
trajectories. [`robots/unitree_g1`](../../robots/unitree_g1/README.md) implements
their inference graph and Isaac Lab runtime adapter.
