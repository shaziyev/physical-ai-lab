# MathScavator9000 runtime

This package registers the Isaac Lab excavator-loading task and implements its
articulation configuration, hydraulics, sensors, observations, actions, pile,
ramp, and success-related environment state.

- Main USD: [`assets/mathscavator9000/mathscavator9000_runtime.usd`](../../assets/mathscavator9000/mathscavator9000_runtime.usd)
- Learned policies: [`models/mathscavator9000`](../../models/mathscavator9000/README.md)
- Komatsu truck helpers: [`robots/komatsu_hd785`](../komatsu_hd785/README.md)

Importing `robots.mathscavator9000` registers
`Isaac-Excavator-BC-Transformer-v0` with Gymnasium.
