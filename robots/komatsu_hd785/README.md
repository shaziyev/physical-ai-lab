# Komatsu HD785 runtime

This package contains reusable geometry and runtime helpers for the articulated
haul truck: randomized bed layouts, rig link and joint configuration, steering,
wheel motion, and dump-bed motion.

- Main USD: [`assets/komatsu_hd785/haul_truck_rigged.usda`](../../assets/komatsu_hd785/haul_truck_rigged.usda)
- AutoVLA integration: [`models/komatsu_hd785/autovla_truck`](../../models/komatsu_hd785/autovla_truck/README.md)

The excavator loading environment imports these helpers but remains registered
by [`robots.mathscavator9000`](../mathscavator9000/README.md).

## Spawn and finalize collision geometry

Create the articulation with the shared configuration helper. After the stage
has spawned, finalize its mesh colliders so the dump bed uses an open,
load-bearing signed-distance-field surface instead of a convex shape that fills
the bed's interior:

```python
from isaaclab.assets import Articulation
from robots.komatsu_hd785 import truck_rig

truck = Articulation(
    truck_rig.articulation_cfg("/World/envs/env_.*/HaulTruck")
)
truck_rig.finalize_colliders("/World/envs/env_0/HaulTruck")
```

`finalize_colliders` must run after spawning because the PhysX SDF collision
schema is applied to the composed stage. Runtime helpers in `truck_rig.py`
provide Ackermann steering, wheel-speed conversion, bed-tilt targets, and joint
names shared by simulation and validation tools.

## Rebuild and validate

Run these commands from the repository root:

```powershell
# Verify the committed rig without rewriting it.
python -m tools.assets.author.build_komatsu_hd785_rig --check

# Rebuild the rig intentionally.
python -m tools.assets.author.build_komatsu_hd785_rig --publish

# Run dependency-light structural and kinematic tests.
python -m pytest tests\integration\usd\test_truck_rig.py -q

# Exercise driving, steering, dumping, and collider finalization in Isaac Lab.
isaaclab.bat -p tools\simulation\validate\komatsu_hd785\rig_dynamics.py --device cuda:0
```

See the [SimReady documentation](../../assets/simready/README.md) for visual,
physics, and marble-collision preview regeneration.
