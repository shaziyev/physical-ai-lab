# Robot runtimes

Robot-specific simulation and controller code is grouped by the machine it
controls. Learned weights and model-training workflows live separately under
[`models`](../models/README.md).

| Robot | Runtime responsibility |
|---|---|
| [`mathscavator9000`](mathscavator9000/README.md) | Isaac Lab task registration, excavator dynamics, sensors, and loading environment. |
| [`komatsu_hd785`](komatsu_hd785/README.md) | Truck layout, articulated-rig configuration, steering, wheel, and dump motion helpers. |
| [`unitree_g1`](unitree_g1/README.md) | Isaac Lab articulation adapter and SONIC/WBC inference runtime. |
