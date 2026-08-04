# MathScavator data pipeline

The MathScavator pipeline turns human or generated behavior into datasets used
by the teacher BC, student BC, and pi0.5 VLA packages.

```text
teleoperation
  -> replay and quality gates
  -> Isaac Mimic or trajectory augmentation
  -> dataset transforms
  -> model training and evaluation
```

| Package | Contents |
|---|---|
| [`teleop`](teleop/) | Keyboard/browser control, recording, input normalization, and retention metrics. |
| [`replay`](replay/) | Reference and HDF5 replay, capture, HUD composition, and environment construction. |
| [`mimic`](mimic/) | Isaac Lab Mimic source export, generation, and completion checks. |
| [`transforms`](transforms/) | HDF5 schema, conversion, augmentation, canonicalization, and action relabeling. |
| [`contracts`](contracts/) | Shared success, reaction-force, and excavation-phase definitions. |
| [`replicator`](replicator/) | Appearance-only lighting presets and a teacher-cycle Replicator recording sample. |

The simulation environment remains in
[`robots/mathscavator9000`](../../robots/mathscavator9000/README.md), while
learned policies remain in [`models/mathscavator9000`](../../models/mathscavator9000/README.md).
