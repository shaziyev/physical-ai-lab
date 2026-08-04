# Unit tests

Unit tests cover one package or behavior boundary at a time. The complete
offline suite currently collects 132 unit cases.

| Suite | Focus | Pytest cases | Catalog |
|---|---|---:|---|
| MathScavator data pipeline | Collection, conversion, phase labels, quality, Replicator appearance, and canonicalization. | 40 | [Cases](data_pipeline/mathscavator9000/README.md) |
| Student BC Transformer | Proprioceptive contracts, dataset layout, cycle phases, and orchestration. | 14 | [Cases](models/mathscavator9000/student_bc_transformer/README.md) |
| Student VLA pi0.5 | Action ensembling, bed tracking, and evaluation HUD. | 21 | [Cases](models/mathscavator9000/student_vla_pi05/README.md) |
| Komatsu HD785 | Layout, kinematics, command limits, and departure motion. | 20 | [Cases](robots/komatsu_hd785/README.md) |
| MathScavator9000 | Scene geometry, pile, hydraulics, sensors, and control contracts. | 31 | [Cases](robots/mathscavator9000/README.md) |
| Unitree G1 | Controller joint and observation contracts. | 2 | [Cases](robots/unitree_g1/README.md) |
| Tool infrastructure | Public asset registry, repository paths, and atomic reports. | 4 | [Cases](tooling/README.md) |

Run all unit tests with optional dependencies skipped when unavailable:

```powershell
python -m pytest tests\unit -q
```
