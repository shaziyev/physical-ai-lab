# OpenPI integration

This directory contains the smallest repository-owned extension needed to
train and serve the selected Phase-3 pi0.5 excavator policy with the pinned
external OpenPI checkout.

| File | Role |
|---|---|
| `student_excavator_phase3_policy.py` | Maps three RGB images plus the 21-D excavator state into OpenPI inputs and returns the first four physical action dimensions. |
| `student_excavator_phase3_config.py` | Defines the pi0.5 LoRA model, dataset transforms, optimizer schedule, and policy metadata used by checkpoint 17,000. |
| `train_accum.py` | OpenPI training entry point with memory-efficient gradient accumulation and optional held-out validation. |

`install_openpi_integration.py` copies the policy and configuration modules
into OpenPI and adds one registry entry. `train_accum.py` runs from this
repository and imports the rest of OpenPI normally; OpenPI itself is not
vendored.

From the repository root, verify the final configuration with one real
effective-batch-4 optimizer update (checkpoint writing is disabled):

```bash
bash models/mathscavator9000/student_vla_pi05/smoke_train_wsl.sh
```

The trainer derives from OpenPI's `scripts/train.py` at commit
`15a9616a00943ada6c20a0f158e3adb39df2ccac` and is distributed under the
Apache 2.0 terms retained in `third_party_licenses/OpenPI-Apache-2.0.txt`.
