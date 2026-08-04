# Third-party notices

## MathWorks MathScavator9000

The excavator asset derives from the MathWorks Robotics
[`autonomous-excavator`](https://github.com/mathworks-robotics/autonomous-excavator)
project. Copyright © 2024 The MathWorks, Inc. The retained redistribution terms
are in `third_party_licenses/MathWorks-autonomous-excavator.txt`.

## Komatsu HD785-7 visual model

“Komatsu HD785-7 Dump Truck” by Maxim Lukyanov (published under the former
`@Mad_Huron` handle and currently listed as `@Kakobychno`) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source model,
created in cooperation with Denis Shikunov, is
[hosted on Sketchfab](https://sketchfab.com/3d-models/komatsu-hd785-7-dump-truck-9f6d3aaf49f4460e81fa8b47f767bdd0).

Changes in this repository include debranding of texture atlases, USD
repackaging, project-relative references, collision authoring, and a generated
articulation for wheel rotation, front steering, and dump-body tilt. Komatsu
names are used descriptively; this project is not affiliated with or endorsed
by Komatsu.

## Unitree G1 humanoid

The G1 humanoid USD derives from Unitree Robotics' G1 robot description. The
retained BSD 3-Clause terms are in
`third_party_licenses/Unitree-Robotics-BSD-3-Clause.txt`.

The `robots/unitree_g1` package uses the NVIDIA GR00T/SONIC balance and
locomotion policy exports. They are distributed under the NVIDIA Open Model
License retained in `third_party_licenses/NVIDIA-Open-Model-License.txt`; the
required attribution is in `models/unitree_g1/sonic_wbc/NOTICE`.

## OpenPI

The pi0.5 training integration targets Physical Intelligence
[`openpi`](https://github.com/Physical-Intelligence/openpi) at commit
`15a9616a00943ada6c20a0f158e3adb39df2ccac`. OpenPI's Apache 2.0 license is
retained in `third_party_licenses/OpenPI-Apache-2.0.txt`. The repository-owned
`openpi_integration/train_accum.py` derives from OpenPI's `scripts/train.py` at
that commit and retains the same license.
