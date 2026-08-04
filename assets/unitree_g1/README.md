# Unitree G1 humanoid

`g1_gear_wbc.usda` is the main USD file for the articulated Unitree G1
29-DOF whole-body-control model. Its geometry, materials, robot definition,
and physics variants are stored in `payloads/` and referenced with relative
paths.

The reusable [`robots/unitree_g1`](../../robots/unitree_g1/README.md) package supplies the
NVIDIA GR00T/SONIC balance and locomotion policies plus the Isaac Lab runtime
adapter. `tools/simulation/record/unitree_g1/behavior.py` runs those policies closed-loop
on the measured articulation state to regenerate the repository GIFs.

The asset originates from Unitree's G1 robot description and retains the
[Unitree BSD 3-Clause license](../../third_party_licenses/Unitree-Robotics-BSD-3-Clause.txt).
The controller uses NVIDIA's GR00T/SONIC policy weights. The corresponding
[NVIDIA Open Model License](../../third_party_licenses/NVIDIA-Open-Model-License.txt)
and required attribution notice are retained with the controller package.

This repository does not rerun SimReady validation for this asset because the
source package is already validated upstream by NVIDIA and Unitree.
