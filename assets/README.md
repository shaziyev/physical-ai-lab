# Simulation assets

The lab includes two heavy-equipment models, a Unitree G1 humanoid,
and a reusable training stone. Each row pairs the main USD file with
behavior recorded from that asset in Isaac Sim.

| Recorded behavior | Asset, main USD file, and details |
|---|---|
| <img src="previews/excavator_simulation.gif" alt="MathWorks excavator simulation" width="1260"><br><br>Teleoperated dig, carry, dump, and return. | **MathWorks excavator**<br><br>`mathscavator9000/mathscavator9000_runtime.usd`<br><br>Articulated MathScavator9000 used by the teacher and student task. The runtime layer references `mathscavator9000.usd` and adds task-specific bucket collision settings. Derived from MathWorks' `autonomous-excavator`; see the [redistribution notice](../third_party_licenses/MathWorks-autonomous-excavator.txt). |
| <img src="previews/haul_truck_simulation.gif" alt="Rigged haul truck simulation" width="1260"><br><br>Wheel contact, driving, steering, dump-bed motion, and return to the lowered pose. | **Rigged haul truck**<br><br>`komatsu_hd785/haul_truck_rigged.usda`<br><br>Drivable, steerable, dumpable HD785-class truck built from the original visual model in `haul_truck.usdz`. This repository adds USD repackaging, rigging, collisions, steering, wheel rotation, and dump-bed articulation. The directory also contains the teacher-data wrapper `haul_truck_kinematic.usd`. The original visual model is by Maxim Lukyanov (formerly `@Mad_Huron`, currently `@Kakobychno`) and licensed under CC BY 4.0; see the [full attribution](../THIRD_PARTY_NOTICES.md). |
| <img src="previews/stone_simulation.gif" alt="Training stone simulation" width="1260"><br><br>Gravity drop, impact, and settling. | **Training stone**<br><br>`props/stone_unit.usda`<br><br>Shared soil-particle asset with an authored convex-hull collider and physics material for native PhysX contact. |
| <img src="previews/unitree_g1_simulation.gif" alt="Unitree G1 humanoid simulation" width="1260"><br><br>Closed-loop balance, walking, running, and controlled stop. | **Unitree G1 humanoid**<br><br>`unitree_g1/g1_gear_wbc.usda`<br><br>Articulated 29-DOF G1 with self-contained geometry, materials, robot, and physics payloads. The reusable [SONIC/WBC package](../robots/unitree_g1/README.md) runs the NVIDIA balance and locomotion policies on measured PhysX state. See the [asset notes and licenses](unitree_g1/README.md). The source asset is already validated, so this repository does not rerun SimReady validation for it. |

## NVIDIA Agent Skills and SimReady

The main USD files for the excavator, haul truck, and stone were prepared and audited
with NVIDIA Agent Skills, using the
[`omniverse-cad-to-simready`](https://github.com/NVIDIA/skills/tree/main/skills/omniverse-cad-to-simready)
workflow. It guided staged authoring, SimReady Foundation and category-profile
validation, and review of the generated reports. Native Isaac Sim / PhysX
recordings provide the complementary dynamics and contact evidence.

The Unitree G1 package is included from the NVIDIA/Unitree upstream source and
is not part of this repository's SimReady validation run. Its Isaac Sim
preview runs the packaged GR00T/SONIC controller closed-loop under PhysX.

See the [SimReady asset gallery and regeneration guide](simready/README.md) for
the visual evidence and reproduction commands. Detailed validator results,
authored contracts, and documented profile exceptions are in the
[SimReady validation notes](simready/VALIDATION.md).
