# SimReady validation notes

The main USD files are authored for portable OpenUSD composition and
checked with NVIDIA's SimReady Foundation validators. The authoring pass keeps
the prim paths, joint names, and physics choices used by the published training
code and datasets.

## Main USD files

| Asset | Main USD file | Intended use |
|---|---|---|
| MathWorks excavator | `mathscavator9000/mathscavator9000_runtime.usd` | Fixed-base articulated manipulator used by the training environment |
| Komatsu haul truck | `komatsu_hd785/haul_truck_rigged.usda` | Eight-body, seven-joint wheeled articulation with steer, roll, and bed-tilt drives |
| Training stone | `props/stone_unit.usda` | Single rigid-body excavation material unit with a visually reviewed grasp line |
| Kinematic truck | `komatsu_hd785/haul_truck_kinematic.usd` | Compatibility visual/collider wrapper; not a standalone robot articulation |

The small `.usd` entry and configuration layers are deliberately ASCII USD,
despite their generic extension. This keeps local composition arcs reviewable
and preserves the explicit `./` anchoring required by SimReady `AA.001`. The
large geometry layer remains binary USDC and the original truck stays packaged
as USDZ.

## Authored contracts

- Every main USD file contains `SimReady_Metadata`, `asset_name`, `asset_type`,
  `source_file`, and `usd_date_generated` root-layer metadata.
- Local references, payloads, and sublayers are explicitly anchored.
- The excavator's three built-in `OmniPBR.mdl` references are represented as
  portable `UsdPreviewSurface` materials with the same authored colors.
- Material-binding API declarations are present on all composed bound prims.
- The excavator and rigged truck expose Isaac robot, link, and joint APIs plus
  ordered `robotLinks` and `robotJoints` relationships.
- Truck joint state starts at the authored drive targets. Maximum velocities
  match the runtime control limits: 14 rad/s wheels, 1 rad/s steering, and
  0.5 rad/s bed tilt, authored in USD angular units (degrees per second).
- The stone has exact extents, face normals, portable visual and physics
  materials, density 2500 kg/mÂ³, friction 0.90/0.82, restitution 0, and a grasp
  line through the broad opposing X faces.

## Deliberate profile exceptions

These are compatibility decisions, not unreviewed failures:

- The repository keeps the concise educational layout `assets/mathscavator9000` and
  `assets/komatsu_hd785`. NVIDIA `RC.003` expects a distribution package shaped as
  `<Manufacturer>/<robot>/<robot.usd>`, so a strict Robot-Body-Runnable report
  still flags the repository path. A release package may add that outer layout
  without changing these source paths.
- `stone_unit.usda` remains a single rigid body with `convexHull` collision.
  The available Prop-Robotics-Physx profile requires at least two bodies and
  SDF collision; applying it literally would change the pile dynamics used for
  training. The portable core, rigid-body, grasp, and material features pass.
- `haul_truck_kinematic.usd` intentionally has no rigid body, drive, grasp line,
  or physics material. Use `haul_truck_rigged.usda` for physical simulation.
- CAD topology warnings (co-located points, repeated UV values, and a small
  number of non-manifold detail vertices) are retained because welding or
  retopologizing the source meshes would change geometry and UV indexing.

## Validation snapshot

Validated on 2026-08-01 after a clean staged rebuild:

| Validator | Excavator | Rigged truck | Kinematic truck | Stone |
|---|---:|---:|---:|---:|
| General failures | 0 | 0 | 0 | 0 |
| Geometry failures | 0 | 0 | 0 | 0 |
| Physics failures | 0 | 0 | 0 | 0 |
| Geometry warnings | 30 | 130 | 130 | 0 |

The project contract validator also passed 142/142 checks inside the Isaac Sim
6.0 runtime with both `PhysxSchema` and the Isaac robot schema loaded. The
portable OpenUSD run passed 99/99 checks.

## Dynamic evidence

Static schema checks do not prove behavior, so the public media also includes
native Isaac Sim 6.0.1 / PhysX recordings and machine-readable metrics:

| Asset | Scenario | Result |
|---|---|---|
| Excavator | Human teleoperation replay: dig, carry, dump, and return | All four joints moved; per-joint p95 tracking error 3.70/10.26/4.52/3.61 degrees |
| Rigged truck | Settle, straight drive, steer, lift bed, lower bed | 21.91 m drive, 113.74 degrees yaw, 47.65-degree bed lift, clean return |
| Stone | Gravity drop, impact, and settle | 7.03 m/s peak speed; settled to 0.00057 m/s |
| Excavator SDF bucket | Drop 100 marbles into an elevated closed bucket, open, and hold | 87 retained after loading; all 87 retained marbles released; pass |
| Rigged truck SDF bed | Drop a 169-marble grid across both side walls, apply a 2 m power-dump target, hold, and close | 166 retained, side bands L15/R16, 2.017 m front-wheel lift; all 166 released; bed returned to 0 degrees; pass |

See this directory for the published four-column GIF summaries. Regeneration
scripts write source recordings and JSON metrics under the Git-ignored
`artifacts/asset_media/` directory. A literal drop test is used only for the loose
stone. The two articulated machines use task-appropriate joint and contact
tests instead of an arbitrary vehicle drop.

## Reproduce

Run authoring on a staged copy first, then validate and render previews:

```powershell
python -m tools.assets.author.make_simready --assets-root .staging\assets --in-place
python -m tools.assets.validate.simready --assets-root .staging\assets
python -m tools.assets.render.previews --assets-root .staging\assets
```

Maintainers can run the read-only project dependency and asset-contract check
through Isaac Lab's Python:

```powershell
isaaclab.bat -p tools\assets\author\repath_usd.py --check
```

For schema-sensitive checks, run `tools/assets/validate/simready.py` through
Isaac Sim Python with `--start-isaac --require-isaac-schemas`. NVIDIA's generic
`omni_asset_validate` and `simready-validate` tools remain the source of truth
for category and profile reports.
