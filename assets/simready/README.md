# SimReady asset gallery

These high-quality GIFs summarize the repository's three public simulation
assets using the four-column convention similar to NVIDIA USD Content Agents:

1. neutral-gray input geometry;
2. authored USD materials;
3. color-coded rigid bodies with authoritative physics properties;
4. recorded Isaac Sim / PhysX behavior.

The first three columns reference the same USD on anonymous render stages; no
source asset is modified. The simulation column comes from native PhysX
recordings, not keyframed image animation.

## MathWorks excavator

The dynamics panel replays the latest accepted human teleoperation episode, covering dig,
carry, dump, and return.

![MathWorks excavator SimReady evidence](excavator_simready.gif)

## Rigged Komatsu haul truck

The physical test settles the truck on its wheels, drives straight, steers,
lifts the dump bed, and returns it to the lowered pose.

![Komatsu haul truck SimReady evidence](haul_truck_simready.gif)

## Training stone

The stone uses its authored convex-hull collider, 2500 kg/m3 density, friction,
and zero restitution in a real gravity drop, impact, and settle test.

![Training stone SimReady evidence](stone_simready.gif)

## Marble collision checks

These full-frame captures exercise the concave cargo volumes with orange rigid
spheres. The motion is recorded from Isaac Sim / PhysX; only the GIF playback
rate is compressed for the repository.

The excavator uses the carry and dump poses from the supplied human
teleoperation trajectory. Of 100 marbles dropped toward the elevated closed
bucket, 87 settle in its SDF cavity and all 87 retained marbles fall out after
the bucket opens.

![Excavator closed-bucket marble containment and release](excavator_marble_dump.gif)

The elevated rear view follows the reference collision capture, with the truck
yawed 25 degrees to expose its right side. A widened 169-marble grid reaches
both bed walls: 166 settle in the SDF cargo volume, including 15 in the left
side band and 16 in the right. The high-power full-bed target lifts the front
wheels 2.017 m, releases all 166 retained marbles, and closes the empty bed at
the end of the episode.

![Rigged haul truck marble drop and dump](haul_truck_marble_dump.gif)

## Validation snapshot

| Asset | Dynamic evidence | Result |
|---|---|---|
| Excavator | Human teleop target replay at 120 Hz | Four joints moved; p95 tracking error 3.70/10.26/4.52/3.61 degrees |
| Haul truck | Wheel contact, drive, steer, dump, lower | 21.91 m drive, 113.74-degree yaw response, 47.65-degree bed lift |
| Stone | Drop, impact, settle | 7.03 m/s peak; settled to 0.00057 m/s |
| Excavator bucket | Marble containment and release | 87/100 retained after loading; 87/87 retained marbles released |
| Haul truck bed | Wide marble drop, 2 m power dump, and bed close | 166/169 retained; side bands L15/R16; 2.017 m front-wheel lift; 166/166 released; bed closed |

See [VALIDATION.md](VALIDATION.md) for USD and SimReady validation details.
The published GIFs in this directory provide the review evidence without the
generated source-media tree. Regeneration commands create temporary recordings,
render columns, metrics, and draft GIFs under `artifacts/asset_media/`, which is
ignored by Git.

## Regenerate

Run from the repository root. Isaac Sim produces the render columns, Isaac Lab
records the physical behavior, and ordinary Python composes both the 1600 x 456,
60-frame SimReady summaries and the 1200 x 675, 80-frame behavior-only GIFs into
this directory. Make `python.bat` from Isaac Sim and `isaaclab.bat` from Isaac
Lab available on `PATH` first.

```powershell
$IsaacSimPython = "python.bat"
$IsaacLab = "isaaclab.bat"

& $IsaacSimPython tools\assets\render\isaac_material_views.py
& $IsaacSimPython tools\assets\render\isaac_physics_views.py

& $IsaacLab -p tools\simulation\record\mathscavator9000\teleop_replay.py --device cuda:0
& $IsaacLab -p tools\simulation\validate\komatsu_hd785\rig_dynamics.py --device cuda:0
& $IsaacLab -p tools\simulation\record\props\stone_drop.py --device cuda:0
& $IsaacLab -p tools\simulation\record\unitree_g1\behavior.py --device cuda:0
& $IsaacLab -p tools\simulation\record\komatsu_hd785\marble_dump.py --device cuda:0
& $IsaacLab -p tools\simulation\record\mathscavator9000\marble_dump.py --device cuda:0

python -m tools.assets.media.build_simready_gifs --publish
python -m tools.assets.media.build_behavior_gifs --publish
python -m tools.assets.media.build_collision_gifs --publish
```
