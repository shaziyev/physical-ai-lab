# AutoVLA collision-truck loading approach

This scene uses the project's articulated Komatsu haul truck rather than a
visual-only prop. The truck has four rolling wheels, Ackermann front steering,
a hinged dump bed, and collision geometry on all truck bodies.

The truck begins at the northwest corner at `(-25, 20)`, facing east. A natural
language command sends it along a straight, through a physical right turn, and
south to the validated loading pose at `(-7.16, -6.12)`. At the goal it is
parallel to the excavator on the excavator's left side, with the dump bed
positioned to receive material from the bucket.

The AutoVLA reference implementation and `AutoVLA_PDMS_89.ckpt` are external
and are not distributed by this repository. Set `AUTOVLA_ROOT` to that checkout
before launching; when it is unset, the PowerShell launchers look for a sibling
directory named `autovla_experiment`. Set `ISAACLAB_BAT` when `isaaclab.bat` is
not already on `PATH`. Windows paths are converted for WSL at runtime with
`wslpath`, so no drive or workspace location is assumed.

`run.ps1` performs a live evaluation:

1. starts the AutoVLA model server with `AutoVLA_PDMS_89.ckpt`;
2. renders current front, front-left, and front-right truck observations;
3. tries every natural-language candidate in `scene.json`;
4. scores fresh 10-pose AutoVLA trajectories for forward/right-turn intent;
5. executes the best command with five-second receding-horizon decisions;
6. checks final position, heading, stopped speed, and rig body/joint counts;
7. encodes `results/final/autovla_truck_left_loading.mp4`.

Run from PowerShell:

```powershell
.\models\komatsu_hd785\autovla_truck\run.ps1
```

The source project's AutoVLA reference implementation supplied the three-camera,
four-frame input contract and five-second decision protocol. Its saved decisions
are not replayed here.

The accepted live run selected:

> Drive forward 8 meters from the northwest corner. Turn right through 90
> degrees, continue forward about 10 meters, then stop beside the excavator on
> its left with the dump bed aligned under the bucket for loading.

It stopped with 0.462 m position error, 7.95 degrees heading error, 0.0009 m/s
speed, and 0.411 m dump-point alignment error. The final episode record, prompt
trials, iteration history, three-camera inputs, checkpoint decisions, and MP4
are under `results/final/`.

## Three-cycle excavator loading

`run_three_cycles.ps1` starts the selected Phase-3 pi0.5 checkpoint 17000 with
the collision truck already parked at the validated left-side loading pose.
The natural-language command asks for three complete dig, swing, dump, and
return cycles. After each verified VLA return, a five-second bounded
minimum-jerk joint-rate controller moves the excavator smoothly to a nearby
fresh-pile ready pose, then hands control back to the VLA. The transition
alternates a small swing offset so it never returns to the original dig line.
The simulator, excavator physics, disturbed soil, truck pose, and accumulated
bed load remain live and are never reset between cycles. Every transition is
recorded in both the MP4 and `episode.json`.

```powershell
.\models\komatsu_hd785\autovla_truck\run_three_cycles.ps1
```

The launcher accepts `-CycleHorizon 20`, `21`, `22`, or `25` and writes each
configuration to a separate horizon-labelled results folder. The default
remains 25 seconds: three 22-second trials completed their return motion but
failed a later cycle's 500 kg retained-mass gate.

The runner requires a real dump, at least 500 kg newly retained, a completed
return, and zero truck-contact steps for every cycle before it will encode
the horizon-labelled MP4.
