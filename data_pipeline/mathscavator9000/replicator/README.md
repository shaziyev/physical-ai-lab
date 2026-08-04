# Replicator samples

These samples apply appearance-only domain variation to the existing
Mathscavator9000 loading task. They do not change task geometry, collisions,
physics, observations, policy actions, or success gates. The scene contains
only this repository's approved MathWorks excavator, Komatsu HD785-class truck,
stone pile, and ramp; no external construction-site, CAT, or R920 asset is
loaded.

[`appearance_presets.json`](appearance_presets.json) defines two deterministic
episode settings:

| Preset | Purpose |
|---|---|
| `golden_hour` | Warm, low-angle directional illumination. |
| `overcast` | Cool, diffuse lighting without a directional key. |

The recording sample uses Isaac Lab's supported RTX camera bridge for
Replicator-compatible RGB, then records the selected epoch-1600 teacher
closed-loop. Direct `rep.orchestrator.step()` is intentionally not mixed with
the already-running task timeline. With no `--preset`, both settings are
recorded. Draft outputs and machine-readable rollout reports go to
`artifacts/replicator/mathscavator9000/`:

```powershell
isaaclab.bat -p tools/simulation/record/mathscavator9000/replicator_excavation.py `
  --accept cycle --max-attempts 10 --device cuda:0 --viz none
```

Record only one setting by repeating `--preset` as needed:

```powershell
isaaclab.bat -p tools/simulation/record/mathscavator9000/replicator_excavation.py `
  --preset golden_hour --device cuda:0 --viz none
```

`--publish-media` requires FFmpeg on `PATH` and intentionally writes only the
two browser-friendly H.264 MP4s under `media/replicator/`. Machine-readable
rollout reports remain in the ignored `artifacts/replicator/mathscavator9000/`
tree. Publish only cycles that pass the default gate: at least 700 kg retained,
less than 20% spillage, return completion, and zero collision steps.
A fixed policy seed, task sample, and camera pose keep the setup matched.
Granular contacts are simulated independently in each closed-loop rollout, so
the exact retained mass can differ between presets.
