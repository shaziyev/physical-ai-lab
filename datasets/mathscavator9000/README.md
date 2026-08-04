# MathScavator9000 datasets

```text
raw/teleop/
  Human-operated 60 Hz joint-target and task telemetry captures.

reference/canonical_loading_cycle/
  Default compact loading trajectory used by replay tools.

curated/privileged_state/
  Simulator-state datasets containing privileged task signals.

curated/multimodal_perception/
  RGB, depth, LiDAR, proprioception, actions, and teacher-label datasets.
```

## Curated releases

| Release | Episodes | Distribution | Consumers |
|---|---:|---|---|
| [`isaac_mimic_loading_cycles_500`](curated/privileged_state/isaac_mimic_loading_cycles_500/manifest.json) | 500 | Full HDF5 through Git LFS; inspection sample through ordinary Git. | Privileged BC teacher. |
| [`teacher_labeled_loading_cycles_525`](curated/multimodal_perception/teacher_labeled_loading_cycles_525/manifest.json) | 525 | Full HDF5 requires external hosting; inspection sample through ordinary Git. | Sensor BC and pi0.5 VLA students. |

The raw 40-episode teleoperation collection is retained so users can inspect
how accepted demonstrations, reward traces, and quality reports lead to the
curated releases without repeating human data collection.
