# Replicator excavation samples

These recordings show the selected epoch-1600 teacher completing one
closed-loop loading cycle in two appearance settings. Both use the full
3,000-stone task, the same seed-211 scene sample, and this repository's
approved Mathscavator9000 and Komatsu HD785-class assets. No external worksite
or equipment asset is loaded.

| Setting | Recording | Scene comment |
|---|---|---|
| Golden hour | <a href="teacher_excavation_golden_hour.mp4"><img src="teacher_excavation_golden_hour_thumbnail.jpg" alt="Excavator loading the truck under warm golden-hour lighting" width="640"></a> | A warm, low-angle key light emphasizes long shadows, highlights the excavator silhouette, and gives the worksite a late-afternoon appearance. |
| Overcast | <a href="teacher_excavation_overcast.mp4"><img src="teacher_excavation_overcast_thumbnail.jpg" alt="Excavator loading the truck under cool overcast lighting" width="640"></a> | Cool, diffuse illumination softens shadows and lowers contrast, representing a cloudy worksite with more uniform visibility. |

Each video is a 25-second, 1920 × 1080 H.264 recording at the policy's native
10 FPS. The title is the only overlay. Granular contacts are simulated
independently, so the exact material motion can differ even though the policy
seed, task sample, and camera are matched.

The reusable presets live in
[`data_pipeline/mathscavator9000/replicator`](../../data_pipeline/mathscavator9000/replicator/README.md).
Regenerate both videos from the repository root with FFmpeg on `PATH`:

```powershell
isaaclab.bat -p tools/simulation/record/mathscavator9000/replicator_excavation.py `
  --publish-media --accept cycle --max-attempts 10 `
  --device cuda:0 --viz none --overwrite
```

The task timeline is owned by Isaac Lab. The recorder therefore uses Isaac
Lab's supported RTX camera bridge for Replicator-compatible RGB instead of
calling `rep.orchestrator.step()` concurrently with the running physics task.
