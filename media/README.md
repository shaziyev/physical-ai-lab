# Demonstration Media

This folder contains two system-level demonstrations and two controlled
Replicator appearance samples. Click a preview to open its MP4. The two
system-level videos include picture-in-picture (PiP) camera views from the
corresponding robots, providing onboard context alongside the external scene
view.

## Unreal Engine Sim2Sim: Autonomous Excavator and Unitree G1

<a href="unreal_engine_sim2sim_autonomous_excavator_and_g1.mp4">
  <img src="unreal_engine_sim2sim_autonomous_excavator_and_g1_thumbnail.jpg" alt="Excavator and Unitree G1 operating in an Unreal Engine worksite" width="960">
</a>

- **Recording:** [Open MP4](unreal_engine_sim2sim_autonomous_excavator_and_g1.mp4)
- **Runtime:** 57 seconds
- **Format:** 1280 × 720 H.264 video at 25 FPS with AAC audio
- **Comment:** A Sim2Sim demonstration featuring an excavator trained on data
  generated in an Isaac Sim/PhysX closed-loop environment and a Unitree G1
  humanoid, both deployed in an Unreal Engine environment using the Chaos
  physics engine. Synchronized excavator and G1 camera views show excavation
  activity and the humanoid moving through the same site.

## End-to-End Autonomous Excavation and Hauling Mission

<a href="end_to_end_autonomous_excavation_and_hauling_mission.mp4">
  <img src="end_to_end_autonomous_excavation_and_hauling_mission_thumbnail.jpg" alt="Excavator loading a truck and the truck dumping at the end of its route" width="960">
</a>

- **Recording:** [Open MP4](end_to_end_autonomous_excavation_and_hauling_mission.mp4)
- **Runtime:** 3 minutes 12 seconds
- **Format:** 1280 × 720 H.264 video at 30 FPS with AAC audio
- **Comment:** A system-level demonstration in which the excavator loads the
  rigged haul truck, the truck departs and follows the site route, and then
  reverses into the dumping zone and raises its bed. The on-screen labels
  identify the learned excavator behavior and the truck-motion phases.

## Replicator Excavation Cycles

| Setting | Preview | Comment |
|---|---|---|
| Golden hour | <a href="replicator/teacher_excavation_golden_hour.mp4"><img src="replicator/teacher_excavation_golden_hour_thumbnail.jpg" alt="Teacher excavation cycle under golden-hour lighting" width="640"></a> | Warm, low-angle light creates long shadows and a late-afternoon worksite appearance. |
| Overcast | <a href="replicator/teacher_excavation_overcast.mp4"><img src="replicator/teacher_excavation_overcast_thumbnail.jpg" alt="Teacher excavation cycle under overcast lighting" width="640"></a> | Cool, diffuse illumination softens shadows and represents cloudy operating conditions. |

Both 25-second, 1920 × 1080 H.264 videos show a strict-gate successful
epoch-1600 teacher cycle against the full 3,000-stone pile. See the
[Replicator media notes](replicator/README.md) for outcome metrics, recording
details, and the reproducible command.
