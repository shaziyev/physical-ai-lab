# Physical AI Lab

Agentic Engineering is lowering the barrier to Physical AI. A person working
with capable coding agents can explore ideas that once demanded a large,
specialized robotics team—and can compress parts of the development cycle by
roughly **20–30×**. This project demonstrates what is possible to achieve with
AI agents in a few focused days: build a simulation task, collect behavior,
train neural policies, generate multimodal data, and evaluate an autonomous
machine in closed loop.

It is both a working excavator-learning experiment and a guided path for people
who are curious about embodied AI but may not yet be robotics programmers.

## See the result first

<a href="https://www.youtube.com/watch?v=ZnmPijXa6qU">
  <img src="media/unreal_engine_sim2sim_autonomous_excavator_and_g1_frame_thumbnail.jpg" alt="Autonomous excavator and Unitree G1 operating in an Unreal Engine worksite" width="960">
</a>

**[Watch the Unreal Engine Sim2Sim demonstration on YouTube](https://www.youtube.com/watch?v=ZnmPijXa6qU).**
An excavator trained from an Isaac Sim/PhysX workflow and a Unitree G1 humanoid
operate in an Unreal Engine environment, with picture-in-picture views showing
what the robots see.

<a href="https://www.youtube.com/watch?v=HrGDpg4L48c">
  <img src="media/end_to_end_autonomous_excavation_and_hauling_mission_frame_thumbnail.jpg" alt="Excavator loading a haul truck before the truck drives to the dumping area" width="960">
</a>

**[Watch the full end-to-end excavation and hauling mission on YouTube](https://www.youtube.com/watch?v=HrGDpg4L48c).**
The excavator loads a truck, the truck follows its route, and the material is
dumped at the destination.

This repository documents the complete journey—from data generation and simulation to autonomous execution—so you can reproduce, understand, and extend the entire pipeline.

## What you will learn

Physical AI connects perception, decision-making, and action inside a body that
must obey physics. In this lab, the body is an articulated excavator, the world
contains a haul truck and a stone material pile, and every learned policy
must prove itself by acting in the simulator—not merely by obtaining a low
training loss.

The project teaches one complete learning loop:

1. **Produce and record teleoperation data.** Control the excavator yourself,
   mark the dig, carry, dump, and return phases, and retain demonstrations that
   pass quality and safety checks.

2. **Expand human demonstrations with Isaac Lab Mimic.** Turn a small set of
   useful human examples into a larger, balanced dataset while preserving task
   phases, action semantics, and left/right truck layouts.

3. **Train and evaluate a privileged-state AI teacher.** Train a compact
   BC-Transformer that can see precise simulator state, then select its
   checkpoint through closed-loop excavation results rather than validation
   loss alone.

4. **Generate synthetic perception and action labels.** Run the teacher to
   record synchronized RGB, depth, LiDAR, proprioception, actions, and task
   labels. Expand the data with supported geometric randomization and optional
   visual domain randomization through Replicator and online color jitter.

5. **Train an AI student.** Explore two useful levels of intelligence:

   - an **“insect-like” imitation learner**, a compact multimodal
     BC-Transformer specialized for fast sensor-to-action behavior; or
   - a **“mammal-like” vision-language-action learner**, a larger pi0.5/OpenPI
     model that connects images, language, state, and action.

   These are learning metaphors, not biological claims: the first path is
   narrow and efficient; the second brings broader pretrained representations
   at a much higher compute cost.

6. **Evaluate the student in closed-loop simulation.** Place the learned model
   back in the physics loop and measure retained material, spillage, return
   completion, collisions, latency, and complete-cycle success across matched
   scenes and seeds.

The technical lineage is documented in the
[MathScavator data pipeline](data_pipeline/mathscavator9000/README.md), the
[model guide](models/mathscavator9000/README.md), and the
[dataset guide](datasets/mathscavator9000/README.md).

## Simulation assets

The repository includes the articulated machines and contact-tested props
needed by the learning task. Click through to the
[complete asset gallery](assets/README.md) for USD entry points, attribution,
SimReady evidence, and regeneration notes.

| Asset | Behavior preview | Role in the lab |
| --- | --- | --- |
| **MathWorks MathScavator9000** | <img src="assets/previews/excavator_simulation.gif" alt="MathScavator9000 digging, carrying, dumping, and returning" width="480"> | The four-degree-of-freedom excavator controlled by the human operator, teacher, and student policies. |
| **Komatsu HD785-class haul truck** | <img src="assets/previews/haul_truck_simulation.gif" alt="Rigged haul truck driving and moving its dump bed" width="480"> | A rigged, collidable, steerable, and dumpable truck that receives the excavator payload. |
| **Training stone** | <img src="assets/previews/stone_simulation.gif" alt="Training stone falling and settling under PhysX" width="480"> | A reusable rigid-body material particle; 3,000 instances form the educational excavation pile. |
| **Unitree G1 humanoid** | <img src="assets/previews/unitree_g1_simulation.gif" alt="Unitree G1 balancing, walking, running, and stopping" width="480"> | A separate locomotion example using the packaged SONIC/WBC policy and appearing in the Sim2Sim demonstration. |

The excavator, truck, and stone were prepared and audited with NVIDIA Agent
Skills and then tested under native Isaac Sim/PhysX behavior.

## Your first five minutes: show the teacher

You do not need to memorize a launch command. Open the repository in
**Claude Code, Codex, Cursor, or GitHub Copilot**, give the agent terminal
access, and paste this prompt:

```text
Read AGENTS.md and the teacher BC-Transformer README before taking action.

I want a Physical AI “hello world”: show the selected epoch-1600 excavator
teacher running live in Isaac Lab. First verify that Git LFS artifacts, Isaac
Sim 6.0.1, Isaac Lab, the NVIDIA GPU, and available VRAM are ready. Then launch
two visual closed-loop episodes against the full 3,000-stone pile, with one
left-side and one right-side truck layout and the repository's strict success
gates. This must be neural-policy inference, not trajectory replay.

Use repository-relative paths, do not modify tracked files, and keep generated
reports under ignored output locations. Tell me what you are checking as you
work. When the viewer opens, explain what I should watch for. At the end,
report the exact command used, checkpoint, seed, and result of each episode.
```

That prompt asks the coding agent to find the maintained command in
[AGENTS.md](AGENTS.md), check the machine, and launch the experiment without
forcing a first-time reader to understand every flag.

When the prompt succeeds, the Isaac Lab viewer should show the neural teacher
executing the dig, carry, dump, and return cycle against the full stone pile,
similar to this dump-phase example. The randomized truck side and ramp pose may
differ between episodes.

<img src="media/screenshot_isaac_bc_transformer_teacher.png" alt="Isaac Lab viewer showing the BC-Transformer excavator teacher dumping stones into the haul truck" width="960">

## Build the complete pipeline with an AI coding agent

Run one stage at a time. Let the agent complete a smoke test and explain the
artifacts before approving a long collection or training job. Each prompt
below assumes the agent is working from the repository root.

### 1. Record human teleoperation

```text
Read AGENTS.md and the MathScavator data-pipeline guide. Verify the simulator
and browser-input dependencies, launch teleoperation, and teach me the DIG,
CARRY, DUMP, and RETURN controls.

Record one disposable full-pile (3,000-stone) episode under artifacts.
Use the collector’s built-in quality gates and enable
zero-tolerance collision rejection. Do not weaken or bypass any gate.

If it passes, propose—but do not start—a small raw-data collection. Keep all
outputs in documented raw, work, or artifacts paths, and summarize every
attempt with its pass/fail reasons.
```

After the prompt launches the collector, the local browser should show the
live cab stream alongside dataset progress, load and cycle metrics, an external
camera view, and the excavator joint angles, similar to this example:

<img src="media/screenshot_browser_teleop.png" alt="Browser teleoperation HUD showing the excavator loading the haul truck with live dataset progress, load telemetry, cycle metrics, an external camera view, and joint angles" width="960">

### 2. Expand demonstrations with Isaac Lab Mimic

```text
Use only the teleoperation episodes that passed QA. Export them into the Isaac
Lab Mimic source contract, validate phase boundaries and action semantics, and
run the smallest useful Mimic smoke test. Explain how Mimic transforms a human
demonstration without changing the task contract.

After the smoke test passes, propose—but do not start without my approval—a
balanced production run for 500 successful full-pile episodes with equal left
and right truck layouts, ramp variation, return completion, and the collision
gate enabled. Keep the candidate dataset under work until all QA checks pass.
```

### 3. Train and select the privileged teacher

```text
Read the teacher BC-Transformer guide and inspect the selected training-data
manifest. Run a short training smoke test that exercises the real data loader,
transformer, checkpoint writer, and GPU path. Clearly label its checkpoint as
non-production.

If the smoke test passes, estimate the full run's time and resources and ask
before starting it. Use the repository's selected teacher recipe. Evaluate
candidate checkpoints closed loop on matched seeds and strict gates: retained
mass, spillage, return completion, and zero collisions. Select by complete
cycle performance, not validation loss, and compare the result with the
included epoch-1600 reference.
```

### 4. Generate multimodal labels and diversify the data

```text
Read AGENTS.md, the student BC guide, and the Replicator sample guide. Restore
the selected teacher and collect a small clean-render shard containing
synchronized front and side RGB, depth, LiDAR, proprioception, teacher action
labels, executed actions, task metrics, and provenance. Run dataset QA before
merging anything.

Then propose a balanced domain-randomization plan. Keep supported geometric
variation—such as truck layout, truck pose, and ramp elevation—separate from
visual variation. For visual diversity, use the repository's Replicator
appearance presets only if the collector records the preset and seed in HDF5
metadata; preview MP4s are not training data. Keep a clean validation split.
Use online color jitter during training instead of baking duplicate images into
the dataset. Do not change physics, labels, success gates, sensor contracts, or
approved assets while claiming appearance-only randomization.
```

### 5. Train an imitation student or a VLA student

```text
Help me choose between the compact multimodal BC-Transformer student and the
pi0.5 vision-language-action student. Explain the difference in capability,
data format, hardware, training time, and deployment complexity in plain
language before doing anything expensive.

For either path, inspect the dataset contract and run its real one-update smoke
test first. For the BC student, use RGB-D, LiDAR, proprioception, online color
jitter, and range augmentation. For pi0.5, use the pinned OpenPI integration,
the 1:1 LeRobot conversion, and OpenPI's own image transforms. Verify the
32 GB-class GPU and clean baseline VRAM before VLA training. Ask for approval
before a full run, preserve every seed and configuration, and never present a
smoke checkpoint as a trained policy.
```

### 6. Evaluate the student in closed loop

```text
Evaluate the trained student as an acting policy in Isaac Lab, not as an
offline prediction benchmark. Use the same task contract, seeds, horizon,
truck-side balance, geometry distribution, and strict gates used for teacher
comparison. Report partial load, strict load, spillage, return completion,
collision steps, complete-cycle success, and inference latency separately.

Run clean conditions first, then matched held-out geometry and visual-domain
conditions. Compare clean, Replicator-only, color-jitter-only, and combined
training variants only when their evaluation conditions are identical. Save
reports and recordings under ignored artifacts unless I explicitly approve a
curated public example. Finish with a concise table of outcomes, failure
reasons, and the next experiment you recommend.
```

## What is already included

You can inspect much of the experiment without repeating its longest runs:

- 40 recorded human teleoperation episodes;
- a 500-episode, return-complete Isaac Lab Mimic teacher dataset;
- the selected epoch-1600 BC-Transformer teacher through Git LFS;
- matched teacher evaluations, including recordings of success and distinct
  failure modes;
- compact privileged-state and multimodal inspection samples; and
- Replicator recordings under golden-hour and overcast lighting.

The selected teacher completed **44 of 50** cycles under the current strict
contract: at least 700 kg retained, less than 20% spillage, return completion,
and zero collision steps.

The complete 525-episode multimodal source dataset (about 32.2 GiB) and the
deployable pi0.5 checkpoint at step 17,000 (about 5.9 GiB) are retained locally
but intentionally ignored by Git. The committed samples expose their schemas
without turning a repository clone into a multi-gigabyte download.

## What you need to run it

Reading the documentation, viewing the media, inspecting sample datasets, and
running dependency-light tests do not require a GPU. Live simulation requires
an NVIDIA RTX workstation with Isaac Sim 6.0.1 and Isaac Lab. This project was
validated on an RTX 5090 with 32 GB VRAM and 64 GB system RAM; the selected
pi0.5 training recipe specifically requires a 32 GB-class GPU.

Ask your coding agent to perform the hardware preflight in
[AGENTS.md](AGENTS.md#gpu-and-system-ram-requirements) before launching a
long job. The agent guide also contains the maintained commands, environment
boundaries, success contracts, test tiers, and rules for generated artifacts.

## Explore the repository

- [Assets](assets/README.md): USD packages, behavior previews, licensing, and
  SimReady evidence.
- [Robots](robots/README.md) and [tasks](tasks/README.md): articulations,
  sensors, physics, actions, and environment contracts.
- [Data pipeline](data_pipeline/README.md) and [datasets](datasets/README.md):
  teleoperation, Mimic, transformations, schemas, and releases.
- [Models](models/README.md): teacher, multimodal BC student, VLA student,
  truck integration, and humanoid policy packages.
- [Media](media/README.md): system demonstrations and controlled visual
  variants.
- [Tests](tests/README.md) and [tools](tools/README.md): validation tiers and
  maintenance utilities.
- [Agent guide](AGENTS.md): the operational source of truth for coding agents.

## License and responsible use

Original source code, documentation, generated dataset annotations and
trajectories, and project-trained model artifacts are Copyright 2026 Serge
Haziyev and licensed under the [Apache License 2.0](LICENSE). Embedded and
third-party assets, datasets, and model components retain their own terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[`third_party_licenses/`](third_party_licenses/).

The rigid-stone pile is an educational approximation of excavated material.
This repository is a research and teaching environment—not machine-safety
software, operator training, hydraulic certification, or a validated
sim-to-real deployment.
