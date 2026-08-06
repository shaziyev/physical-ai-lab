# Agent guide

This file applies to the entire repository. It is the operational guide for
coding agents; the public-facing overview remains in [`README.md`](README.md).
Work from the repository root and keep commands, code, and documentation
portable by using repository-relative paths.

## Project objective

This repository teaches an end-to-end Physical AI workflow for autonomous
excavation in Isaac Lab:

1. teleoperate MathScavator9000 and record accepted loading cycles;
2. expand the demonstrations with Isaac Lab Mimic;
3. train and evaluate a privileged-state BC Transformer teacher;
4. run that teacher to collect synchronized perception and action labels,
   optionally with episode-level Replicator appearance randomization;
5. train either the intermediate multimodal BC Transformer or the pi0.5 VLA
   student; and
6. evaluate policies closed-loop in the same randomized simulation task.

The primary environment contract is
[`tasks/mathscavator9000/loading.json`](tasks/mathscavator9000/loading.json).
Repository launchers read that JSON and register the Isaac Lab environment;
Isaac Sim does not consume the task file directly. Command-line
`--env_override` values are applied after the preset.

## Read before changing a subsystem

- [`README.md`](README.md): scope, supported workflows, selected results, and
  artifact policy.
- [`assets/README.md`](assets/README.md) and
  [`assets/simready/README.md`](assets/simready/README.md): asset entry points,
  previews, validation, and attribution.
- [`robots/README.md`](robots/README.md): runtime adapters and robot-specific
  caveats.
- [`datasets/README.md`](datasets/README.md): dataset lifecycle and release
  boundaries.
- [`data_pipeline/README.md`](data_pipeline/README.md): collection,
  transformation, and contract packages.
- [`models/README.md`](models/README.md): model ownership and training stages.
- [`tools/README.md`](tools/README.md): runtime tiers and generated-output
  behavior.
- [`tests/README.md`](tests/README.md): test suites, markers, and dependencies.

For a command-line detail, the current script's `--help` and parser are the
authority. Preserve an existing underscore-style option when that is what the
entry point implements; use dashed options for new public CLIs.

`AppLauncher.add_app_launcher_args` calls `parse_known_args()` internally, so
`--help` on a simulator entry point exits with a "required arguments" error and
a truncated usage line unless the script's required options are supplied too:

```powershell
isaaclab.bat -p models\mathscavator9000\teacher_bc_transformer\eval_policy.py `
  --checkpoint <path> --help
```

## Repository map and ownership

| Path | Owns |
| --- | --- |
| `assets/<asset>/` | USD, meshes, textures, materials, and asset documentation |
| `robots/<robot>/` | simulation runtime configuration and robot adapters |
| `tasks/<robot>/` | reusable task presets consumed by launchers |
| `data_pipeline/<robot>/` | teleop, replay, Mimic, transforms, and data contracts |
| `datasets/<robot>/raw/` | human-authored source demonstrations |
| `datasets/<robot>/reference/` | small canonical reference trajectories |
| `datasets/<robot>/work/` | regenerable intermediate datasets; ignored by Git |
| `datasets/<robot>/curated/` | versioned, documented dataset releases or samples |
| `models/<robot>/<model>/` | training, inference, evaluation, and model-specific metadata |
| `tools/` | cross-cutting asset, dataset, recording, and diagnostic utilities |
| `artifacts/` | disposable reports, renders, recordings, and run output |

Keep data transformations in `data_pipeline`, reusable simulation behavior in
`robots`, environment choices in `tasks`, and model-specific code in `models`.
Do not place datasets in model directories or robot runtime code in asset
directories. When adding another robot, mirror this structure only for the
subsystems that robot actually has.

## Non-negotiable project constraints

- Supported heavy-equipment assets are MathWorks MathScavator9000 and the
  rigged Komatsu HD785-class truck. Unitree G1 is the supported humanoid.
- Use `assets/mathscavator9000/mathscavator9000_runtime.usd` as the excavator
  runtime entry point.
- Use `assets/komatsu_hd785/haul_truck_kinematic.usd` for the teacher loading
  task and `assets/komatsu_hd785/haul_truck_rigged.usda` when physical truck
  articulation is required.
- After spawning the rigged truck, call
  `truck_rig.finalize_colliders("/World/envs/env_0/HaulTruck")`. It installs
  the SDF/open-bed collision representation needed for material loading.
- Do not describe an `.npz` G1 motion as a neural policy. The bundled SONIC/WBC
  `.npz` files are reference motions consumed by the controller.
- Launch the Isaac/Kit app before importing APIs that require the simulator,
  especially Unitree controller modules.
- Keep the control contract stable unless the task explicitly changes it:
  10 Hz, four normalized direct-rate actions, and the v4 50-dimensional
  privileged observation for the teacher.
- Keep left/right truck layout semantics and side-canonicalization metadata
  intact. Do not canonicalize an unbalanced or unlabelled dataset.
- Never silently replace a selected checkpoint, curated dataset, success gate,
  task seed, or pinned third-party revision.

## Environment setup and build model

The validated simulator stack is Windows with Isaac Sim 6.0.1 and Isaac Lab
3.0 beta2. Dependency-light CI uses Python 3.12 on Linux. GPU simulation and
training require an NVIDIA driver compatible with the installed Isaac stack;
OpenPI runs under Ubuntu WSL and is pinned separately below.

### GPU and system-RAM requirements

Treat vendor minimums, practical starting points, and reproduced hardware as
different claims. NVIDIA's [Isaac Sim 6.0 requirements](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html)
list an RTX 4080 with 16 GB VRAM and 32 GB system RAM as the x86_64 minimum,
and explicitly warn that Isaac Lab, advanced scenes, and sensor-heavy workloads
need more. That vendor floor is not evidence that this repository's full
3,000-stone, multi-sensor workload was validated on a 16 GB card.

| Workload | GPU / VRAM | System RAM | Status and constraints |
| --- | --- | --- | --- |
| Documentation, metadata inspection, and dependency-light tests | No GPU required | 8 GB practical floor | Does not launch Kit, PhysX, RTX sensors, or a policy server. |
| Basic Isaac Sim 6.0 use | RTX 4080-class, 16 GB VRAM minimum | 32 GB minimum | NVIDIA vendor baseline; not a full-project reproduction target. |
| Full excavator simulation, 3,000 stones, RTX sensor collection, Replicator capture, and closed-loop evaluation | RTX 5090, 32 GB VRAM | 64 GB | Validated and recommended project workstation. Lower configurations are unvalidated; profile them before claiming support. |
| Offline privileged-teacher or multimodal-BC training | Start with at least 16 GB VRAM and 32 GB RAM | 64 GB RAM recommended for the full sensor-data workflow | This is a practical starting point, not a measured minimum. The HDF5 loader must retain `low_dim` caching so the 32 GB source is streamed instead of loaded into RAM. Reduce batch size or workers after a smoke test if necessary. |
| pi0.5/OpenPI smoke and full training | 32 GB-class NVIDIA GPU; launcher requires at least 30,000 MiB total and at most 4,096 MiB already used | 64 GB host RAM with 48 GB assigned to WSL is the validated setup | Microbatch 1 produced a measured 26,878 MiB smoke peak. The selected training recipe must not be advertised as reproducible on a smaller card. |

Before any GPU-heavy run, inspect the machine from the runtime that will own
the process:

```powershell
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
wsl -d Ubuntu -- bash -lc "nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv; grep MemTotal /proc/meminfo"
```

The validated host has an RTX 5090 with 32,607 MiB VRAM and 64 GB physical
RAM; its WSL 2 VM is capped at 48 GB in the user's `.wslconfig`. Treat these as
reproduction facts, not universal minima. Do not commit a personal
`.wslconfig`. If configuring another 64 GB host for OpenPI, 48 GB is the tested
WSL allocation; run `wsl --shutdown` after changing the host setting.

Do not overlap Isaac Sim collection or rendering with OpenPI compilation or
training. Close unrelated CUDA applications before VLA work, and preserve the
4 GiB baseline-VRAM gate in the WSL launchers. For an out-of-memory smoke test,
reduce batch size, worker count, environment count, or use `--test_stones` as
appropriate. Do not lower the 3,000-stone task, deployable sensor resolution,
success contract, or selected OpenPI recipe and still label the result a
reproduction. Record the GPU model, total and starting VRAM, host RAM, WSL RAM
limit, batch size, and peak memory with every new hardware claim.

For a clean checkout, initialize LFS and create the ordinary-Python contributor
environment from the repository root:

```powershell
git lfs install
git lfs pull

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Install `requirements-tools.txt` instead when the task needs portable OpenUSD,
OpenCV, or GIF tooling. That file includes the dependency-light test packages.
Install simulator-side dependencies into Isaac Lab's Kit Python, not `.venv`:

```powershell
isaaclab.bat -p -m pip install -r requirements.txt
```

Make `isaaclab.bat` available on `PATH`. For Isaac-Sim-only tools, invoke the
installed Isaac Sim `python.bat` from its developer shell or place that launcher
on `PATH`; never hard-code its machine-specific installation directory into
repository files.

Several Isaac Lab installations may coexist on one host, and a `VERSION` file
reading 3.0.0 does not imply the required simulator. Identify the launcher by
the Isaac Sim build its `_isaac_sim` junction resolves to, never by directory
name, and set `ISAACLAB_BAT` in the process environment when the correct
launcher is not on `PATH`:

```powershell
$env:ISAACLAB_BAT = "<install>\isaaclab.bat"
$sim = (Get-Item (Join-Path (Split-Path $env:ISAACLAB_BAT) "_isaac_sim")).Target
"$sim -> " + (Get-Content (Join-Path $sim VERSION) -TotalCount 1)  # expect 6.0.1-*
```

There is no monolithic compile/package build. Python packages run directly
from the checkout. In this repository, “build” means one of these explicit
operations:

- author a generated USD/runtime layer with a tool under `tools/assets/author`;
- convert or curate a dataset under `data_pipeline`;
- train a checkpoint under `models`; or
- compose publishable media with a tool under `tools/assets/media`.

Each operation has its own read-only check or smoke command. Do not rebuild
tracked assets, datasets, checkpoints, or GIFs as a generic setup step.

### Runtime boundaries

Run every command from the repository root.

| Runtime | Use it for |
| --- | --- |
| ordinary Python | dependency-light tests, metadata inspection, and non-simulator transforms |
| Isaac Sim `python.bat` | schema-sensitive USD and RTX tools that do not need Isaac Lab |
| `isaaclab.bat -p` | PhysX task runs, teleop, Mimic, sensor collection, teacher/student evaluation, and Isaac-environment training |
| Ubuntu WSL/OpenPI venv | LeRobot conversion, OpenPI setup, pi0.5 training, and policy serving |

Install only the dependency set required by the runtime. `requirements.txt`
belongs in Isaac Lab's Kit Python. `requirements-test.txt` is the lightweight
test tier; `requirements-tools.txt` is for ordinary-Python asset tooling; and
`requirements-dev.txt` adds contributor linting. Do not try to install Isaac
Sim or Isaac Lab into ordinary Python.

Important environment variables are:

| Variable | Purpose |
| --- | --- |
| `ISAACLAB_BAT` | optional Windows override for the Isaac Lab launcher; otherwise `isaaclab.bat` must be on `PATH` |
| `PLAYGROUND` | repository root exposed to WSL scripts; normally `$(pwd)` |
| `OPENPI_ROOT` | pinned sibling OpenPI checkout |
| `AUTOVLA_ROOT` | external AutoVLA reference checkout used by the Komatsu truck launchers; defaults to sibling `autovla_experiment` |
| `OPENPI_VENV` | dedicated OpenPI virtual environment |
| `UV_BIN` | `uv` executable used by OpenPI setup and training |
| `HF_LEROBOT_HOME` | generated LeRobot dataset root |
| `OPENAI_API_KEY` | optional render-analysis tool only; not needed for simulation, validation, or training |
| `NGC_API_KEY` | optional external NVIDIA/NIM tooling only; not needed by core repository workflows |

Never commit, print, copy into a command transcript, or place API keys in a
checked-in `.env` file. Pass them through the process environment only.

Use `--viz none` for headless jobs and `--viz kit` for an interactive Isaac
Lab viewer. The default full loading task has 3,000 stones. `--test_stones`
reduces that to 100 and is for smoke/integration checks only, never for a
reported training or evaluation result.

`--viz` is `AppLauncher`'s alias for `--visualizer` and is contributed by
`add_app_launcher_args`; it will not appear in an entry point's own parser
source, so do not conclude a script lacks it. Omitting `--viz` entirely is also
headless, and `--headless` is deprecated in favor of `--viz none`.

Kit startup on a machine without working RTX sensor libraries logs native
plugin failures for `omni.sensors.nv.lidar`, `radar`, `acoustic`, and
`_rtx_sensors_gmo`, sometimes with a `Windows fatal exception: code 0xc0000139`
dump. Those messages are not fatal for state-only workloads such as privileged
teacher evaluation, which completes normally afterwards. They do block RTX
sensor collection, `student_bc_transformer/collect.py`, and the Replicator
recorder. Confirm `Simulation App Startup Complete` before treating a run as
failed.

## End-to-end data lineage

The canonical paths are defined in
[`data_pipeline/mathscavator9000/dataset_paths.py`](data_pipeline/mathscavator9000/dataset_paths.py):

```text
raw/teleop
  -> work/privileged_state/excavator_mimic_source.hdf5
  -> work/privileged_state/<generated-and-QA'd>.hdf5
  -> curated/privileged_state/isaac_mimic_loading_cycles_500/
  -> teacher checkpoint
  -> [optional Replicator appearance variation during sensor collection]
  -> work/multimodal_perception/<teacher-labelled>.hdf5
  -> curated/multimodal_perception/teacher_labeled_loading_cycles_525/
  -> LeRobot conversion
  -> pi0.5 VLA checkpoint
```

Write experimental output under `work/` or `artifacts/` first. Promoting a
file into `curated/` is an explicit release operation: preserve its manifest,
split metadata, schema version, provenance, and source-checkpoint hash. Never
overwrite a curated release merely to make a test pass.

## 1. Teleoperation

The preferred multi-episode collector starts the browser HUD and randomizes
the scene:

```powershell
powershell -ExecutionPolicy Bypass -File data_pipeline\mathscavator9000\teleop\collect_randomized_browser.ps1 `
  -Episodes 60 -Port 8765 -Device cuda:0
```

For one fast end-to-end integration episode:

```powershell
isaaclab.bat -p data_pipeline\mathscavator9000\teleop\teleop_collect.py `
  --browser --browser_port 8765 --test_stones `
  --collection_episodes 1 --device cuda:0 --viz none
```

The collector prints the local browser URL. Controls are:

- `A`/`D`: swing; `W`/`S`: boom; `Q`/`E`: stick; `F`/`R`: bucket.
- `Shift`: fast; `Ctrl`: fine.
- `1`, `2`, `3`, `4`: mark DIG, CARRY, DUMP, RETURN.
- `T`: start or finish; `X`: discard and reset; `Esc`: stop.

Only accepted episodes should be used downstream. Read each quality report;
do not bypass the phase order, monotonic annotations, return completion, or
other acceptance checks. Multi-episode randomized collection requires the
browser controller. Use the full pile for demonstrations intended for
training.

## 2. Export teleop and generate Mimic data

Export quality-passed teleop episodes into an Isaac Mimic source file:

```powershell
python -m data_pipeline.mathscavator9000.mimic.export_teleop_to_isaac_mimic `
  --teleop_root datasets\mathscavator9000\raw\teleop `
  --output datasets\mathscavator9000\work\privileged_state\excavator_mimic_source.hdf5
```

The exporter admits only demonstrations with valid, monotonic DIG/CARRY/DUMP/
RETURN annotations. Smoke-test Mimic before a long run:

```powershell
isaaclab.bat -p data_pipeline\mathscavator9000\mimic\isaac_mimic_generate.py `
  --input datasets\mathscavator9000\work\privileged_state\excavator_mimic_source.hdf5 `
  --output datasets\mathscavator9000\work\privileged_state\mimic_smoke.hdf5 `
  --result artifacts\mimic\mimic_smoke.json `
  --num_trials 1 --test_stones --device cuda:0 --viz none
```

A production-shaped balanced run writes only to `work/` until it passes QA:

```powershell
isaaclab.bat -p data_pipeline\mathscavator9000\mimic\isaac_mimic_generate.py `
  --input datasets\mathscavator9000\work\privileged_state\excavator_mimic_source.hdf5 `
  --output datasets\mathscavator9000\work\privileged_state\mimic_generated.hdf5 `
  --result artifacts\mimic\mimic_generated.json `
  --num_trials 1200 --num_successes 500 `
  --truck_layout random --target_left_successes 250 --target_right_successes 250 `
  --ramp_elevation_range_m 0.25 --enable_collision_gate `
  --collision_free_sources_only --checkpoint_every 10 `
  --device cuda:0 --viz none
```

Treat those counts as a run plan, not a guarantee: inspect acceptance and
failure statistics before release. Use `--resume_from` only with a compatible
BC-ready dataset. Legacy repair flags are migrations, not default generation
options.

The scripts in `data_pipeline/mathscavator9000/transforms/` have distinct
roles:

- `convert_teleop_to_hdf5.py` replays accepted teleop into the v4 50-D schema.
- `generate_dataset.py` performs joint-space augmentation; it is not Isaac
  Mimic.
- `relabel_v4_executed_actions.py` is a v3-to-v4 migration tool.
- `canonicalize_side_dataset.py` maps physically balanced left/right layouts
  to canonical-left coordinates while retaining provenance.

Do not chain these merely because they exist. Apply only the transformation
required by the input dataset's manifest.

## 3. Train the privileged teacher

The teacher is a BC Transformer over privileged simulator state, not a vision
model or VLA. It consumes ten 50-D observations at 10 Hz and predicts four
normalized joint-rate actions. See
[`models/mathscavator9000/teacher_bc_transformer/README.md`](models/mathscavator9000/teacher_bc_transformer/README.md)
for the schema and checkpoint evidence.

Fetch the selected LFS artifacts before training or evaluation, then confirm
the pull delivered content rather than pointers:

```powershell
git lfs pull
git lfs ls-files -s
```

Sizes reported in MB indicate real content; a file still stored as a pointer is
well under 1 KB. An LFS object id is the file's SHA-256, so
`Get-FileHash <path> -Algorithm SHA256` both verifies the artifact against
`git lfs ls-files -s` and produces the checkpoint hash required with every
benchmark result.

The selected training recipe is:

```powershell
isaaclab.bat -p models\mathscavator9000\teacher_bc_transformer\train_bc_transformer.py `
  --dataset datasets\mathscavator9000\curated\privileged_state\isaac_mimic_loading_cycles_500\isaac_mimic_loading_cycles_500.hdf5 `
  --output_dir models\mathscavator9000\teacher_bc_transformer\runs `
  --name bc_xfmr_mimic500_return_complete_v4_canonical_left_rw15 `
  --epochs 1800 --save_every 100 `
  --context_length 10 --embed_dim 512 --num_layers 6 --num_heads 8 `
  --lr 1e-4 --seed 101 --batch_size 100 --steps_per_epoch 100 `
  --filter_key train --valid_key valid --cache_mode all `
  --no-normalize_obs --supervise_all_steps `
  --return_sample_weight 1.5 --device cuda:0
```

For a code-path smoke test, use an inspection sample, a new run name, and five
epochs. Never present a smoke-trained checkpoint as a useful policy.

The selected teacher is epoch 1600, not simply the final epoch. Evaluate it
closed-loop on matched seeds:

```powershell
$Checkpoint = "models\mathscavator9000\teacher_bc_transformer\runs\bc_xfmr_mimic500_return_complete_v4_canonical_left_rw15\20260726084024\models\model_epoch_1600.pth"

isaaclab.bat -p models\mathscavator9000\teacher_bc_transformer\eval_policy.py `
  --checkpoint $Checkpoint --num_episodes 50 --horizon_s 25 --seed 211 `
  --randomize_scene --ramp_elevation_range_m 0.25 `
  --partial_success_mass_kg 500 --success_mass_kg 700 `
  --max_spillage_ratio 0.2 --side_canonicalization auto `
  --device cuda:0 --viz none `
  --output models\mathscavator9000\teacher_bc_transformer\eval\live_demo\reproduction_epoch1600_seed211.json
```

Policy selection is based on closed-loop task gates, not validation loss
alone. Report these separately:

- partial load: at least 500 kg retained in the bed;
- strict load: at least 700 kg and carry-start spillage below 20%;
- return: at least 10 RETURN steps and 50% swing progress;
- complete cycle: strict load, return completion, and zero collision steps.

Use repeatable `--checkpoint` arguments for a matched-seed checkpoint sweep.
Record the task preset, CLI overrides, seed, horizon, and checkpoint hash with
every benchmark result.

## 4. Collect teacher-labelled multimodal data

`student_bc_transformer/collect.py` restores the privileged teacher and records
synchronized RGB, depth, lidar, proprioception, executed actions, and task
labels. Its default contract intentionally records the clean task renderer and
stores `collection=none_clean_render` in the HDF5 visual-domain metadata. Start
with the minimum two episodes needed for a train/validation split:

```powershell
isaaclab.bat -p models\mathscavator9000\student_bc_transformer\collect.py `
  --target_demos 2 --max_attempts 6 `
  --output datasets\mathscavator9000\work\multimodal_perception\student_smoke.hdf5 `
  --device cuda:0 --viz none

isaaclab.bat -p models\mathscavator9000\student_bc_transformer\qa_dataset.py `
  --dataset datasets\mathscavator9000\work\multimodal_perception\student_smoke.hdf5 `
  --verify_teacher_hash `
  --output artifacts\datasets\student_smoke_qa.json
```

For a real collection, increase `--target_demos`, set a finite
`--max_attempts`, retain `--accept cycle`, and keep the success gates aligned
with teacher evaluation. Run QA before merging or promoting any shard. Do not
mix shards with different task contracts, sensor shapes, teacher hashes, or
side conventions.

`run_production_no_cosmos.ps1` is a local orchestration helper with launcher
and workspace assumptions; do not treat it as the portable public entry
point. Prefer the direct collection, QA, merge, and training commands until
that helper is made fully relative and tested.

### Optional Replicator appearance randomization

Replicator is the optional simulator-side domain-randomization layer for this
stage. Use it to collect teacher-labelled sensor frames under coherent changes
to scene lighting and camera response while leaving geometry, contacts,
physics, observations other than RGB, teacher actions, and success gates
unchanged. Keep a clean-render baseline and clean validation split; visual
randomization supplements the baseline rather than replacing it.

Subsystem ownership is:

- `data_pipeline/mathscavator9000/replicator/appearance_presets.json` owns the
  named `golden_hour` and `overcast` presets;
- `data_pipeline/mathscavator9000/replicator/appearance.py` loads and applies
  the presets; and
- `tools/simulation/record/mathscavator9000/replicator_excavation.py` validates
  the appearance path and records preview rollouts.

The preview recorder writes MP4s and rollout reports, not synchronized HDF5
training episodes. Never train from those videos or describe them as dataset
shards. The current `collect.py` clean-render contract has no `--preset` flag;
therefore Replicator collection is an explicit extension point, not silently
active behavior. When implementing it, reuse `appearance.py` in the collector,
apply one preset at episode reset before the first recorded sensor sample, and
record at least the preset name, preset/config version or hash, visual seed,
and clean-versus-randomized status in both root and episode metadata. Balance
presets across train episodes, reserve clean or separately held-out visual
conditions for evaluation, and reject merges whose appearance provenance is
missing.

Replicator variation must remain appearance-only. Do not add an external
worksite or equipment package, and do not introduce CAT or R920 assets. The
approved sample is limited to the MathWorks excavator, Komatsu HD785-class
truck, stone pile, and ramp. Do not call `rep.orchestrator.step()` while the
Isaac Lab task owns the running simulation timeline; use the configured RTX
camera bridge so physics and sensor capture continue to advance.

Validate the optional path with ignored preview recordings before collecting a
large shard:

```powershell
git lfs pull

isaaclab.bat -p tools\simulation\record\mathscavator9000\replicator_excavation.py `
  --accept cycle --max-attempts 10 `
  --device cuda:0 --viz none
```

With no `--preset`, the recorder covers both presets. Draft videos and JSON
reports remain under `artifacts/replicator/mathscavator9000/`. For a curated
preview only, use `--publish-media --overwrite` after inspection; this requires
FFmpeg and writes only H.264 MP4s to `media/replicator/`. Never copy the JSON
reports into `media/`. Public previews must pass the strict cycle gate: at
least 700 kg retained, less than 20% spillage, return completion, and zero
collision steps.

### Train-time RGB color jitter

Color jitter is the inexpensive second layer of appearance robustness. Unlike
Replicator, it does not rerender the scene or create another dataset: it
perturbs RGB tensors online during training while keeping the original HDF5
frames, depth, LiDAR, actions, and labels unchanged. The multimodal BC trainer
enables the validated playground recipe by default with
`--rgb_augmentation color_crop`:

- brightness, contrast, and saturation jitter: `0.4` each;
- hue jitter: `0.08`; and
- random crop: `320 x 192` input to `304 x 176`.

The implementation is `ColorCropRandomizer` in
`models/mathscavator9000/student_bc_transformer/robomimic_extensions.py`, and
the values are serialized into the Robomimic checkpoint configuration by
`train.py`. During evaluation, color jitter becomes the identity transform and
the crop becomes a center crop. Do not bake augmented copies into the HDF5,
apply RGB jitter to depth or LiDAR, or enable stochastic jitter in validation
and closed-loop evaluation.

For pi0.5, use the pinned OpenPI image transforms rather than stacking the BC
randomizer on top. The validated playground recipe used brightness `0.3`,
contrast `0.4`, and saturation `0.5`; the front/base stream additionally used
a 95% random crop and up to five degrees of rotation, while side streams used
photometric jitter without that geometric perturbation. Verify those upstream
transforms against the pinned OpenPI commit before reporting a run, and do not
bake a second offline color-jitter pass into the LeRobot videos.

Evaluate clean, Replicator-only, color-jitter-only, and combined variants as
separate ablations on the same policy seeds and unchanged physics distribution.
Do not attribute a gain to Replicator or color jitter without a matched clean
baseline.

## 5. Train and evaluate the multimodal BC baseline

The intermediate student in
`models/mathscavator9000/student_bc_transformer/` is a useful perception-policy
baseline and pipeline check before OpenPI. It can train directly from either a
current Student-v2 HDF5 or the frozen Phase-3 VLA-source HDF5. The latter is
Robomimic-style HDF5, not LeRobot; the trainer validates `phase3_contract` and
provides missing legacy environment metadata in memory without rewriting the
32 GB source. Train only on a QA-passed dataset:

```powershell
isaaclab.bat -p models\mathscavator9000\student_bc_transformer\train.py `
  --dataset datasets\mathscavator9000\curated\multimodal_perception\teacher_labeled_loading_cycles_525\teacher_labeled_loading_cycles_525.hdf5 `
  --output_dir models\mathscavator9000\student_bc_transformer\runs `
  --name student_bc_phase3_rgbd_lidar `
  --modalities proprio,rgb,depth,scan `
  --rgb_augmentation color_crop --range_augmentation `
  --device cuda:0
```

The BC baseline consumes 18-D proprioception, front RGB-D, and LiDAR. It does
not consume the VLA converter's derived 21-D state or the two side RGB streams.
The Phase-3 union has mixed clean/recovery lineage and no single teacher hash,
so do not use `qa_dataset.py --verify_teacher_hash` on it. Continue using that
flag for Student-v2 teacher-collected shards.

Evaluate closed-loop with the same task gates and seeds used for comparison:

```powershell
isaaclab.bat -p models\mathscavator9000\student_bc_transformer\eval.py `
  --checkpoint models\mathscavator9000\student_bc_transformer\runs\<run>\models\<checkpoint>.pth `
  --num_episodes 20 --horizon_s 25 --seed 211 `
  --device cuda:0 --viz none `
  --output models\mathscavator9000\student_bc_transformer\eval\live_demo\evaluation.json
```

Do not compare teacher and student results unless the environment overrides,
randomization, success gates, horizon, and seeds match.

## 6. Train the pi0.5 VLA student

OpenPI work runs in Ubuntu WSL. The integration supports only OpenPI commit
`15a9616a00943ada6c20a0f158e3adb39df2ccac`. Keep OpenPI as a sibling checkout;
do not vendor it into this repository and do not recreate the removed
`openpi_patch` tree. The maintained extension is
`models/mathscavator9000/student_vla_pi05/openpi_integration/`.

Prepare the pinned OpenPI environment:

```bash
export PLAYGROUND="$(pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-../openpi}"
export OPENPI_VENV="${OPENPI_VENV:-$HOME/.venvs/openpi-excavator}"
export UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"

bash models/mathscavator9000/student_vla_pi05/setup_wsl.sh
```

Convert the frozen multimodal train split 1:1 into LeRobot format:

```bash
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}"

"$OPENPI_VENV/bin/python" \
  models/mathscavator9000/student_vla_pi05/convert_phase3_to_lerobot.py \
  --input datasets/mathscavator9000/curated/multimodal_perception/teacher_labeled_loading_cycles_525/teacher_labeled_loading_cycles_525.hdf5 \
  --repo-id local/student_excavator_pi05_phase3_union525 \
  --split train --existing-critical-weight 1 --targeted-critical-weight 1
```

Use a separate repository ID for the validation split. Preserve
`excavator_conversion.json`; the training launcher requires exactly 500
converted training episodes, 125,000 unique frames, 21-D state, and a 1.0
weighted-to-unique ratio.

Compute normalization statistics after conversion and before training:

```bash
export UV_PROJECT_ENVIRONMENT="$OPENPI_VENV"
cd "$OPENPI_ROOT"
CONFIG_NAME=pi05_student_excavator_phase3_lora \
REPO_ID=local/student_excavator_pi05_phase3_union525 \
"$UV_BIN" run --no-dev python \
  "$PLAYGROUND/models/mathscavator9000/student_vla_pi05/compute_norm_stats.py"
cd "$PLAYGROUND"
```

Run the real one-update GPU smoke test, then the full job:

```bash
bash models/mathscavator9000/student_vla_pi05/smoke_train_wsl.sh
bash models/mathscavator9000/student_vla_pi05/train_phase3_wsl.sh
```

The selected recipe needs a 32 GB-class GPU, no more than 4 GiB baseline VRAM,
microbatch 1, gradient accumulation 4, effective batch 4, and 20,000 optimizer
steps. It starts from pi0.5 base and disables EMA. Do not change those facts
while claiming reproduction of the selected run. Set `ALLOW_RESUME=1` only
when the checkpoint contains resumable optimizer state; the distributed step
17000 deployment checkpoint deliberately does not.

Serve the selected checkpoint from WSL:

```bash
bash models/mathscavator9000/student_vla_pi05/serve_phase3_checkpoint_wsl.sh 17000 8000
```

Then evaluate closed-loop from Windows PowerShell:

```powershell
isaaclab.bat -p models\mathscavator9000\student_vla_pi05\eval.py `
  --viz kit --device cuda:0 --host 127.0.0.1 --port 8000 `
  --checkpoint_label 17000-live-visual --num_episodes 2 --horizon_s 25 `
  --execution_horizon 8 --success_mass_kg 700 --max_spillage_ratio 0.2 `
  --bed_xy_estimator models\mathscavator9000\student_vla_pi05\artifacts\bed_xy_estimator_v5_calibrated.pt `
  --seed 17500 `
  --output models\mathscavator9000\student_vla_pi05\eval\live_demo\visual_run.json
```

The evaluator requires a positive even episode count because it pairs left
and right truck layouts. A live run must use fresh observations from the
simulator; do not represent trajectory replay as neural-policy evaluation.

## Assets and robot changes

- Resolve asset paths through repository helpers or relative references; never
  commit machine-specific absolute paths.
- Preserve the difference between the kinematic task truck and physically
  rigged truck.
- Keep USD source files, generated runtime layers, textures, and their licenses
  together under the owning asset directory.
- Regenerate outputs through `tools/` into `artifacts/` first. Mutate tracked
  assets only with an explicit authoring flag such as `--publish`, `--write`,
  or `--in-place` and only when the task calls for it.
- If a USD or robot contract changes, run the corresponding tests under
  `tests/integration/usd/` or `tests/integration/sim/` and update the owning
  README.

## Testing and validation

The source-of-truth CI workflow is
[`core-tests.yml`](.github/workflows/core-tests.yml). Reproduce its gate with:

```powershell
python -m pip install -r requirements-dev.txt
python -m ruff check --select E9,F63,F7,F82 tests data_pipeline models robots tools
python -m pytest tests\unit tests\contracts `
  -m "not requires_torch and not requires_opencv and not slow" -q
```

Start with the narrowest relevant suite while editing, then run that CI gate
before finishing a Python change. The equivalent lightweight test-only setup
is:

```powershell
python -m pip install -r requirements-test.txt
python -m pytest tests\unit tests\contracts `
  -m "not requires_torch and not requires_opencv and not slow" -q
```

The fuller offline gate, using Isaac Lab's Python environment for dependencies,
is:

```powershell
isaaclab.bat -p -m pytest tests -m "not sim and not artifact_full" -q
```

Useful focused suites are:

```powershell
python -m pytest tests\integration\browser -q
isaaclab.bat -p -m pytest tests\integration\usd -q
isaaclab.bat -p -m pytest tests -m slow -q
```

Choose additional validation from the files changed:

| Change | Minimum additional validation |
| --- | --- |
| documentation or paths | resolve local links/paths and run `git diff --check` |
| pure Python behavior | nearest unit test, then the CI gate |
| shared schema, task preset, or dataset contract | relevant `tests/contracts` cases and inspect a committed sample |
| browser teleop/HUD | `tests/integration/browser` plus one collector smoke launch |
| USD or asset catalog | `tests/integration/usd` and the owning read-only asset check |
| robot dynamics, sensors, or physics | relevant simulator-marked test and one headless or visual Isaac launch |
| teacher or student trainer | a tiny run that completes one genuine optimizer update |
| policy evaluator or success gate | a closed-loop episode and inspection of its JSON metrics |

## Code style and change conventions

`pyproject.toml` is authoritative. Python targets 3.12, uses a 120-character
line limit and LF endings, and enables Ruff `E`, `F`, and `I` rules. Tests alone
ignore line-length diagnostics. The repository-wide style check is:

```powershell
python -m ruff check tests data_pipeline models robots tools
```

Preserve the intentional import boundary in simulator entry points: parse CLI
arguments, launch `AppLauncher`, and only then import modules requiring the Kit
runtime. The global Ruff `E402` exclusion exists for that pattern; it is not a
reason to scatter ordinary imports through a file.

Add or update the nearest test whenever behavior, a data contract, or a public
CLI changes. Update the owning README and this file when a canonical command,
runtime requirement, selected artifact, or repository-wide rule changes. Keep
new scripts import-safe and put execution behind `if __name__ == "__main__":`
when practical.

Simulation-marked and full-artifact tests are opt-in because they may launch
Kit, allocate substantial VRAM, or require local large files. Do not weaken a
contract test because the local machine lacks an optional artifact; use the
documented marker/skip behavior. Run `python -m ruff check .` for Python changes
after installing `requirements-dev.txt`.

For a simulator-facing change, verify at least one actual launch in addition
to offline tests. For training changes, complete the smallest genuine optimizer
update in the correct runtime. For policy/evaluation changes, inspect the
generated JSON and, when visual behavior matters, run `--viz kit` rather than
inferring success from process exit alone.

## Generated files, Git, and licensing

- `artifacts/`, `datasets/**/work/`, logs, generated training runs, and
  `models/**/eval/live_demo/` are working output and should remain untracked.
- Existing curated benchmark summaries may stay tracked; place routine or
  exploratory evaluation output in `eval/live_demo/` or `artifacts/`.
- The full multimodal source HDF5 (about 32.2 GiB) and pi0.5 step-17000
  checkpoint (about 5.9 GiB) are intentionally available locally but ignored
  by Git. Do not force-add them.
- The selected teacher checkpoint and curated privileged dataset are Git LFS
  artifacts. Do not replace pointers with ordinary Git blobs.
- Before staging, inspect `git status`, `git diff`, and ignored files. Preserve
  unrelated user changes in this intentionally evolving worktree.
- Never delete or overwrite a user's dataset, checkpoint, recording, or render
  unless the request explicitly names that material.
- Original repository code, documentation, generated dataset annotations and
  trajectories, and project-trained model artifacts are Apache-2.0, copyright
  2026 Serge Haziyev. Preserve `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`,
  and `third_party_licenses/`.
- Third-party assets and models retain their own terms. Check their source and
  license before redistribution; repository licensing does not relicense them.
- OpenPI-related model redistribution may have terms beyond the repository's
  Apache-2.0 license. Verify the applicable OpenPI checkpoint terms before
  publishing a VLA checkpoint.

## Definition of done

A change is complete when the owning code and README agree, paths are
repository-relative, generated output is in the correct lifecycle directory,
the narrow relevant tests pass, and at least one realistic smoke run has
exercised any changed simulator or training boundary. Report the exact command,
runtime, seed/config, and test result. If a large artifact or GPU-dependent
check was unavailable, state that explicitly rather than claiming validation.
