# pi0.5 VLA student

This directory contains the pi0.5 vision-language-action student for the
excavator loading task. It converts teacher-labelled multimodal demonstrations
to LeRobot, installs a small repository-owned extension into a pinned OpenPI
checkout, trains LoRA adapters from the untouched pi0.5 base checkpoint, and
evaluates the served policy closed-loop in Isaac Lab.

At 10 Hz, the selected policy consumes synchronized front, left, and right cab
RGB images, a deployable 21-dimensional machine state, and a single-task
language prompt. OpenPI predicts a 16-step chunk of normalized joint-rate
commands for swing, boom, stick, and bucket. The selected evaluation protocol
executes the first eight actions before querying the policy again.

Unlike the [privileged teacher](../teacher_bc_transformer/README.md), this
policy does not receive simulator bucket mass, delivered mass, phase, contact,
or ground-truth truck geometry. Two of its state features are supplied by a
separate deployable bed-center estimator, and one is derived online from LiDAR
and excavator forward kinematics. This makes it a perception policy, but it is
still a simulation result rather than a claim of real-machine deployment.

```text
privileged teacher rollouts plus recovery collection
        ->
frozen three-camera HDF5 (525 episodes)
        ->
1:1 LeRobot conversion (500 train / 25 validation)
        ->
OpenPI normalization statistics
        ->
fresh pi0.5-base LoRA training with gradient accumulation
        ->
served step-17000 policy
        ->
closed-loop Isaac Lab checkpoint evaluation
```

## Included snapshot

| Path | Purpose |
|---|---|
| [`convert_phase3_to_lerobot.py`](convert_phase3_to_lerobot.py) | Converts one HDF5 split into the selected three-camera, 21-D LeRobot contract and writes `excavator_conversion.json`. |
| [`setup_wsl.sh`](setup_wsl.sh) | Installs the repository-owned extension into the pinned OpenPI checkout and prepares its dedicated environment. |
| [`student_excavator_phase3_config.py`](openpi_integration/student_excavator_phase3_config.py) | Defines the retained pi0.5 LoRA model, data transforms, optimizer schedule, and policy metadata. |
| [`student_excavator_phase3_policy.py`](openpi_integration/student_excavator_phase3_policy.py) | Maps the three RGB views and 21-D state to OpenPI inputs and returns the four physical action dimensions. |
| [`train_accum.py`](openpi_integration/train_accum.py) | Adds memory-efficient gradient accumulation and optional held-out validation to the pinned OpenPI trainer. |
| [`compute_norm_stats.py`](compute_norm_stats.py) | Computes OpenPI state and action normalization statistics for an explicit LeRobot repository ID. |
| [`smoke_train_wsl.sh`](smoke_train_wsl.sh) | Runs one real effective-batch-four optimizer update without writing a large checkpoint. |
| [`train_phase3_wsl.sh`](train_phase3_wsl.sh) | Enforces the selected dataset and GPU contracts, then launches the 20,000-step run. |
| [`serve_phase3_checkpoint_wsl.sh`](serve_phase3_checkpoint_wsl.sh) | Resolves a local, active-run, or preserved checkpoint and serves it through OpenPI. |
| [`eval.py`](eval.py) | Runs a served policy closed-loop against paired left/right Isaac Lab scenes. |
| [`evaluate_phase3_checkpoints.ps1`](evaluate_phase3_checkpoints.ps1) | Screens multiple checkpoints on one matched scene sequence. |
| [`bed_xy_estimator_v5_calibrated.pt`](artifacts/bed_xy_estimator_v5_calibrated.pt) | Calibrated bed-center perception front end, distributed through Git LFS. |

The exact source dataset is
`datasets/mathscavator9000/curated/multimodal_perception/teacher_labeled_loading_cycles_525/teacher_labeled_loading_cycles_525.hdf5`.
It is an external-required artifact rather than a published repository file.
It contains 525 episodes and 131,250 policy steps, split into 500 training and
25 validation episodes. Its
[`manifest.json`](../../../datasets/mathscavator9000/curated/multimodal_perception/teacher_labeled_loading_cycles_525/manifest.json)
records the 34,583,660,927-byte source hash and release contract. A small
schema sample is available as
[`inspection_sample_2episodes_8frames.hdf5`](../../../datasets/mathscavator9000/curated/multimodal_perception/teacher_labeled_loading_cycles_525/inspection_sample_2episodes_8frames.hdf5).

The full HDF5 and the 5.9 GiB deployment checkpoint are intentionally ignored
by Git and must already exist locally. The inspection sample and bed-center
estimator are the published artifacts in this package.

## Policy contract

### Input: three RGB views, 21-D state, and task prompt

Every observation is expressed in the physical machine frame. The policy does
not use the teacher dataset's left-side canonicalization.

| Input | Shape | Contract |
|---|---:|---|
| Front cab RGB | `192 x 320 x 3` | `uint8`, same 10 Hz policy step as state and actions. |
| Left cab RGB | `192 x 320 x 3` | Separate side view; it must not duplicate the front or right stream. |
| Right cab RGB | `192 x 320 x 3` | Separate side view; it must not duplicate the front or left stream. |
| Machine state | `(21,)` | Physical-frame proprioception plus three perception-derived features. |
| Prompt | string | One loading-cycle instruction from the single-task paraphrase set. |

The ordered state layout is:

| Indices | Contents |
|---:|---|
| 0-3 | Normalized swing, boom, stick, and bucket joint positions. |
| 4-7 | Joint velocities divided by 2 rad/s. |
| 8-11 | Previously executed swing, boom, stick, and bucket commands. |
| 12-14 | Cab IMU linear acceleration expressed in units of gravity. |
| 15-17 | Cab IMU angular velocity divided by 2 rad/s. |
| 18 | Estimated bucket-low-point clearance above the truck-bed rim, divided by 4 m. |
| 19-20 | Estimated bed-center-minus-bucket X/Y displacement, divided by 10 m. |

The authoritative ordered names are `PROPRIO_NAMES` in
[`bed_xy_contracts.py`](bed_xy_contracts.py). The 18-D base state comes from
joint encoders, previous commands, and the cab IMU. Clearance is computed
online from LiDAR and excavator forward kinematics. Bed X/Y is predicted from
the three RGB views, the normalized LiDAR range/validity scan, and the 18-D
base state, then stabilized by the evaluator's episode tracker. A served 21-D
policy therefore requires `--bed_xy_estimator`.

Training rotates among four paraphrases of the same task, such as "load one
scoop of soil into the haul truck." This is a single-task language-conditioning
pilot, not evidence that the checkpoint follows arbitrary excavation
instructions.

### Output: normalized direct joint-rate chunks

The model has an action horizon of 16 steps, or 1.6 seconds at 10 Hz. Only the
first four OpenPI action dimensions are used:

| Index | Joint | `1.0` magnitude |
|---:|---|---:|
| 0 | swing | 1.30 rad/s |
| 1 | boom | 1.10 rad/s |
| 2 | stick | 1.10 rad/s |
| 3 | bucket | 1.10 rad/s |

Actions are clipped to `[-1, 1]` and applied as physical-machine-frame
`rate_direct` commands. With `--execution_horizon 8`, the evaluator executes
0.8 seconds of one predicted chunk open loop, discards the remainder, and
queries again. [`action_ensemble.py`](action_ensemble.py) also implements an
optional temporal ensemble, but it was not used to select checkpoint 17,000
and should be reported as a separate inference ablation.

## Required training data

`convert_phase3_to_lerobot.py` expects the frozen multimodal HDF5 to provide:

- non-overlapping `/mask/train` and `/mask/valid` episode lists;
- 250-step demonstrations sampled at 10 Hz;
- `obs/rgb`, `obs/rgb_left`, and `obs/rgb_right` arrays shaped
  `(K, 192, 320, 3)`;
- deployable `obs/proprio` arrays shaped `(K, 18)`;
- `estimated_clearance_m` and `estimated_bed_error_xy_m` arrays used to form
  state dimensions 18-20;
- teacher or recovery `actions` arrays shaped `(K, 4)` in the physical machine
  frame; and
- truck-side, collection-mode, and recovery-focus provenance for every
  episode.

The frozen release mixes clean teacher cycles and targeted recovery behavior:

| Source block | Total | Train | Validation |
|---|---:|---:|---:|
| Clean teacher | 395 | 376 | 19 |
| General recovery | 30 | 29 | 1 |
| Bed-centering recovery | 50 | 48 | 2 |
| High-clearance recovery | 30 | 29 | 1 |
| Return-stall recovery | 15 | 14 | 1 |
| Height-and-position recovery | 5 | 4 | 1 |
| **Total** | **525** | **500** | **25** |

All admitted episodes satisfy the source-selection contract: at least 700 kg
retained in the bed, carry-start spillage strictly below 20%, return
completion, and zero collision steps. The final resplit used seed 17,500 and
contains 248 left / 252 right training episodes and 15 left / 10 right
validation episodes.

The retained conversion is strictly 1:1. The training split becomes 500
LeRobot episodes and 125,000 unique frames; critical-window weights are both
one, so the weighted-to-unique ratio is exactly `1.0`. The training launcher
checks these values and the 21-D state width before allocating the GPU. Earlier
weighted-conversion options remain available for ablations but do not
reproduce the selected run.

Inspect the small HDF5 sample without launching Isaac Sim:

```powershell
python -m tools.datasets.inspect datasets\mathscavator9000\curated\multimodal_perception\teacher_labeled_loading_cycles_525\inspection_sample_2episodes_8frames.hdf5
```

## How the model is trained

Training runs under Ubuntu WSL in a dedicated environment against OpenPI commit
`15a9616a00943ada6c20a0f158e3adb39df2ccac`. OpenPI remains a sibling checkout;
it is not vendored into this repository. The installer copies two owned
modules into that checkout and adds one configuration registry entry.

The retained recipe is:

| Setting | Value |
|---|---:|
| Configuration | `pi05_student_excavator_phase3_lora` |
| Initialization | Untouched `pi05_base` parameters |
| Language backbone | Gemma 2B LoRA |
| Action expert | Gemma 300M LoRA |
| Action horizon | 16 steps |
| Training episodes / unique frames | 500 / 125,000 |
| Microbatch / gradient accumulation | 1 / 4 |
| Effective optimizer batch | 4 |
| Optimizer | AdamW, gradient norm clipped to 1.0 |
| Learning-rate schedule | 1,000-step warmup, cosine `5e-5` to `5e-6` |
| Optimizer steps / samples | 20,000 / 80,000 |
| Effective dataset passes | 0.64 |
| Checkpoint interval / retained grid | 1,000 / 5,000 steps |
| EMA | Disabled |
| OpenPI image transforms | Online from the pinned OpenPI configuration |

The repository-owned trainer streams four batch-one forward/backward passes
and averages their gradients before one optimizer update. Keeping the
microbatch loop outside the compiled graph is necessary to fit the selected
recipe on a 32 GB-class GPU. EMA is disabled so training does not retain a
second full parameter tree.

The launcher requires at least 30,000 MiB total GPU memory and no more than
4,096 MiB already in use. The validated workstation has an RTX 5090 with
32,607 MiB VRAM, 64 GB host RAM, and 48 GB assigned to WSL; the real one-update
smoke reached 26,878 MiB. Smaller GPUs are not a reproduced target for this
recipe. Do not overlap OpenPI training with Isaac Sim collection or rendering.

OpenPI applies its image transforms online. Do not bake color-jittered copies
into the LeRobot videos or stack the multimodal-BC randomizer on top of this
pipeline.

### Prepare pinned OpenPI

From an Ubuntu WSL shell at the repository root:

```bash
export PLAYGROUND="$(pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-../openpi}"
export OPENPI_VENV="${OPENPI_VENV:-$HOME/.venvs/openpi-excavator}"
export UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"

bash models/mathscavator9000/student_vla_pi05/setup_wsl.sh
```

`setup_wsl.sh` refuses an OpenPI checkout at a different commit. See the
[`OpenPI integration notes`](openpi_integration/README.md) for the three
repository-owned extension files and their roles.

### Convert the frozen source

Convert train and validation to separate LeRobot repository IDs. Preserve both
generated `excavator_conversion.json` manifests:

```bash
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}"

"$OPENPI_VENV/bin/python" \
  models/mathscavator9000/student_vla_pi05/convert_phase3_to_lerobot.py \
  --input datasets/mathscavator9000/curated/multimodal_perception/teacher_labeled_loading_cycles_525/teacher_labeled_loading_cycles_525.hdf5 \
  --repo-id local/student_excavator_pi05_phase3_union525 \
  --split train --existing-critical-weight 1 --targeted-critical-weight 1

"$OPENPI_VENV/bin/python" \
  models/mathscavator9000/student_vla_pi05/convert_phase3_to_lerobot.py \
  --input datasets/mathscavator9000/curated/multimodal_perception/teacher_labeled_loading_cycles_525/teacher_labeled_loading_cycles_525.hdf5 \
  --repo-id local/student_excavator_pi05_phase3_union525_valid \
  --split valid --existing-critical-weight 1 --targeted-critical-weight 1
```

Compute normalization statistics from the training conversion before either
the smoke test or full training:

```bash
export UV_PROJECT_ENVIRONMENT="$OPENPI_VENV"
cd "$OPENPI_ROOT"
CONFIG_NAME=pi05_student_excavator_phase3_lora \
REPO_ID=local/student_excavator_pi05_phase3_union525 \
"$UV_BIN" run --no-dev python \
  "$PLAYGROUND/models/mathscavator9000/student_vla_pi05/compute_norm_stats.py"
cd "$PLAYGROUND"
```

The output belongs under OpenPI's assets tree for the exact configuration and
training repository ID. Do not substitute statistics from the validation
conversion or another dataset.

### Reproduce the retained run

Run one real optimizer update first:

```bash
bash models/mathscavator9000/student_vla_pi05/smoke_train_wsl.sh
```

The smoke uses the final model, transforms, normalization statistics, data,
and gradient-accumulation path. It disables large checkpoint writes and cleans
its temporary checkpoint directory. Passing it verifies the code and memory
path; it does not produce a useful policy.

Launch the full job only after the smoke passes:

```bash
bash models/mathscavator9000/student_vla_pi05/train_phase3_wsl.sh
```

Set `OPENPI_VAL_REPO_ID=local/student_excavator_pi05_phase3_union525_valid` if
held-out validation loss should be logged by the repository-owned trainer.
Checkpoint choice must still be made from matched closed-loop rollouts, not
validation loss alone.

The active run is written beneath
`$OPENPI_ROOT/checkpoints/pi05_student_excavator_phase3_lora/student_phase3_union525_from_base/`.
The selected step 17,000 was copied out before OpenPI's 5,000-step retention
grid pruned it. Set `ALLOW_RESUME=1` only for a complete active checkpoint with
optimizer state. The repository-local deployment copy deliberately omits that
state and cannot resume training.

## Closed-loop evaluation and model selection

Evaluation uses two runtimes. OpenPI serves the checkpoint from WSL; Isaac Lab
runs the simulator and policy client from Windows. Each episode uses fresh
camera and state observations. Trajectory replay is not a policy evaluation.

The principal metrics match the teacher evaluation contract:

- **partial success:** at least 500 kg remains in the truck bed at episode end;
- **strict load success:** at least 700 kg remains in the bed and carry-start
  spillage is strictly below 20%;
- **return completion:** at least ten inferred RETURN steps and at least 50%
  swing progress toward the starting side;
- **complete-cycle success:** strict load success, return completion, and zero
  collision steps; and
- retained mass, spillage, dump clearance, action deltas, acceleration, and
  jerk as supporting diagnostics.

The evaluator alternates physical left/right truck layouts and requires a
positive even episode count. It samples the same truck pose and ramp-elevation
distribution as the selected teacher evaluation, uses the full 3,000-stone
pile, and disables reset-joint noise. `--rigged_truck` is a separate
articulation test and was not used for the selected checkpoint result.

### Serve checkpoint 17,000

In WSL, from the repository root:

```bash
export PLAYGROUND="$(pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-../openpi}"
bash models/mathscavator9000/student_vla_pi05/serve_phase3_checkpoint_wsl.sh 17000 8000
```

The script prefers the repository-local deployment checkpoint, then checks the
active and preserved OpenPI run directories. Wait until the server reports
that it is listening on port 8000.

### Reproduce the selected evaluation

In a second Windows PowerShell terminal, run the 20-episode seed-211 protocol:

```powershell
$IsaacLab = "isaaclab.bat"

& $IsaacLab -p models\mathscavator9000\student_vla_pi05\eval.py `
  --viz none --device cuda:0 `
  --host 127.0.0.1 --port 8000 `
  --checkpoint_label 17000 `
  --num_episodes 20 --horizon_s 25 --execution_horizon 8 `
  --success_mass_kg 700 --max_spillage_ratio 0.2 `
  --bed_xy_estimator models\mathscavator9000\student_vla_pi05\artifacts\bed_xy_estimator_v5_calibrated.pt `
  --seed 211 `
  --output models\mathscavator9000\student_vla_pi05\eval\phase3\reproduction_step17000_seed211.json
```

Replace `--viz none` with `--viz kit` and use `--num_episodes 2` for a short
interactive visual check. Add `--video_dir <directory>` to record synchronized
front and side views. The separate two-episode visual run with seed 17,500 is
not the 20-episode result used for checkpoint selection.

### Matched checkpoint screen

The retained screen used 20 randomized episodes per checkpoint, seed 211,
alternating ten left and ten right layouts, a 25-second horizon, action horizon
16, non-overlapping execution horizon 8, and the strict success gates above.

| Step | Partial success | Strict load success | Return completion | Complete cycle | Mean collision steps |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 65% | 30% | 80% | 20% | 7.95 |
| 10,000 | 90% | 70% | 70% | 30% | 3.70 |
| 15,000 | 80% | 40% | 95% | 40% | 0.40 |
| **17,000** | **90%** | **85%** | **80%** | **80%** | **0.00** |
| 20,000 | 85% | 70% | 75% | 50% | 0.40 |

Step 17,000 was retained instead of simply taking the final checkpoint. The
step-20,000 regression under the matched scene sequence is why training loss
or final-step status alone is not a safe selection rule.

### Selected step-17000 result

The selected checkpoint was evaluated on the seed-211 screen and a separate
20-episode seed-917 confirmation run. Both used the same environment,
thresholds, inference mode, and alternating side schedule.

| Metric | Seed 211 | Seed 917 | Combined |
|---|---:|---:|---:|
| Partial success (>=500 kg) | 18/20 - 90% | 19/20 - 95% | 37/40 - 92.5% |
| Strict load success (>=700 kg and spillage <20%) | 17/20 - 85% | 15/20 - 75% | 32/40 - 80% |
| Return completion | 16/20 - 80% | 17/20 - 85% | 33/40 - 82.5% |
| Zero-collision episodes | 20/20 - 100% | 19/20 - 95% | 39/40 - 97.5% |
| Complete-cycle success | 16/20 - 80% | 13/20 - 65% | 29/40 - 72.5% |
| Mean final retained mass | 1,129 kg | 1,181 kg | 1,155 kg |
| Mean spillage ratio | 15.03% | 12.55% | 13.79% |
| Complete-cycle success, left/right | 80% / 80% | 70% / 60% | 75% / 70% |

The local per-episode evidence is retained under
`models/mathscavator9000/student_vla_pi05/eval/phase3/` and is ignored by Git.
These results used the default kinematic teacher-task truck, Isaac Lab 3.0,
Isaac Sim 6.0.1, and no temporal ensemble.

### Representative seed-211 episodes

These episodes were evaluated sequentially in the retained seed-211 run, so
their indices include the simulator reset history that produced the reported
outcomes.

| Outcome | Episode | Side | Retained mass | Spillage | Return | Collision steps | Gate result |
|---|---:|---|---:|---:|---|---:|---|
| Complete-cycle success | 000 | Left | 1,410 kg | 7.4% | Complete | 0 | All gates passed. |
| Incomplete return | 003 | Right | 947 kg | 15.9% | Incomplete | 0 | Strict load passed; return failed. |
| Excessive spillage | 006 | Left | 1,065 kg | 39.5% | Incomplete | 0 | Mass passed; spillage and return failed. |
| Insufficient retained mass | 018 | Left | 228 kg | 80.9% | Incomplete | 0 | Partial, strict, spillage, and return gates failed. |
| No retained load | 019 | Right | 0 kg | 100.0% | Incomplete | 0 | No load was retained in the bed. |

## Artifact boundaries

The repository-local deployment checkpoint is
`models/mathscavator9000/student_vla_pi05/checkpoints/phase3_step_17000/`.
It contains 5.9 GiB of parameters, the matching normalization statistics, and
checkpoint metadata. Its 2.9 GiB optimizer/train state was deliberately
omitted, so it can be served but cannot resume training.

Run `git lfs install` and `git lfs pull` before evaluation so the calibrated
bed-center estimator is materialized. The full 32.2 GiB source HDF5, deployment
checkpoint, runtime logs, LeRobot conversion, and evaluation JSON files remain
local by design. Never silently substitute another dataset, normalization
asset, checkpoint step, OpenPI revision, task seed, or success contract.
