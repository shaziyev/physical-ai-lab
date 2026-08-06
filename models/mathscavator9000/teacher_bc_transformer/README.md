# Privileged BC-Transformer teacher

This directory contains the privileged-state teacher for the excavator loading
task. It learns a complete **dig â†’ carry â†’ dump â†’ return** cycle by behavior
cloning successful simulator demonstrations. At 10 Hz, the policy consumes one
second of low-dimensional simulator state and predicts normalized joint-rate
commands for swing, boom, stick, and bucket.

The teacher is intentionally not a perception policy: it uses state that is
easy to obtain in simulation but unavailable from ordinary robot cameras,
including bucket load, delivered mass, task-relative geometry, and contact
signals. Its main role is to execute reliable rollouts and provide action
labels for the multimodal students in [`student_bc_transformer`](../student_bc_transformer/README.md)
and [`student_vla_pi05`](../student_vla_pi05/README.md).

```text
human teleoperation
        â†“
accepted Isaac Lab Mimic demonstrations
        â†“
canonical-left robomimic HDF5 (500 episodes)
        â†“
offline BC-Transformer-GMM training
        â†“
closed-loop PhysX checkpoint evaluation
        â†“
selected epoch-1600 teacher â†’ student data collection
```

## Included snapshot

| Path | Purpose |
|---|---|
| [`train_bc_transformer.py`](train_bc_transformer.py) | Validates the dataset, builds the robomimic configuration, and trains offline. |
| [`return_weighted_dataset.py`](return_weighted_dataset.py) | Oversamples inferred RETURN-phase frames in the training split. |
| [`eval_policy.py`](eval_policy.py) | Restores one or more checkpoints and evaluates them closed-loop in Isaac Lab. |
| [`eval_metrics.py`](eval_metrics.py) | Computes retained-mass, spillage, clearance, contact, smoothness, and cycle metrics. |
| [`config.json`](runs/bc_xfmr_mimic500_return_complete_v4_canonical_left_rw15/20260726084024/config.json) | Exact robomimic configuration saved with the retained run. |
| [`model_epoch_1600.pth`](runs/bc_xfmr_mimic500_return_complete_v4_canonical_left_rw15/20260726084024/models/model_epoch_1600.pth) | Selected 72.4 MiB teacher checkpoint, distributed through Git LFS. |
| [`epoch1600_vla_strict_eval50_seed211.json`](eval/epoch1600_vla_strict_eval50_seed211.json) | Latest 50-episode evaluation under the strict VLA-aligned success contract. |
| [`return_complete_finalists1500_1600_eval50_seed211.json`](eval/return_complete_finalists1500_1600_eval50_seed211.json) | Historical matched 50-episode finalist evaluation under the earlier 1,000 kg mass-only success gate. |
| [`return_complete_epochs1500_1800_screen20.json`](eval/return_complete_epochs1500_1800_screen20.json) | Earlier 20-episode screen of epochs 1500–1800. |

The exact training dataset is
[`datasets/mathscavator9000/curated/privileged_state/isaac_mimic_loading_cycles_500/isaac_mimic_loading_cycles_500.hdf5`](../../../datasets/mathscavator9000/curated/privileged_state/isaac_mimic_loading_cycles_500/isaac_mimic_loading_cycles_500.hdf5).
It contains 500 successful episodes and 104,921 policy steps, split into 450
training and 50 validation episodes. A four-episode inspection subset is
available at [`inspection_sample_4episodes.hdf5`](../../../datasets/mathscavator9000/curated/privileged_state/isaac_mimic_loading_cycles_500/inspection_sample_4episodes.hdf5).

## Policy contract

### Input: privileged 50D state history

The checkpoint expects `flat` observations with shape `(10, 50)`: ten 50D
frames sampled at 10 Hz, representing one second of history. At the beginning
of an episode, the evaluator fills the history by repeating the first frame.
There are no RGB, depth, LiDAR, or goal inputs.

Observation schema v4 groups the 50 values as follows:

| Indices | Contents |
|---:|---|
| 0–7 | Four joint positions and four joint velocities. |
| 8–15 | Bucket position, velocity, lowest point, and curl. |
| 16–30 | Bucket/delivered mass, pit and dump geometry, collision/material/bed state, path length, and fixed 25-second episode progress. |
| 31–34 | Previously executed filtered swing, boom, stick, and bucket commands. |
| 35–38 | Three cylinder-load estimates and bucket reaction force. |
| 39–44 | IMU linear acceleration and angular velocity. |
| 45–49 | Four joint-target errors and signed truck distance. |

The authoritative ordered names are `OBS_NAMES` in
[`robots/mathscavator9000/constants.py`](../../../robots/mathscavator9000/constants.py). Several inputs,
especially mass, collision, material occupancy, and target-relative geometry,
make this a simulator-privileged teacher rather than a deployable real-world
policy.

The dataset and checkpoint use a canonical-left coordinate frame. Physical
right-side scenes are reflected into that frame before inference, and the
swing command is reflected back before execution. This lets one policy handle
balanced left- and right-side truck layouts.

### Output: normalized direct joint rates

The output is a four-element `rate_direct` action in this order:

| Index | Joint | `1.0` magnitude |
|---:|---|---:|
| 0 | swing | 1.30 rad/s |
| 1 | boom | 1.10 rad/s |
| 2 | stick | 1.10 rad/s |
| 3 | bucket | 1.10 rad/s |

Actions are clipped to `[-1, 1]` and applied at 10 Hz. Schema v4 stores the
executed direct-rate command, with no additional action EMA required at
inference.

## Required training data

`train_bc_transformer.py` expects a robomimic-compatible HDF5 file with:

- a `/data` group carrying `observation_schema_version=4` and
  `action_schema_version=4`;
- supported canonical-side metadata, unless `--allow_uncanonicalized` is used
  for an intentional ablation;
- one or more `/data/demo_*` groups with a `num_samples` attribute;
- `obs/flat` arrays shaped `(K, 50)` and `actions` arrays shaped `(K, 4)`;
- non-empty `/mask/train` and `/mask/valid` episode lists by default; and
- `joint_pos`, `load`, `in_bed`, and `bucket_mass_kg` per demonstration when
  `--return_sample_weight` is greater than `1.0`.

The retained dataset also includes `next_obs/flat`, rewards, dones, joint
targets/efforts, pressure proxies, IMU signals, bucket state, and delivered
mass. These fields support inspection, phase inference, and evaluation; the
policy loss itself uses `obs/flat` and `actions`.

The training set was produced from human teleoperation followed by Isaac Lab
Mimic generation and physics acceptance gates. It balances randomized physical
left/right truck layouts, varies ramp elevation by up to Â±0.25 m, requires a
return phase, rejects physical truck contact, and then canonicalizes both sides
to the left policy frame.

Inspect the small sample without launching Isaac Sim:

```powershell
python -m tools.datasets.inspect datasets\mathscavator9000\curated\privileged_state\isaac_mimic_loading_cycles_500\inspection_sample_4episodes.hdf5
```

## How the model is trained

Training is offline; Isaac Sim is not launched. The wrapper configures
robomimic 0.3.0 as `BC_Transformer_GMM` with these retained-run settings:

| Setting | Value |
|---|---:|
| Policy parameters | 18,962,053 |
| Transformer context | 10 frames / 1 second |
| Embedding, layers, heads | 512, 6, 8 |
| Action head | 5-component Gaussian mixture |
| Transformer supervision | all context steps |
| Batch size | 100 |
| Optimizer / learning rate | Adam / `1e-4` |
| Steps per epoch | 100 |
| Training epochs | 1,800 |
| Checkpoint interval | 100 epochs |
| Observation normalization | disabled |
| HDF5 cache | all |
| Seed | 101 |
| RETURN sampling weight | 1.5 |

RETURN weighting uses trajectory signals to infer cycle phases and samples
RETURN frames at 1.5 times their ordinary probability. This addresses the
comparatively short return portion without changing the validation sampler.

The trainer records validation loss but deliberately disables simulator
rollouts during optimization. Validation loss measures action imitation, not
whether accumulated closed-loop errors still complete the excavation cycle.
Consequently, checkpoints are selected later through matched PhysX rollouts.

### Reproduce the retained run

Install Isaac Lab/Isaac Sim, make `isaaclab.bat` available on `PATH`, install
the repository dependencies including `robomimic==0.3.0`, and run from the
repository root:

```powershell
$IsaacLab = "isaaclab.bat"

& $IsaacLab -p models\mathscavator9000\teacher_bc_transformer\train_bc_transformer.py `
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

Each run is written to
`models/mathscavator9000/teacher_bc_transformer/runs/<name>/<timestamp>/`. robomimic saves its resolved
configuration, terminal/TensorBoard logs, and checkpoints under `models/`.
Use `--wandb` only if external experiment logging is desired.

For a short plumbing check, replace the dataset with the four-episode sample
and use `--epochs 5 --save_every 5 --name smoke`. That verifies loading and
checkpoint creation; it does not produce a useful policy.

## Closed-loop evaluation and model selection

Evaluation launches Isaac Lab, restores the checkpoint through robomimic, and
runs the policy at 10 Hz against the PhysX task. `--checkpoint` is repeatable,
so a checkpoint sweep can share one simulator launch.

The principal metrics are:

- **partial success:** at least 500 kg remains in the truck bed at episode end;
- **strict success:** at least 700 kg remains in the truck bed and spillage is
  strictly below 20%, matching the latest VLA evaluation contract;
- **return completion:** at least ten inferred RETURN steps and at least 50%
  swing progress back toward the starting side;
- **complete-cycle success:** strict success, return completion, and zero
  collision steps;
- **spillage:** carried bucket mass at the inferred DIG-to-CARRY transition
  that is not subsequently retained in the truck bed;
- **dump clearance:** bucket-lowest-point height above the bed rim when load
  decreases over the bed; and
- action deltas/reversals plus boom acceleration and jerk as smoothness
  diagnostics.

Stone counts are diagnostics only; success is determined from final retained
bed mass and the strict spillage gate. Checkpoints should be compared using
identical seeds, scene randomization, horizon, thresholds, and smoothing
settings.

`--success_mass_kg` defaults to `TARGET_SUCCESS_DELIVERED_MASS_KG`, which is
1,000 kg from the earlier mass-only contract. The strict VLA-aligned gate is
700 kg, so pass `--success_mass_kg 700` and `--max_spillage_ratio 0.2`
explicitly on every strict evaluation; omitting them silently scores the run
against a different success contract.

With `--randomize_scene`, truck layouts alternate strictly by episode index:
even indices are physical-left and odd indices are physical-right. Use an even
`--num_episodes` so the two sides stay balanced. Two episodes is the smallest
run that exercises both layouts and therefore both directions of the
canonical-left reflection.

Reproduce the selected checkpoint's matched evaluation protocol:

```powershell
$Checkpoint = "models\mathscavator9000\teacher_bc_transformer\runs\bc_xfmr_mimic500_return_complete_v4_canonical_left_rw15\20260726084024\models\model_epoch_1600.pth"

& $IsaacLab -p models\mathscavator9000\teacher_bc_transformer\eval_policy.py `
  --checkpoint $Checkpoint `
  --num_episodes 50 --horizon_s 25 --seed 211 `
  --randomize_scene --ramp_elevation_range_m 0.25 `
  --partial_success_mass_kg 500 --success_mass_kg 700 `
  --max_spillage_ratio 0.2 `
  --side_canonicalization auto --device cuda:0 --viz none `
  --output models\mathscavator9000\teacher_bc_transformer\eval\live_demo\reproduction_epoch1600_vla_strict_seed211.json
```

Replace `--viz none` with `--viz kit` to watch the rollout. Add
`--video_dir <directory>` to save one cab-view MP4 per episode. Repeat
`--video_episode <zero-based-index>` to record only selected episodes; the
evaluator still runs the intervening episodes so simulator reset history and
outcomes remain reproducible. Extra policy-side boom smoothing is disabled by
default because v4 demonstrations already contain executed commands.

`--viz` comes from Isaac Lab's `AppLauncher` as an alias of `--visualizer`, so
it is absent from this script's own parser. Omitting it runs headless.

### Two-episode visual demonstration

The shortest way to watch the selected teacher work: one left-side and one
right-side episode against the full 3,000-stone pile under the strict gates,
roughly three minutes including Kit startup.

```powershell
& $IsaacLab -p models\mathscavator9000\teacher_bc_transformer\eval_policy.py `
  --checkpoint $Checkpoint `
  --num_episodes 2 --horizon_s 25 --seed 211 `
  --randomize_scene --ramp_elevation_range_m 0.25 `
  --partial_success_mass_kg 500 --success_mass_kg 700 `
  --max_spillage_ratio 0.2 `
  --side_canonicalization auto --device cuda:0 --viz kit `
  --output models\mathscavator9000\teacher_bc_transformer\eval\live_demo\visual_demo.json
```

Episode 000 is physical-left and episode 001 is physical-right. Two episodes
demonstrate the policy; they do not reproduce the 50-episode benchmark below,
and a two-episode result should never be reported as a success rate.

### Latest VLA-aligned epoch-1600 result

The latest evaluation used 50 randomized episodes, alternating 25 physical-left
and 25 physical-right layouts, a 25-second horizon, seed 211, Â±0.25 m ramp
elevation, no reset-joint noise, and no extra boom smoothing. It ran locally in
Isaac Lab 3.0 / Isaac Sim 6.0.1 with this repository's
[`mathscavator9000_runtime.usd`](../../../assets/mathscavator9000/mathscavator9000_runtime.usd),
teacher-task [`haul_truck_kinematic.usd`](../../../assets/komatsu_hd785/haul_truck_kinematic.usd),
and [`stone_unit.usda`](../../../assets/props/stone_unit.usda) assets.

| Metric | Result |
|---|---:|
| Partial success (≥500 kg) | 48/50 — 96% |
| Strict success (≥700 kg and spillage <20%) | 47/50 — 94% |
| Return completion | 47/50 — 94% |
| Zero-collision episodes | 49/50 — 98% |
| Complete-cycle success | 44/50 — 88% |
| Mean final retained mass | 1,351 kg |
| Mean spillage ratio | 5.03% |
| Mean collision steps per episode | 0.02 |
| Mean / minimum measured dump clearance | 1.708 m / 0.112 m |
| Complete-cycle success, left/right | 80% / 96% |

Of the six incomplete cycles, two missed the mass gate (one of those also
failed the return), one exceeded the spillage gate at 20.5%, two additional
episodes did not complete the return, and one recorded a single collision
step. The full per-episode evidence is retained in
[`epoch1600_vla_strict_eval50_seed211.json`](eval/epoch1600_vla_strict_eval50_seed211.json).

### Representative evaluation episodes

These seed-211 episodes were evaluated sequentially, preserving the simulator
reset history that produced the reported outcomes. The compact public media
set no longer distributes a separate recording for every gate result; the
per-episode evidence remains in the evaluation JSON linked above.

| Outcome | Zero-based episode | Retained mass | Spillage | Return | Collision steps | Gate result |
|---|---:|---:|---:|---|---:|---|
| Complete-cycle success | 000 | 1,301 kg | 0.0% | Complete | 0 | All gates passed. |
| Insufficient retained mass | 004 | 283 kg | 81.0% | Complete | 0 | Below both the 500 kg partial and 700 kg strict mass gates; spillage also fails. |
| Collision | 020 | 1,520 kg | 0.0% | Complete | 1 | Strict success passed, but complete-cycle success requires zero collision steps. |
| Incomplete return | 032 | 1,383 kg | 0.0% | Incomplete | 0 | Mass, spillage, and collision gates passed; return completion failed. |
| Excessive spillage | 040 | 1,368 kg | 20.5% | Complete | 0 | Mass passed, but spillage was not strictly below 20%. |

Epoch 1600 was retained instead of simply taking the final epoch. In the
included 20-episode screen, epochs 1700 and 1800 regressed substantially,
illustrating why validation loss or training duration alone is not a safe
checkpoint-selection rule for closed-loop behavior cloning.

## Using the teacher for distillation

The student collectors restore this checkpoint, feed it the privileged 50D
state history, and record its action alongside synchronized RGB, depth, LiDAR,
and proprioception. The student therefore learns to approximate privileged
teacher behavior from deployable observations. The teacher checkpoint itself
does not accept those sensor modalities and should not be described as a VLA
or vision policy.

Run `git lfs install` and `git lfs pull` before training or evaluation. A
checkpoint file containing a short Git LFS pointer instead of roughly 72.4 MiB
of binary data has not been downloaded yet.
