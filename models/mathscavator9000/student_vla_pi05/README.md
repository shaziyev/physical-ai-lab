# pi0.5 VLA student

This package turns the teacher-labelled multimodal excavator data into a
LeRobot dataset, installs the excavator policy/configuration into pinned
OpenPI, trains pi0.5 with gradient accumulation, and evaluates the served model
inside Isaac Lab.

## Selected result

- Configuration: `pi05_student_excavator_phase3_lora`
- OpenPI commit: `15a9616a00943ada6c20a0f158e3adb39df2ccac`
- Training source: 525 episodes, split into 500 train / 25 validation
- Selected step: 17000
- Execution horizon: 8
- Strict cycle success: 80% on seed 17500 and 65% on seed 917; 29/40 combined

The strict cycle requires at least 700 kg delivered, less than 20% carry-start
spillage, return completion, and zero collision steps.

## Local and published artifacts

- Full source HDF5, retained locally and ignored by Git: `datasets/mathscavator9000/curated/multimodal_perception/teacher_labeled_loading_cycles_525/teacher_labeled_loading_cycles_525.hdf5`
- Inspection sample, published in Git: `datasets/mathscavator9000/curated/multimodal_perception/teacher_labeled_loading_cycles_525/inspection_sample_2episodes_8frames.hdf5`
- Deployable parameters, retained locally and ignored by Git: `models/mathscavator9000/student_vla_pi05/checkpoints/phase3_step_17000/`
- Bed-X/Y estimator, published through Git LFS: `models/mathscavator9000/student_vla_pi05/artifacts/bed_xy_estimator_v5_calibrated.pt`
- Evaluation results, retained locally and ignored by Git: `models/mathscavator9000/student_vla_pi05/eval/phase3/`

The checkpoint contains params, normalization statistics, and metadata. The
2.9 GiB optimizer/train state was deliberately omitted, so it is deployable
but cannot resume training.

## Prepare OpenPI

Clone OpenPI, check out the pinned commit, and set `OPENPI_ROOT` relative to the
repository root. The example below assumes a sibling checkout at `../openpi`:

```bash
export PLAYGROUND="$(pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-../openpi}"

bash models/mathscavator9000/student_vla_pi05/setup_wsl.sh
```

`setup_wsl.sh` installs the single repository-owned Phase-3 policy/config
extension into the pinned checkout and prepares the OpenPI environment. See
[`openpi_integration/README.md`](openpi_integration/README.md) for the three
retained integration files and their roles.

## Convert the frozen source

The selected run used a 1:1 conversion—no repeated critical-window frames:

```bash
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-.cache/huggingface/lerobot}"

python3 models/mathscavator9000/student_vla_pi05/convert_phase3_to_lerobot.py \
  --input datasets/mathscavator9000/curated/multimodal_perception/teacher_labeled_loading_cycles_525/teacher_labeled_loading_cycles_525.hdf5 \
  --repo-id local/student_excavator_pi05_phase3_union525 \
  --split train --existing-critical-weight 1 --targeted-critical-weight 1
```

Run the corresponding validation conversion with `--split valid` and a
separate repo ID. Keep the generated conversion manifests: the training script
checks episode count, unique frames, state width, and 1:1 weighting before it
allocates the GPU.

## Train

`train_phase3_wsl.sh` expects a 32 GB-class GPU, microbatch 1, effective batch
4 through gradient accumulation, and 20,000 optimizer steps. It launches the
owned `openpi_integration/train_accum.py` instead of modifying OpenPI's trainer
in place.

Run one real optimizer update before committing to the full training run:

```bash
bash models/mathscavator9000/student_vla_pi05/smoke_train_wsl.sh
```

The smoke test uses the final Phase-3 transforms and dataset, performs an
accumulated pi0.5 forward/backward/update on the GPU, disables large checkpoint
writes, and cleans its temporary checkpoint directory.

```bash
bash models/mathscavator9000/student_vla_pi05/train_phase3_wsl.sh
```

## Serve checkpoint 17000

```bash
bash models/mathscavator9000/student_vla_pi05/serve_phase3_checkpoint_wsl.sh 17000 8000
```

The server script resolves the repository-local deployment checkpoint before
looking in OpenPI's training directories. The final configuration's dataset ID
matches the checkpoint normalization assets, so serving requires no patch to
OpenPI's standard `serve_policy.py`. Use `eval.py` or
`evaluate_phase3_checkpoints.ps1` for closed-loop Isaac Lab evaluation.

## Run a live visual evaluation

Run both terminals from the repository root. This example uses checkpoint
17000, the full 3,000-stone pile, and the same execution horizon and strict
success gates as the selected evaluation. It performs closed-loop neural-policy
inference from fresh simulator observations; it does not replay a recorded
trajectory.

In a WSL terminal, expose the current checkout to the server script and start
OpenPI:

```bash
export PLAYGROUND="$(pwd)"
export OPENPI_ROOT="${OPENPI_ROOT:-../openpi}"
bash models/mathscavator9000/student_vla_pi05/serve_phase3_checkpoint_wsl.sh 17000 8000
```

Wait until the server reports that it is listening on port 8000. In a second,
Windows PowerShell terminal, launch Isaac Lab with its Kit viewer. This assumes
`isaaclab.bat` is available on `PATH`:

```powershell
$IsaacLab = "isaaclab.bat"

& $IsaacLab -p models\mathscavator9000\student_vla_pi05\eval.py `
  --viz kit `
  --device cuda:0 `
  --host 127.0.0.1 `
  --port 8000 `
  --checkpoint_label 17000-live-visual `
  --num_episodes 2 `
  --horizon_s 25 `
  --execution_horizon 8 `
  --success_mass_kg 700 `
  --max_spillage_ratio 0.2 `
  --bed_xy_estimator models\mathscavator9000\student_vla_pi05\artifacts\bed_xy_estimator_v5_calibrated.pt `
  --seed 17500 `
  --output models\mathscavator9000\student_vla_pi05\eval\live_demo\visual_run.json
```

`--viz kit` opens the interactive Isaac Lab window. The evaluator requires a
positive even `--num_episodes` so that it runs a paired left/right truck-side
sequence. Files under `eval/` and runtime logs are ignored by Git.
