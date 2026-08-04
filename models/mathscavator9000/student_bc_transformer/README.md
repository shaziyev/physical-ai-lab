# Sensor dataset bridge

This package records synchronized RGB, depth, LiDAR, proprioception, and
privileged teacher labels. It bridges the low-dimensional BC-Transformer
teacher to the pi0.5 VLA student.

The public lab deliberately uses the MathWorks MathScavator9000 and the
Komatsu HD785-class truck only. Collection uses the clean task renderer; no
third-party construction-site backdrop is composed.

## Main entry points

- `collect.py` records balanced teacher-labelled episodes.
- `record_teacher_multicam.py` records a three-camera teacher rollout.
- `merge_datasets.py` creates the clean production source.
- `qa_dataset.py` validates schema, provenance, sensors, and checkpoint hash.
- `train.py` and `eval.py` provide the intermediate sensor BC baseline.

The selected teacher checkpoint is resolved by `contracts.py` from
`models/mathscavator9000/teacher_bc_transformer/`. The exact 525-episode VLA
source assembled from clean and recovery shards is the
`teacher_labeled_loading_cycles_525` release under
`datasets/mathscavator9000/curated/multimodal_perception/`; its compact
inspection sample is stored beside the full artifact.

## Supported training datasets

The trainer accepts two read-only HDF5 contracts:

- `student_v2`: newly collected datasets written by `StudentDatasetWriter`,
  including the full teacher, sensor, geometry, and coordinate-frame metadata.
- `phase3_vla_hdf5`: the frozen 525-episode multimodal release used as the
  source for pi0.5 training.

The Phase-3 file is a Robomimic-style HDF5, not a LeRobot dataset. It contains
500 training and 25 validation episodes, 131,250 synchronized frames, 18-D
proprioception, front/left/right RGB, front depth, LiDAR, and 4-D actions.
`train.py` detects its `phase3_contract`, validates the tensors and masks, and
supplies the legacy file's missing Robomimic environment metadata in memory.
It does not modify or duplicate the 32 GB source.

The default BC policy consumes `proprio,rgb,depth,scan`: 18-D proprioception,
front RGB-D, and LiDAR. The side-camera RGB streams remain available in the
HDF5 but are not inputs to this baseline. The VLA-only 21-D state is derived
from proprioception, clearance, and bed-error estimates during LeRobot
conversion; the BC baseline deliberately learns from raw perception instead.

## QA

Run QA on the committed inspection sample before allocating the full dataset:

```powershell
isaaclab.bat -p models\mathscavator9000\student_bc_transformer\qa_dataset.py `
  --dataset datasets\mathscavator9000\curated\multimodal_perception\teacher_labeled_loading_cycles_525\inspection_sample_2episodes_8frames.hdf5 `
  --output artifacts\student_bc_transformer\phase3_inspection_qa.json
```

The Phase-3 union intentionally reports warnings that it predates Student-v2
root geometry metadata and combines multiple clean/recovery sources without a
single teacher-checkpoint hash. Do not pass `--verify_teacher_hash` for this
mixed-source release. Tensor, split, balance, selection, and Phase-3 contract
checks still apply.

## Training smoke test

This runs the production multimodal encoders and transformer through one real
GPU training update, one validation update, and an epoch-1 checkpoint write:

```powershell
isaaclab.bat -p models\mathscavator9000\student_bc_transformer\train.py `
  --dataset datasets\mathscavator9000\curated\multimodal_perception\teacher_labeled_loading_cycles_525\inspection_sample_2episodes_8frames.hdf5 `
  --output_dir artifacts\student_bc_transformer\training_smoke\runs `
  --name student_bc_phase3_full_modalities_smoke `
  --epochs 1 --steps_per_epoch 1 --validation_steps 1 `
  --batch_size 1 --save_every 1 --num_workers 0 --device cuda:0
```

The eight-frame inspection episodes are only a code-path test and cannot
produce a useful policy.

## Train from the full Phase-3 release

The full external HDF5 must exist at the path below. It is intentionally
ignored by Git because it is approximately 32 GB:

```powershell
isaaclab.bat -p models\mathscavator9000\student_bc_transformer\train.py `
  --dataset datasets\mathscavator9000\curated\multimodal_perception\teacher_labeled_loading_cycles_525\teacher_labeled_loading_cycles_525.hdf5 `
  --output_dir models\mathscavator9000\student_bc_transformer\runs `
  --name student_bc_phase3_rgbd_lidar `
  --modalities proprio,rgb,depth,scan `
  --epochs 1800 --steps_per_epoch 100 --validation_steps 20 `
  --batch_size 32 --context_length 10 --save_every 50 `
  --num_workers 4 --device cuda:0
```

Training reads image/range tensors lazily with Robomimic's `low_dim` cache
mode. Outputs under `runs/` are ignored unless a checkpoint is deliberately
selected for publication. Use `eval.py` for matched-seed closed-loop
evaluation; validation loss alone is not a policy-selection metric.

See the repository `README.md` for the end-to-end workflow and artifact map.
