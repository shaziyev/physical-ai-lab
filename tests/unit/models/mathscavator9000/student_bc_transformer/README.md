# Student BC Transformer unit tests

These 16 collected cases cover the perception-student contract, derived cycle
phases, dataset layout, and deterministic orchestration.

## `test_contracts.py` — 8 cases

- `test_student_proprio_selector_is_exact_and_deployable`
- `test_geometry_contract_matches_teacher_without_bed_or_pile_variance`
- `test_rollout_horizon_never_reaches_the_environment_timeout[0.9]`
- `test_rollout_horizon_never_reaches_the_environment_timeout[5.0]`
- `test_rollout_horizon_never_reaches_the_environment_timeout[25.0]`
- `test_rollout_horizon_rejects_invalid_values[0.0]`
- `test_rollout_horizon_rejects_invalid_values[-1.0]`
- `test_rollout_horizon_rejects_invalid_values[nan]`

## `test_cycle_phases.py` — 1 case

- `test_student_signals_reconstruct_return_phase`

## `test_dataset_io.py` — 2 cases

- `test_validation_holdout_keeps_both_physical_truck_sides`
- `test_atomic_student_dataset_layout`

## `test_orchestration_static_contract.py` — 3 cases

- `test_student_rollout_entry_points_reserve_the_episode_margin`
- `test_collection_isolates_teacher_rng_before_sensor_capture`
- `test_evaluation_reseeds_before_every_checkpoint_load`

## `test_phase3_dataset_contract.py` — 2 cases

- `test_phase3_inspection_sample_is_a_direct_student_training_source`
- `test_phase3_qa_uses_its_release_contract_without_relabeling_student_v2`

Run this catalog with:

```powershell
python -m pytest tests\unit\models\mathscavator9000\student_bc_transformer -q
```
