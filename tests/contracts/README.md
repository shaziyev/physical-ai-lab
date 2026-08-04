# Repository contract tests

These 22 pytest cases protect interfaces shared by datasets, models, controls,
and evaluation. They use committed inspection samples rather than private
training artifacts.

## `test_action_semantics.py` — 3 cases

Requires PyTorch.

- `ActionSemanticsTests.test_rate_mode_is_decimation_independent_velocity_control`
- `ActionSemanticsTests.test_solver_uses_per_joint_rate_scale`
- `ActionSemanticsTests.test_legacy_mode_retains_old_delta_gain`

## `test_dataset_releases.py` — 6 cases

- `test_release_manifest_describes_the_committed_sample[release_root0-isaac_mimic_loading_cycles_500-sample0]`
- `test_release_manifest_describes_the_committed_sample[release_root1-teacher_labeled_loading_cycles_525-sample1]`
- `test_inspection_sample_preserves_train_and_validation_coverage[sample0]`
- `test_inspection_sample_preserves_train_and_validation_coverage[sample1]`
- `test_privileged_sample_preserves_teacher_schema`
- `test_multimodal_sample_preserves_sensor_and_teacher_label_schema`

## `test_success_metrics.py` — 8 cases

- `test_three_pebbles_do_not_score_as_success`
- `test_one_boulder_can_score_target_success`
- `test_success_uses_final_retained_mass_not_transient_peak`
- `test_shared_mass_helpers_and_aggregate`
- `test_action_and_boom_motion_smoothness_metrics`
- `test_return_requires_post_dump_steps_and_swing_back_toward_pit`
- `test_spillage_uses_carry_transition_load_not_digging_peak`
- `test_vla_strict_contract_combines_mass_spillage_return_and_contact`

## `test_vla_dataset_contract.py` — 2 cases

- `test_student_vla_contract_dimensions`
- `test_committed_multimodal_sample_uses_executed_direct_rate_actions`

## `test_portable_runtime_paths.py` — 3 cases

- `test_openpi_consumers_use_environment_override_and_sibling_fallback`
- `test_autovla_launchers_resolve_external_checkout_and_wsl_paths`
- `test_sensor_mount_metadata_contains_no_workstation_provenance_paths`

Run this catalog with:

```powershell
python -m pytest tests\contracts -q
```
