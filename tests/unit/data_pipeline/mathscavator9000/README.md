# MathScavator9000 data-pipeline unit tests

These 40 cases cover pure collection, transformation, labeling, quality, and
Replicator appearance logic. Dataset-writer cases require PyTorch because the
shared rollout record contains Torch tensors.

## `test_augmentation.py` — 2 cases

- `test_segment_indexes_are_inclusive`
- `test_plan_does_not_duplicate_segment_start`

## `test_config_utils.py` — 1 case

- `test_config_overrides_are_typed_and_validated`

## `test_dataset_io.py` — 6 cases

- `test_rollout_recorder_stacks_shared_batch_schema`
- `test_writer_commits_valid_dataset_atomically`
- `test_observation_names_match_schema_dimension`
- `test_legacy_action_ablation_is_labeled_separately`
- `test_nonfinite_optional_telemetry_is_rejected`
- `test_failure_preserves_existing_destination`

## `test_isaac_mimic_source.py` — 2 cases

- `test_export_builds_official_mimic_datagen_groups`
- `test_nonmonotonic_phase_labels_are_rejected`

## `test_mimic_completion.py` — 5 cases

- `test_return_phase_must_be_reached`
- `test_return_phase_requires_enough_executed_steps`
- `test_return_completion_rejects_invalid_counts`
- `test_capped_episode_does_not_complete_return`
- `test_legacy_return_completion_is_inferred_from_recorded_motion`

## `test_reference.py` — 1 case

- `test_reference_rejects_non_contiguous_timestamps`

## `test_replicator_appearance.py` — 2 cases

- `test_replicator_presets_are_appearance_only_and_use_one_camera`
- `test_camera_responses_are_repeatable_and_visibly_distinct`

## `test_side_canonicalization.py` — 4 cases

- `test_observation_reflection_flips_only_declared_channels`
- `test_right_actions_round_trip_and_left_actions_pass_through`
- `test_contract_is_versioned_and_validated`
- `test_atomic_dataset_conversion_canonicalizes_only_right_arrays`

## `test_subtasks.py` — 2 cases

- `test_subtask_boundaries_are_detected`
- `test_cycle_phases_use_loaded_swing_and_empty_bucket_events`

## `test_teleop_input.py` — 6 cases

- `test_keyboard_input_accepts_enum_and_string_bindings`
- `test_keyboard_event_kind_accepts_enum_and_string_bindings`
- `test_rate_smoother_limits_acceleration_and_passes_bucket_through`
- `test_rate_smoother_stops_faster_on_release`
- `test_rate_smoother_reversal_passes_through_neutral`
- `test_rate_smoother_reset_discards_pending_motion`

## `test_teleop_quality.py` — 8 cases

- `TeleopQualityTests.test_transition_load_and_existing_bed_mass_are_accounted_for`
- `TeleopQualityTests.test_carry_spillage_excludes_material_still_in_bucket`
- `TeleopQualityTests.test_in_progress_spillage_counts_material_dropped_while_carrying`
- `TeleopQualityTests.test_exactly_eighty_percent_has_twenty_percent_spillage`
- `TeleopQualityTests.test_unlabeled_capture_still_resolves_carry`
- `TeleopQualityTests.test_carry_label_raised_while_still_digging_is_advanced`
- `TeleopQualityTests.test_pile_contact_peak_is_not_the_denominator`
- `TeleopQualityTests.test_empty_capture_is_total_spillage`

## `test_v4_relabel.py` — 1 case

- `V4RelabelTests.test_relabels_to_executed_action_and_rescales_progress`

Run this catalog with:

```powershell
python -m pytest tests\unit\data_pipeline\mathscavator9000 -q
```
