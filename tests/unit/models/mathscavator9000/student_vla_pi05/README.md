# Student VLA pi0.5 unit tests

These 21 cases cover temporal action ensembling, causal truck-bed estimation,
and the evaluation HUD. Bed-estimator cases require Torch and TorchVision; HUD
rendering requires OpenCV.

## `test_action_ensemble.py` — 10 cases

- `NonOverlappingTests.test_executes_first_execution_horizon_actions_of_newest_chunk`
- `NonOverlappingTests.test_zero_action_until_the_first_chunk_arrives`
- `TemporalEnsembleTests.test_queries_at_the_requested_rate`
- `TemporalEnsembleTests.test_blend_is_a_normalised_recency_weighted_mean`
- `TemporalEnsembleTests.test_zero_decay_is_a_plain_mean`
- `TemporalEnsembleTests.test_predictions_retire_after_their_action_horizon`
- `TemporalEnsembleTests.test_output_stays_inside_the_action_range`
- `TemporalEnsembleTests.test_ensembling_reduces_step_to_step_action_jitter`
- `TemporalEnsembleTests.test_averaging_draws_shrinks_spread`
- `TemporalEnsembleTests.test_average_of_nothing_is_none`

## `test_bed_xy_estimator.py` — 2 cases

- `test_bed_xy_state_contract`
- `test_bed_center_tracker_is_causal_and_robust`

## `test_hud_overlay.py` — 9 cases

- `test_live_spill_matches_the_grader_when_the_bucket_finishes_empty`
- `test_live_spill_equals_the_in_progress_definition_at_every_step`
- `test_spill_is_unset_before_carry_rather_than_zero`
- `test_material_still_held_is_not_counted_as_spilled_live`
- `test_clean_cycle_reports_no_spill`
- `test_missing_carry_reference_leaves_every_step_unset`
- `test_render_frame_produces_the_requested_size`
- `test_render_frame_handles_the_pre_carry_state`
- `test_end_card_states_the_verdict`

Run this catalog with:

```powershell
isaaclab.bat -p -m pytest tests\unit\models\mathscavator9000\student_vla_pi05 -q
```
