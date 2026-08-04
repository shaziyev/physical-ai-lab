# MathScavator9000 unit tests

These 31 collected cases protect the excavator's control, hydraulic, sensor,
scene-layout, ramp, and stone-pile contracts. The production-size stone
distribution case is marked `slow`; hydraulic calibration requires PyTorch.

## `test_control_static_contract.py` — 1 case

- `test_joint_target_integrator_has_contact_anti_windup`

## `test_hydraulic_calibration.py` — 5 cases

- `test_stock_bucket_reference_values`
- `test_zero_pose_moment_arms_match_pin_geometry`
- `test_directional_pressure_conversion_and_limits`
- `test_flow_envelope_stays_inside_physx_guards`
- `test_environment_keeps_hydraulic_enforcement_optional`

## `test_logging_utils.py` — 2 cases

- `test_grain_detail_filter_only_removes_grain_enumeration`
- `test_grain_detail_filter_installation_is_idempotent`

## `test_observation_contract.py` — 1 case

- `test_mass_actuator_and_imu_signals_are_normalized`

## `test_pile.py` — 4 cases

- `test_realistic_3000_stone_mound_is_the_default`
- `test_stone_mound_generation_is_deterministic_at_unit_scale`
- `test_realistic_3000_stone_mound_has_the_production_distribution` — marked `slow`.
- `test_irregular_stone_asset_is_self_contained_and_convex`

## `test_ramp_layout.py` — 4 cases

- `test_ramp_elevation_sampling_is_deterministic`
- `test_ramp_elevation_sampling_stays_in_requested_range`
- `test_zero_range_returns_nominal_elevation`
- `test_range_cannot_put_ramp_below_ground`

## `test_scene_layout.py` — 8 cases

- `test_initial_pose_is_compact_and_within_joint_limits`
- `test_default_camera_is_in_front_of_excavator_and_behind_truck`
- `test_platform_contains_complete_track_footprint_with_clearance`
- `test_ramp_holds_complete_track_footprint`
- `test_ramp_joins_elevated_deck_and_ground`
- `test_ramp_uses_isaac_lab_xyzw_quaternion`
- `test_environment_does_not_spawn_pile_walls`
- `test_truck_and_task_bounds_share_the_one_metre_forward_offset`

## `test_sensor_static_contract.py` — 6 cases

- `test_sensor_mount_matches_the_validated_cab_pose`
- `test_sensor_module_preserves_camera_and_lidar_contract`
- `test_teleop_entry_point_preserves_sensor_modes`
- `test_browser_hud_preserves_collision_and_spillage_contract`
- `test_environment_preserves_collision_and_sensor_signal_contract`
- `test_replay_and_hud_share_pressure_warning_contract`

Run this catalog with:

```powershell
python -m pytest tests\unit\robots\mathscavator9000 -q
```
