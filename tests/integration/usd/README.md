# USD integration tests

These 31 cases inspect repository USD assets with `pxr`. They validate authored
structure and collision coverage without stepping PhysX.

## `test_truck_collision_fidelity.py` — 9 cases

- `ColliderFinalisationTests.test_defaults_put_the_bed_on_sdf`
- `ColliderFinalisationTests.test_invalid_modes_are_rejected_before_touching_the_stage`
- `ColliderFinalisationTests.test_decomposition_tuning_enables_shrink_wrap`
- `TruckCollisionFidelityTests.test_every_visible_mesh_has_collision_behind_it`
- `TruckCollisionFidelityTests.test_collider_count_matches_full_coverage`
- `TruckCollisionFidelityTests.test_mesh_colliders_use_an_approximation_valid_for_a_dynamic_body`
- `TruckCollisionFidelityTests.test_tyre_cylinders_match_the_tyre_meshes`
- `TruckCollisionFidelityTests.test_tyre_collider_radius_equals_the_rolling_radius`
- `TruckCollisionFidelityTests.test_each_link_collision_covers_its_visual_extent`

## `test_truck_rig.py` — 19 cases

- `TruckRigAssetTests.test_builder_verification_passes`
- `TruckRigAssetTests.test_default_prim_is_the_articulation_root`
- `TruckRigAssetTests.test_links_and_joints_are_named_as_the_helper_module_expects`
- `TruckRigAssetTests.test_joint_tree_is_a_tree_rooted_at_the_chassis`
- `TruckRigAssetTests.test_front_wheels_steer_through_a_knuckle_and_rear_wheels_do_not`
- `TruckRigAssetTests.test_wheel_joints_roll_about_the_axle_and_are_unlimited`
- `TruckRigAssetTests.test_authored_joint_limits_match_the_helper_module`
- `TruckRigAssetTests.test_bed_hinge_sits_where_the_helper_module_says`
- `TruckRigAssetTests.test_link_masses_match_the_asset`
- `TruckRigAssetTests.test_bed_front_top_offset_matches_the_dump_body_geometry`
- `TruckRigAssetTests.test_every_actuated_joint_has_an_angular_drive`
- `TruckRigAssetTests.test_wheel_geometry_matches_the_helper_module`
- `TruckRigAssetTests.test_every_geometry_bearing_link_carries_colliders`
- `TruckRigAssetTests.test_tyre_colliders_are_round_cylinders_not_faceted_hulls`
- `TruckRigAssetTests.test_wheels_and_bed_do_not_collide_with_the_chassis`
- `TruckRigAssetTests.test_geometry_is_referenced_from_the_shared_source_not_copied`
- `OriginalTruckUntouchedTests.test_original_asset_has_no_articulation`
- `OriginalTruckUntouchedTests.test_original_collider_set_is_unchanged`
- `OriginalTruckUntouchedTests.test_rig_is_a_separate_file`

## `test_usd_dependencies.py` — 3 cases

- `test_runtime_assets_stay_inside_project`
- `test_excavator_branding_is_removed`
- `test_truck_uses_only_load_bearing_visual_colliders`

Run this catalog with:

```powershell
isaaclab.bat -p -m pytest tests\integration\usd -q
```
