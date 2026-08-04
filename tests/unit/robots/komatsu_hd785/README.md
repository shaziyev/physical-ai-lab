# Komatsu HD785 unit tests

These 20 collected cases cover truck layout sampling, signed bed geometry,
Ackermann steering, command limits, and departure motion.

## `test_truck_kinematics.py` — 10 cases

- `test_wheel_speed_round_trips_through_ground_speed`
- `test_straight_ahead_leaves_both_front_wheels_parallel`
- `test_inside_wheel_turns_further_than_outside_wheel`
- `test_ackermann_angles_agree_with_a_common_turn_centre`
- `test_steer_command_is_clamped_to_the_authored_joint_limit`
- `test_bed_command_is_clamped_to_the_authored_range[0.0-0.0]`
- `test_bed_command_is_clamped_to_the_authored_range[1.0-0.8377580409572782]`
- `test_bed_command_is_clamped_to_the_authored_range[-5.0-0.0]`
- `test_bed_command_is_clamped_to_the_authored_range[5.0-0.8377580409572782]`
- `test_command_helpers_cover_every_actuated_joint`

## `test_truck_layout.py` — 8 cases

- `TruckLayoutTests.test_nominal_layout_preserves_existing_geometry`
- `TruckLayoutTests.test_rotated_layout_round_trip_and_bed_test`
- `TruckLayoutTests.test_sampler_respects_ranges_and_is_reproducible`
- `TruckLayoutTests.test_default_sampler_always_preserves_fixed_platform_clearance`
- `TruckLayoutTests.test_sampler_side_choice_is_not_biased_by_pose_rejection`
- `TruckLayoutTests.test_signed_body_distance_is_positive_outside_and_negative_inside`
- `TruckLayoutTests.test_signed_body_distance_treats_open_bed_as_clear`
- `TruckLayoutTests.test_signed_body_distance_detects_bed_floor_penetration`

## `test_truck_motion.py` — 2 cases

- `TruckMotionTests.test_departure_uses_clamped_acceleration_curve`
- `TruckMotionTests.test_wheel_rotation_tracks_signed_distance`

Run this catalog with:

```powershell
python -m pytest tests\unit\robots\komatsu_hd785 -q
```
