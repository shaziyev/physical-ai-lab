"""Exact scene randomization contract used by the selected teacher.

There is intentionally no student-only geometry distribution here.  Truck
side/pose and ramp elevation call the same functions as teacher evaluation.
Bed elevation, pile shape, pile location, grain count, and material geometry
are not randomized.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from robots.komatsu_hd785.truck_layout import TruckLayout, sample_truck_layout
from robots.mathscavator9000.ramp_layout import sample_ramp_elevation

RAMP_ELEVATION_RANGE_M = 0.25


@dataclass(frozen=True)
class TeacherSceneSample:
    """One scene sample compatible with the privileged teacher evaluation."""

    truck_side: str
    truck_layout: TruckLayout
    ramp_elevation_m: float


def sample_teacher_scene(
    rng: np.random.Generator,
    episode_index: int,
) -> TeacherSceneSample:
    """Alternate sides and sample the teacher's truck pose and ramp range."""

    side = "left" if int(episode_index) % 2 == 0 else "right"
    layout = sample_truck_layout(rng, sides=(side,))
    ramp_elevation_m = sample_ramp_elevation(
        rng,
        range_m=RAMP_ELEVATION_RANGE_M,
    )
    return TeacherSceneSample(
        truck_side=side,
        truck_layout=layout,
        ramp_elevation_m=float(ramp_elevation_m),
    )


def apply_teacher_scene(raw_env, scene: TeacherSceneSample) -> None:
    """Apply a sampled scene before calling ``env.reset``."""

    raw_env.set_ramp_elevation(float(scene.ramp_elevation_m))
    raw_env.set_truck_layout(scene.truck_layout)


def scene_sample_metadata(scene: TeacherSceneSample) -> dict[str, Any]:
    return {
        **scene.truck_layout.to_dict(),
        "ramp_elevation_m": float(scene.ramp_elevation_m),
    }


def geometry_randomization_contract() -> dict[str, Any]:
    """Return the auditable geometry distribution for dataset metadata."""

    return {
        "contract": "selected_teacher_eval_exact",
        "truck_side_schedule": "alternating_left_right",
        "truck_pose_sampler": "robots.komatsu_hd785.truck_layout.sample_truck_layout_defaults",
        "truck_lateral_jitter_m": 0.60,
        "truck_longitudinal_jitter_m": 0.80,
        "truck_yaw_jitter_deg": 7.0,
        "ramp_elevation_sampler": "robots.mathscavator9000.ramp_layout.sample_ramp_elevation",
        "ramp_elevation_range_m": float(RAMP_ELEVATION_RANGE_M),
        "reset_joint_noise": 0.0,
        "bed_elevation_randomization": False,
        "pile_shape_randomization": False,
        "pile_location_randomization": False,
        "pile_amount_randomization": False,
    }
