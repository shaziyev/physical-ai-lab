"""Pure geometry helpers for randomized haul-truck layouts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robots.mathscavator9000.constants import (
    BED_COUNT_HI,
    BED_COUNT_LO,
    DUMP_POINT,
    POD_SIZE,
    TRUCK_AABB_HI,
    TRUCK_AABB_LO,
    TRUCK_BED_FLOOR_Z,
    TRUCK_LADLE_BED_HI,
    TRUCK_LADLE_BED_LO,
    TRUCK_TRANSLATION,
)

_NOMINAL_TRANSLATION = np.asarray(TRUCK_TRANSLATION, dtype=np.float32)
_BED_LO_LOCAL = BED_COUNT_LO - _NOMINAL_TRANSLATION[:2]
_BED_HI_LOCAL = BED_COUNT_HI - _NOMINAL_TRANSLATION[:2]
_OPEN_BED_LO_LOCAL = TRUCK_LADLE_BED_LO - _NOMINAL_TRANSLATION[:2]
_OPEN_BED_HI_LOCAL = TRUCK_LADLE_BED_HI - _NOMINAL_TRANSLATION[:2]
_BED_FLOOR_Z_LOCAL = float(TRUCK_BED_FLOOR_Z - _NOMINAL_TRANSLATION[2])
_AABB_LO_LOCAL = TRUCK_AABB_LO - _NOMINAL_TRANSLATION
_AABB_HI_LOCAL = TRUCK_AABB_HI - _NOMINAL_TRANSLATION
_DUMP_LOCAL = DUMP_POINT - _NOMINAL_TRANSLATION


@dataclass(frozen=True)
class TruckLayout:
    """One rigid truck pose and the task geometry derived from it."""

    side: str = "left"
    lateral_offset_m: float = 0.0
    longitudinal_offset_m: float = 0.0
    yaw_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.side not in {"left", "right"}:
            raise ValueError(f"truck side must be 'left' or 'right', got {self.side!r}")

    @property
    def yaw_rad(self) -> float:
        return float(np.deg2rad(self.yaw_deg))

    @property
    def translation(self) -> np.ndarray:
        sign = -1.0 if self.side == "left" else 1.0
        return np.asarray(
            [
                sign * (abs(float(_NOMINAL_TRANSLATION[0])) + float(self.lateral_offset_m)),
                float(_NOMINAL_TRANSLATION[1]) + float(self.longitudinal_offset_m),
                float(_NOMINAL_TRANSLATION[2]),
            ],
            dtype=np.float32,
        )

    @property
    def quaternion_xyzw(self) -> np.ndarray:
        half = 0.5 * self.yaw_rad
        return np.asarray([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float32)

    def local_to_world(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=np.float32)
        c, s = np.cos(self.yaw_rad), np.sin(self.yaw_rad)
        rotation = np.asarray([[c, -s], [s, c]], dtype=np.float32)
        result = values.copy()
        result[..., :2] = values[..., :2] @ rotation.T + self.translation[:2]
        if values.shape[-1] >= 3:
            result[..., 2] = values[..., 2] + self.translation[2]
        return result

    def world_to_local(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=np.float32)
        c, s = np.cos(self.yaw_rad), np.sin(self.yaw_rad)
        inverse = np.asarray([[c, s], [-s, c]], dtype=np.float32)
        result = values.copy()
        result[..., :2] = (values[..., :2] - self.translation[:2]) @ inverse.T
        if values.shape[-1] >= 3:
            result[..., 2] = values[..., 2] - self.translation[2]
        return result

    @property
    def dump_point(self) -> np.ndarray:
        # Put the dump target at the bed edge facing the excavator on either
        # side. The truck asset itself is moved rigidly, not visually mirrored.
        local = _DUMP_LOCAL.copy()
        local[0] = abs(float(local[0])) if self.side == "left" else -abs(float(local[0]))
        return self.local_to_world(local)

    def contains_bed_xy(self, points_world: np.ndarray) -> np.ndarray:
        local = self.world_to_local(points_world)
        return np.all((local[..., :2] >= _BED_LO_LOCAL) & (local[..., :2] <= _BED_HI_LOCAL), axis=-1)

    def contains_body(self, point_world: np.ndarray) -> bool:
        local = self.world_to_local(point_world)
        return bool(np.all(local >= _AABB_LO_LOCAL) and np.all(local <= _AABB_HI_LOCAL))

    def signed_distance_to_body(self, points_world: np.ndarray) -> np.ndarray:
        """Approximate signed clearance to the truck obstacle volume.

        Positive values are clear, zero is contact, and negative values are
        inside the conservative truck AABB. Only the actual open volume above
        the bed floor is treated as free space; penetrating the floor or bed
        walls remains a collision.
        """

        local = self.world_to_local(np.asarray(points_world, dtype=np.float32))
        center = 0.5 * (_AABB_LO_LOCAL + _AABB_HI_LOCAL)
        half_extent = 0.5 * (_AABB_HI_LOCAL - _AABB_LO_LOCAL)
        relative = np.abs(local - center) - half_extent
        outside = np.linalg.norm(np.maximum(relative, 0.0), axis=-1)
        inside = np.minimum(np.max(relative, axis=-1), 0.0)
        box_distance = outside + inside

        bed_xy = local[..., :2]
        inside_open_bed_xy = np.all(
            (bed_xy >= _OPEN_BED_LO_LOCAL) & (bed_xy <= _OPEN_BED_HI_LOCAL),
            axis=-1,
        )
        opening_margin = np.min(
            np.minimum(bed_xy - _OPEN_BED_LO_LOCAL, _OPEN_BED_HI_LOCAL - bed_xy),
            axis=-1,
        )
        floor_clearance = local[..., 2] - _BED_FLOOR_Z_LOCAL
        inside_open_volume = inside_open_bed_xy & (floor_clearance > 0.0)
        open_volume_clearance = np.maximum(np.minimum(opening_margin, floor_clearance), 0.0)
        return np.where(inside_open_volume, open_volume_clearance, box_distance).astype(np.float32)

    def deck_clearance_m(self) -> float:
        """Horizontal gap from the fixed deck/ramp side footprint."""

        corners_local = np.asarray(
            [
                [x, y]
                for x in (_AABB_LO_LOCAL[0], _AABB_HI_LOCAL[0])
                for y in (_AABB_LO_LOCAL[1], _AABB_HI_LOCAL[1])
            ],
            dtype=np.float32,
        )
        world_x = self.local_to_world(corners_local)[:, 0]
        deck_half_width = 0.5 * float(POD_SIZE[0])
        if self.side == "left":
            return float(-np.max(world_x) - deck_half_width)
        return float(np.min(world_x) - deck_half_width)

    def to_dict(self) -> dict[str, object]:
        return {
            "truck_side": self.side,
            "truck_lateral_offset_m": float(self.lateral_offset_m),
            "truck_longitudinal_offset_m": float(self.longitudinal_offset_m),
            "truck_yaw_deg": float(self.yaw_deg),
            "truck_translation_m": [float(value) for value in self.translation],
            "dump_point_m": [float(value) for value in self.dump_point],
        }


def sample_truck_layout(
    rng: np.random.Generator,
    *,
    sides: tuple[str, ...] = ("left", "right"),
    lateral_range_m: float = 0.60,
    longitudinal_range_m: float = 0.80,
    yaw_range_deg: float = 7.0,
) -> TruckLayout:
    """Sample one layout without changing pile, ramp, or physics parameters."""

    if not sides:
        raise ValueError("at least one truck side is required")
    minimum_clearance_m = 0.15
    # Select the categorical domain variable once. Re-selecting it after a
    # rejected pose biases the result toward whichever side more readily
    # satisfies the asymmetric truck/deck clearance geometry.
    side = str(rng.choice(sides))
    for _ in range(128):
        layout = TruckLayout(
            side=side,
            lateral_offset_m=float(rng.uniform(-abs(lateral_range_m), abs(lateral_range_m))),
            longitudinal_offset_m=float(rng.uniform(-abs(longitudinal_range_m), abs(longitudinal_range_m))),
            yaw_deg=float(rng.uniform(-abs(yaw_range_deg), abs(yaw_range_deg))),
        )
        if layout.deck_clearance_m() >= minimum_clearance_m:
            return layout
    raise ValueError(
        "truck randomization ranges cannot produce a layout with "
        f"{minimum_clearance_m:.2f} m deck/ramp clearance"
    )
