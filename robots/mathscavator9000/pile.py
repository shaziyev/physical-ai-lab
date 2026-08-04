"""Deterministic generators for heterogeneous excavator stone piles."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StonePile:
    """Pose and appearance parameters for one deterministic stone pile."""

    positions: np.ndarray
    diameters: np.ndarray
    scales: np.ndarray
    rotations_xyzw: np.ndarray
    color_indices: np.ndarray


def regular_grid_positions(
    low: tuple[float, float, float],
    high: tuple[float, float, float],
    counts: tuple[int, int, int],
    diameter: float,
    spacing_scale: float,
    seed: int = 0,
) -> np.ndarray:
    """Return the rectangular grid used by explicit lightweight overrides."""

    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    nx, ny, nz = (max(int(value), 1) for value in counts)
    grain = float(diameter)
    spacing = max(grain * float(spacing_scale), grain)
    rng = np.random.default_rng(int(seed))
    jitter_xy = min(0.03 * grain, 0.25 * max(spacing - grain, 0.0))

    def axis_values(count: int, axis: int) -> np.ndarray:
        if count <= 1:
            return np.asarray([0.5 * (lo[axis] + hi[axis])], dtype=np.float64)
        return np.linspace(lo[axis] + 0.5 * grain, hi[axis] - 0.5 * grain, count, dtype=np.float64)

    points = []
    for z in axis_values(nz, 2):
        for x in axis_values(nx, 0):
            for y in axis_values(ny, 1):
                jitter = rng.uniform(-jitter_xy, jitter_xy, size=2)
                points.append((x + jitter[0], y + jitter[1], z))
    return np.asarray(points, dtype=np.float32)


def _stone_diameters(count: int, minimum: float, maximum: float, rng: np.random.Generator) -> np.ndarray:
    """Sample a quarry-like distribution strongly biased toward small stones."""

    bands = (
        (0.05, 0.12, 0.65),
        (0.12, 0.20, 0.25),
        (0.20, 0.32, 0.08),
        (0.32, 0.50, 0.02),
    )
    scale = (float(maximum) - float(minimum)) / 0.45
    values: list[np.ndarray] = []
    remaining = int(count)
    for index, (source_low, source_high, fraction) in enumerate(bands):
        n = remaining if index == len(bands) - 1 else int(round(int(count) * fraction))
        remaining -= n
        low = float(minimum) + (source_low - 0.05) * scale
        high = float(minimum) + (source_high - 0.05) * scale
        # Log-uniform sampling produces many small fragments and progressively
        # fewer cobbles/boulders without an artificial set of discrete sizes.
        values.append(low * np.power(high / low, rng.random(n)))
    diameters = np.concatenate(values)
    rng.shuffle(diameters)
    diameters[0] = float(maximum)
    diameters[1] = float(minimum)
    return diameters.astype(np.float32)


def _random_quaternions_xyzw(count: int, rng: np.random.Generator) -> np.ndarray:
    u1, u2, u3 = rng.random((3, int(count)))
    quaternions = np.column_stack(
        (
            np.sqrt(1.0 - u1) * np.sin(2.0 * math.pi * u2),
            np.sqrt(1.0 - u1) * np.cos(2.0 * math.pi * u2),
            np.sqrt(u1) * np.sin(2.0 * math.pi * u3),
            np.sqrt(u1) * np.cos(2.0 * math.pi * u3),
        )
    )
    return quaternions.astype(np.float32)


def realistic_stone_pile(
    count: int,
    center_xy: tuple[float, float],
    base_z: float,
    base_radii: tuple[float, float],
    height: float,
    minimum_diameter: float,
    maximum_diameter: float,
    seed: int = 0,
) -> StonePile:
    """Pack non-overlapping, randomly oriented stones inside a conical mound.

    Collision-safe placement uses each irregular stone's bounding sphere. The
    3-D spatial hash keeps the exact 3,000-body generation inexpensive while
    allowing all stones to have independent size, aspect, pose, and color.
    """

    target = int(count)
    min_diameter = float(minimum_diameter)
    max_diameter = float(maximum_diameter)
    radius_x, radius_y = (float(value) for value in base_radii)
    mound_height = float(height)
    if target <= 0:
        raise ValueError(f"Stone count must be positive, got {count}")
    if min(min_diameter, max_diameter, radius_x, radius_y, mound_height) <= 0.0:
        raise ValueError("Stone and mound dimensions must be positive")
    if min_diameter > max_diameter:
        raise ValueError("minimum_diameter cannot exceed maximum_diameter")

    rng = np.random.default_rng(int(seed))
    diameters = _stone_diameters(target, min_diameter, max_diameter, rng)
    radii = 0.5 * diameters.astype(np.float64)

    # Aspect ratios make the convex template range from rounded rocks to flat
    # fragments. The largest axis remains the requested stone diameter.
    scales = np.empty((target, 3), dtype=np.float32)
    for index, diameter in enumerate(diameters):
        axes = np.asarray(
            [float(diameter), float(diameter) * rng.uniform(0.70, 0.95), float(diameter) * rng.uniform(0.55, 0.85)],
            dtype=np.float32,
        )
        scales[index] = axes[rng.permutation(3)]

    positions = np.empty((target, 3), dtype=np.float32)
    center_x, center_y = (float(value) for value in center_xy)
    cell_size = max_diameter
    grid: dict[tuple[int, int, int], list[int]] = {}
    placement_order = np.argsort(-diameters, kind="stable")

    def cell(point: np.ndarray) -> tuple[int, int, int]:
        return tuple(np.floor(point / cell_size).astype(np.int64).tolist())

    for placed_count, stone_index in enumerate(placement_order):
        radius = radii[stone_index]
        min_t = radius / mound_height
        max_t = min(1.0 - radius / mound_height, 1.0 - radius / radius_x, 1.0 - radius / radius_y)
        if max_t <= min_t:
            raise ValueError(f"Stone diameter {2.0 * radius:.3f} m does not fit inside the mound envelope")

        accepted = False
        for _ in range(2500):
            # Beta(1, 3) matches the decreasing cross-sectional area of a
            # cone and puts most stone volume in stable lower layers.
            t = min_t + (max_t - min_t) * rng.beta(1.0, 3.0)
            available_x = radius_x * (1.0 - t) - radius
            available_y = radius_y * (1.0 - t) - radius
            angle = rng.uniform(-math.pi, math.pi)
            radial = math.sqrt(rng.random())
            point = np.asarray(
                [
                    center_x + available_x * radial * math.cos(angle),
                    center_y + available_y * radial * math.sin(angle),
                    float(base_z) + t * mound_height,
                ],
                dtype=np.float64,
            )
            key = cell(point)
            collision = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for other_index in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                            minimum_distance = 1.015 * (radius + radii[other_index])
                            if float(np.linalg.norm(point - positions[other_index])) < minimum_distance:
                                collision = True
                                break
                        if collision:
                            break
                    if collision:
                        break
                if collision:
                    break
            if collision:
                continue

            positions[stone_index] = point
            grid.setdefault(key, []).append(int(stone_index))
            accepted = True
            break

        if not accepted:
            raise ValueError(
                f"Unable to place stone {placed_count + 1}/{target} without overlap; "
                "increase the mound envelope or reduce large-stone frequency"
            )

    return StonePile(
        positions=positions,
        diameters=diameters,
        scales=scales,
        rotations_xyzw=_random_quaternions_xyzw(target, rng),
        color_indices=rng.integers(0, 6, size=target, dtype=np.int16),
    )
