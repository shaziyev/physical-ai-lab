"""MathWorks-aligned hydraulic envelopes for the stock MathScavator9000.

The CAD joint coordinate is zero at the assembly pose used by the MathWorks
pin-location workbook.  That lets the planar pin geometry provide the local
cylinder length derivative ``d(length) / d(joint angle)``.  Multiplying its
absolute value by cylinder force gives the available joint torque.

This is a quasi-static pressure/flow envelope, not a chamber-compliance model:
it captures configuration-dependent leverage, directional piston areas, pump
flow limits, and relief pressures without claiming to simulate A/B pressure
transients.
"""

from __future__ import annotations

import math

import torch

# MathWorks Excavator-Simscape, pinned revision
# 1471ff7fc2d6636033c9a419b783294dc8d96c13.
BUCKET_RATED_VOLUME_M3 = 2.0
MATERIAL_DENSITY_KG_M3 = 2_500.0
BUCKET_NOMINAL_PAYLOAD_KG = BUCKET_RATED_VOLUME_M3 * MATERIAL_DENSITY_KG_M3
EMPTY_BUCKET_MASS_KG = 5_119.51057768466

CYLINDER_PRESSURE_LIMIT_BAR = (350.0, 400.0, 400.0)  # boom, stick, bucket
CYLINDER_HEAD_AREA_M2 = (0.0380132711084365, 0.0490873852123405, 0.0380132711084365)
CYLINDER_ROD_AREA_M2 = (0.0203416221664956, 0.0263893782901543, 0.0179070781253396)
CYLINDER_COUNT = (2.0, 1.0, 1.0)
CYLINDER_MAX_FLOW_LPM = (700.0, 600.0, 400.0)

SWING_PRESSURE_LIMIT_BAR = 260.0
SWING_DISPLACEMENT_M3_REV = 180.0e-6
SWING_GEAR_RATIO = 270.0
SWING_MAX_FLOW_LPM = 300.0
SWING_MAX_TORQUE_NM = SWING_PRESSURE_LIMIT_BAR * 1.0e5 * SWING_DISPLACEMENT_M3_REV / (2.0 * math.pi) * SWING_GEAR_RATIO
SWING_MAX_VELOCITY_RAD_S = SWING_MAX_FLOW_LPM / 60_000.0 / SWING_DISPLACEMENT_M3_REV / SWING_GEAR_RATIO * 2.0 * math.pi

# Global X/Z pin locations at the zero-joint CAD assembly pose (metres).
_A1 = (0.0, 0.7)  # chassis -> boom pivot
_A2 = (0.9, 0.475)  # chassis -> boom cylinder
_B1 = (1.68249907522591, 3.60499630090365)  # boom -> boom cylinder
_B2 = (1.80504051576855, 4.12687305508009)  # boom -> stick cylinder
_B3 = (5.70118539628861, 3.22528506930315)  # boom -> stick pivot
_C1 = (5.66423534711258, 4.26413744604679)  # stick -> stick cylinder
_C2 = (6.45282899816691, 3.64176675384092)  # stick -> bucket cylinder
_C3 = (7.23751289059799, 1.59793868517682)  # stick -> linkage pivot
_C4 = (7.59575593435569, 0.933947442765286)  # stick -> bucket pivot
_D1 = (8.14673051743287, 1.33929256596639)  # bucket -> linkage
_E1 = (8.02253937172816, 2.04405382045514)  # linkage -> bucket cylinder

# The static PhysX guards are maxima over the complete CAD joint ranges.  The
# tighter directional/configuration-dependent bounds are applied every physics
# substep by ExcavatorDigEnv._apply_action().
JOINT_EFFORT_LIMIT_NM = (201_109.0, 2_468_600.0, 2_041_300.0, 956_300.0)
JOINT_VELOCITY_LIMIT_RAD_S = (0.647, 0.670, 1.220, 2.000)

# A 0.05 rad static target error reaches approximately the maximum hydraulic
# torque.  Damping is kept below 20% of maximum effort at rated speed so a
# reversal cannot consume the complete pressure budget.
JOINT_STIFFNESS_NM_RAD = (4.0e6, 5.0e7, 4.0e7, 1.9e7)
JOINT_DAMPING_NM_S_RAD = (5.0e4, 1.0e6, 2.5e5, 7.5e4)


def _tensor(point: tuple[float, float], like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(point, device=like.device, dtype=like.dtype)


def _rotate(vector: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate one 2D vector by a batch of angles."""

    cosine = torch.cos(angle)
    sine = torch.sin(angle)
    return torch.stack((cosine * vector[0] - sine * vector[1], sine * vector[0] + cosine * vector[1]), dim=-1)


def _direct_cylinder_arm(
    angle: torch.Tensor,
    pivot_point: tuple[float, float],
    base_point: tuple[float, float],
    attachment_point: tuple[float, float],
) -> torch.Tensor:
    pivot = _tensor(pivot_point, angle)
    base = _tensor(base_point, angle)
    local_attachment = _tensor(attachment_point, angle) - pivot
    rotated = _rotate(local_attachment, angle)
    attachment = pivot + rotated
    cylinder_vector = attachment - base
    unit_cylinder = (
        cylinder_vector / torch.clamp(torch.linalg.vector_norm(cylinder_vector, dim=-1), min=1.0e-8)[..., None]
    )
    tangent = torch.stack((-rotated[..., 1], rotated[..., 0]), dim=-1)
    return torch.abs(torch.sum(unit_cylinder * tangent, dim=-1))


def _bucket_cylinder_length(angle: torch.Tensor) -> torch.Tensor:
    """Solve the stock bucket four-bar linkage and return cylinder length."""

    c2 = _tensor(_C2, angle)
    c3 = _tensor(_C3, angle)
    c4 = _tensor(_C4, angle)
    d1_reference = _tensor(_D1, angle)
    e1_reference = _tensor(_E1, angle)
    d1 = c4 + _rotate(d1_reference - c4, angle)

    radius_stick = torch.linalg.vector_norm(e1_reference - c3)
    radius_bucket = torch.linalg.vector_norm(e1_reference - d1_reference)
    center_delta = d1 - c3
    center_distance = torch.clamp(torch.linalg.vector_norm(center_delta, dim=-1), min=1.0e-8)
    along = (radius_stick**2 - radius_bucket**2 + center_distance**2) / (2.0 * center_distance)
    height_sq = torch.clamp(radius_stick**2 - along**2, min=0.0)
    midpoint = c3 + along[..., None] * center_delta / center_distance[..., None]
    perpendicular = torch.stack((-center_delta[..., 1], center_delta[..., 0]), dim=-1)
    linkage_pin = midpoint + torch.sqrt(height_sq)[..., None] * perpendicular / center_distance[..., None]
    return torch.linalg.vector_norm(linkage_pin - c2, dim=-1)


def cylinder_moment_arms(joint_pos_rad: torch.Tensor) -> torch.Tensor:
    """Return boom/stick/bucket ``|dL/dq|`` leverage in metres.

    ``joint_pos_rad`` must end with the three cylinder-driven joint positions.
    """

    if joint_pos_rad.shape[-1] != 3:
        raise ValueError(f"Expected (..., 3) boom/stick/bucket positions; got {tuple(joint_pos_rad.shape)}")
    boom = _direct_cylinder_arm(joint_pos_rad[..., 0], _A1, _A2, _B1)
    stick = _direct_cylinder_arm(joint_pos_rad[..., 1], _B3, _B2, _C1)
    epsilon = 1.0e-4
    bucket = torch.abs(
        (
            _bucket_cylinder_length(joint_pos_rad[..., 2] + epsilon)
            - _bucket_cylinder_length(joint_pos_rad[..., 2] - epsilon)
        )
        / (2.0 * epsilon)
    )
    return torch.stack((boom, stick, bucket), dim=-1)


def _directional_cylinder_areas(like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return areas for negative and positive joint torque directions."""

    head = torch.as_tensor(CYLINDER_HEAD_AREA_M2, device=like.device, dtype=like.dtype)
    rod = torch.as_tensor(CYLINDER_ROD_AREA_M2, device=like.device, dtype=like.dtype)
    # Boom +q extends, stick +q retracts, and bucket -q extends.
    negative = torch.stack((rod[0], head[1], head[2]))
    positive = torch.stack((head[0], rod[1], rod[2]))
    return negative, positive


def hydraulic_effort_bounds(joint_pos_rad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return negative/positive joint effort magnitudes in N m."""

    if joint_pos_rad.shape[-1] != 4:
        raise ValueError(f"Expected (..., 4) joint positions; got {tuple(joint_pos_rad.shape)}")
    arms = cylinder_moment_arms(joint_pos_rad[..., 1:4])
    pressure = torch.as_tensor(CYLINDER_PRESSURE_LIMIT_BAR, device=joint_pos_rad.device, dtype=joint_pos_rad.dtype)
    count = torch.as_tensor(CYLINDER_COUNT, device=joint_pos_rad.device, dtype=joint_pos_rad.dtype)
    negative_area, positive_area = _directional_cylinder_areas(joint_pos_rad)
    negative_cylinder = arms * negative_area * count * pressure * 1.0e5
    positive_cylinder = arms * positive_area * count * pressure * 1.0e5
    swing = torch.full_like(joint_pos_rad[..., :1], SWING_MAX_TORQUE_NM)
    return torch.cat((swing, negative_cylinder), dim=-1), torch.cat((swing, positive_cylinder), dim=-1)


def hydraulic_velocity_bounds(joint_pos_rad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return negative/positive joint speed magnitudes in rad/s from max flow."""

    if joint_pos_rad.shape[-1] != 4:
        raise ValueError(f"Expected (..., 4) joint positions; got {tuple(joint_pos_rad.shape)}")
    arms = torch.clamp(cylinder_moment_arms(joint_pos_rad[..., 1:4]), min=1.0e-3)
    count = torch.as_tensor(CYLINDER_COUNT, device=joint_pos_rad.device, dtype=joint_pos_rad.dtype)
    flow = torch.as_tensor(CYLINDER_MAX_FLOW_LPM, device=joint_pos_rad.device, dtype=joint_pos_rad.dtype) / 60_000.0
    flow_per_cylinder = flow / count
    negative_area, positive_area = _directional_cylinder_areas(joint_pos_rad)
    negative_cylinder = flow_per_cylinder / negative_area / arms
    positive_cylinder = flow_per_cylinder / positive_area / arms
    static_cap = torch.as_tensor(JOINT_VELOCITY_LIMIT_RAD_S[1:], device=joint_pos_rad.device, dtype=joint_pos_rad.dtype)
    negative_cylinder = torch.minimum(negative_cylinder, static_cap)
    positive_cylinder = torch.minimum(positive_cylinder, static_cap)
    swing = torch.full_like(joint_pos_rad[..., :1], SWING_MAX_VELOCITY_RAD_S)
    return torch.cat((swing, negative_cylinder), dim=-1), torch.cat((swing, positive_cylinder), dim=-1)


def cylinder_pressure_bar(joint_torque_nm: torch.Tensor, cylinder_joint_pos_rad: torch.Tensor) -> torch.Tensor:
    """Estimate required cylinder pressure from applied boom/stick/bucket torque."""

    if joint_torque_nm.shape[-1] != 3 or cylinder_joint_pos_rad.shape[-1] != 3:
        raise ValueError("Torque and position inputs must end with boom/stick/bucket dimensions")
    arms = torch.clamp(cylinder_moment_arms(cylinder_joint_pos_rad), min=1.0e-3)
    count = torch.as_tensor(CYLINDER_COUNT, device=joint_torque_nm.device, dtype=joint_torque_nm.dtype)
    negative_area, positive_area = _directional_cylinder_areas(joint_torque_nm)
    area = torch.where(joint_torque_nm < 0.0, negative_area, positive_area)
    pressure_pa = torch.abs(joint_torque_nm) / torch.clamp(arms * area * count, min=1.0e-8)
    return pressure_pa / 1.0e5
