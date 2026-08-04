"""Perception student for the privileged excavator BC-Transformer.

This package is deliberately additive.  The state-only teacher collector,
trainer, and evaluator in :mod:`teacher_bc_transformer` are not imported or modified
by the student entry points.
"""

from .contracts import (
    DEFAULT_TEACHER_CHECKPOINT,
    STUDENT_OBS_SCHEMA_VERSION,
    STUDENT_PROPRIO_DIM,
)

__all__ = [
    "DEFAULT_TEACHER_CHECKPOINT",
    "STUDENT_OBS_SCHEMA_VERSION",
    "STUDENT_PROPRIO_DIM",
]
