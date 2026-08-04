"""Canonical repository paths for MathScavator dataset lifecycles."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_ROOT = PROJECT_ROOT / "datasets" / "mathscavator9000"

RAW_ROOT = DATASETS_ROOT / "raw"
RAW_TELEOP_ROOT = RAW_ROOT / "teleop"

REFERENCE_ROOT = DATASETS_ROOT / "reference"
CANONICAL_LOADING_REFERENCE_ROOT = REFERENCE_ROOT / "canonical_loading_cycle"
CANONICAL_LOADING_REFERENCE = CANONICAL_LOADING_REFERENCE_ROOT / "reference.csv"

WORK_ROOT = DATASETS_ROOT / "work"
WORK_PRIVILEGED_STATE_ROOT = WORK_ROOT / "privileged_state"
WORK_MULTIMODAL_PERCEPTION_ROOT = WORK_ROOT / "multimodal_perception"

CURATED_ROOT = DATASETS_ROOT / "curated"
PRIVILEGED_RELEASE_ROOT = CURATED_ROOT / "privileged_state" / "isaac_mimic_loading_cycles_500"
PRIVILEGED_DATASET = PRIVILEGED_RELEASE_ROOT / "isaac_mimic_loading_cycles_500.hdf5"
PRIVILEGED_INSPECTION_SAMPLE = PRIVILEGED_RELEASE_ROOT / "inspection_sample_4episodes.hdf5"

MULTIMODAL_RELEASE_ROOT = (
    CURATED_ROOT / "multimodal_perception" / "teacher_labeled_loading_cycles_525"
)
MULTIMODAL_DATASET = MULTIMODAL_RELEASE_ROOT / "teacher_labeled_loading_cycles_525.hdf5"
MULTIMODAL_INSPECTION_SAMPLE = MULTIMODAL_RELEASE_ROOT / "inspection_sample_2episodes_8frames.hdf5"
