from __future__ import annotations

from data_pipeline.mathscavator9000.dataset_paths import (
    MULTIMODAL_DATASET,
    MULTIMODAL_INSPECTION_SAMPLE,
)
from models.mathscavator9000.student_bc_transformer.contracts import (
    DEFAULT_TRAINING_DATASET,
)
from models.mathscavator9000.student_bc_transformer.dataset_contracts import (
    PHASE3_VLA_HDF5_CONTRACT,
    validate_training_dataset,
)
from models.mathscavator9000.student_bc_transformer.qa_dataset import inspect


def test_phase3_inspection_sample_is_a_direct_student_training_source() -> None:
    info = validate_training_dataset(
        MULTIMODAL_INSPECTION_SAMPLE,
        modalities=("proprio", "rgb", "depth", "scan"),
        train_key="train",
        valid_key="valid",
    )
    assert info.contract == PHASE3_VLA_HDF5_CONTRACT
    assert info.synthetic_env_metadata is True
    assert info.num_demos == 2
    assert info.total_steps == 16
    assert info.train_demos == 1
    assert info.valid_demos == 1
    assert info.env_metadata["env_kwargs"]["phase3_vla_state_dim"] == 21
    assert info.checkpoint_metadata["student_bc_proprio_dim"] == 18
    assert info.checkpoint_metadata["phase3_derived_state_used_by_bc"] is False


def test_phase3_qa_uses_its_release_contract_without_relabeling_student_v2() -> None:
    report = inspect(MULTIMODAL_INSPECTION_SAMPLE)
    assert report["passed"], report["failures"]
    assert report["dataset_contract"] == PHASE3_VLA_HDF5_CONTRACT
    assert any("no single teacher_checkpoint_sha256" in value for value in report["warnings"])
    assert DEFAULT_TRAINING_DATASET == MULTIMODAL_DATASET
