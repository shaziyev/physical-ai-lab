"""Public release manifests and committed inspection samples stay aligned."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import pytest

from data_pipeline.mathscavator9000.dataset_paths import (
    MULTIMODAL_INSPECTION_SAMPLE,
    MULTIMODAL_RELEASE_ROOT,
    PRIVILEGED_INSPECTION_SAMPLE,
    PRIVILEGED_RELEASE_ROOT,
)


@pytest.mark.parametrize(
    ("release_root", "dataset_id", "sample"),
    (
        (PRIVILEGED_RELEASE_ROOT, "isaac_mimic_loading_cycles_500", PRIVILEGED_INSPECTION_SAMPLE),
        (MULTIMODAL_RELEASE_ROOT, "teacher_labeled_loading_cycles_525", MULTIMODAL_INSPECTION_SAMPLE),
    ),
)
def test_release_manifest_describes_the_committed_sample(
    release_root: Path,
    dataset_id: str,
    sample: Path,
) -> None:
    manifest_path = release_root / "manifest.json"
    assert manifest_path.is_file(), manifest_path
    assert sample.is_file(), sample
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dataset_id"] == dataset_id
    entry = next(item for item in manifest["files"] if item["path"] == sample.name)
    assert entry["distribution"] == "git"
    assert entry["bytes"] == sample.stat().st_size
    assert entry["sha256"] == hashlib.sha256(sample.read_bytes()).hexdigest()


@pytest.mark.parametrize("sample", (PRIVILEGED_INSPECTION_SAMPLE, MULTIMODAL_INSPECTION_SAMPLE))
def test_inspection_sample_preserves_train_and_validation_coverage(sample: Path) -> None:
    with h5py.File(sample, "r") as source:
        demos = set(source["data"].keys())
        train = set(source["mask/train"].asstr()[()])
        valid = set(source["mask/valid"].asstr()[()])
        assert train
        assert valid
        assert train.isdisjoint(valid)
        assert train | valid == demos
        assert int(source["data"].attrs["num_demos"]) == len(demos)


def test_privileged_sample_preserves_teacher_schema() -> None:
    with h5py.File(PRIVILEGED_INSPECTION_SAMPLE, "r") as source:
        for demo in source["data"].values():
            steps = int(demo.attrs["num_samples"])
            assert demo["obs/flat"].shape == (steps, 50)
            assert demo["next_obs/flat"].shape == (steps, 50)
            assert demo["actions"].shape == (steps, 4)
            assert int(demo.attrs["observation_schema_version"]) == 4
            assert int(demo.attrs["action_schema_version"]) == 4
            assert str(demo.attrs["action_mode"]) == "rate_direct"


def test_multimodal_sample_preserves_sensor_and_teacher_label_schema() -> None:
    with h5py.File(MULTIMODAL_INSPECTION_SAMPLE, "r") as source:
        for demo in source["data"].values():
            steps = int(demo.attrs["num_samples"])
            assert demo["obs/rgb"].shape == (steps, 192, 320, 3)
            assert demo["obs/rgb_left"].shape == (steps, 192, 320, 3)
            assert demo["obs/rgb_right"].shape == (steps, 192, 320, 3)
            assert demo["obs/depth"].shape == (steps, 2, 192, 320)
            assert demo["obs/scan"].shape == (steps, 2, 64, 512)
            assert demo["obs/proprio"].shape == (steps, 18)
            assert demo["teacher_obs"].shape == (steps, 50)
            assert demo["actions"].shape == (steps, 4)
