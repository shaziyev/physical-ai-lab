"""Create small, deterministic HDF5 samples from the full teaching datasets.

The samples preserve the robomimic-style hierarchy and metadata, but they are
for schema inspection and loader smoke tests only. They are not substitutes
for the complete training datasets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIVILEGED_RELEASE = (
    ROOT / "datasets" / "mathscavator9000" / "curated" / "privileged_state" / "isaac_mimic_loading_cycles_500"
)
MULTIMODAL_RELEASE = (
    ROOT / "datasets" / "mathscavator9000" / "curated" / "multimodal_perception" / "teacher_labeled_loading_cycles_525"
)
DEFAULT_TEACHER = PRIVILEGED_RELEASE / "isaac_mimic_loading_cycles_500.hdf5"
DEFAULT_MULTIMODAL = MULTIMODAL_RELEASE / "teacher_labeled_loading_cycles_525.hdf5"
DEFAULT_TEACHER_OUTPUT = PRIVILEGED_RELEASE / "inspection_sample_4episodes.hdf5"
DEFAULT_MULTIMODAL_OUTPUT = MULTIMODAL_RELEASE / "inspection_sample_2episodes_8frames.hdf5"


def _numeric_demo_key(name: str) -> tuple[int, str]:
    try:
        return int(name.rsplit("_", 1)[1]), name
    except (IndexError, ValueError):
        return 2**31 - 1, name


def _copy_attrs(source: h5py.AttributeManager, target: h5py.AttributeManager) -> None:
    for key, value in source.items():
        target[key] = value


def _copy_group_sliced(
    source: h5py.Group,
    target: h5py.Group,
    *,
    original_frames: int,
    kept_frames: int,
) -> None:
    _copy_attrs(source.attrs, target.attrs)
    for name, item in source.items():
        if isinstance(item, h5py.Group):
            child = target.create_group(name)
            _copy_group_sliced(
                item,
                child,
                original_frames=original_frames,
                kept_frames=kept_frames,
            )
            continue

        data = item[:kept_frames] if item.ndim > 0 and item.shape[0] == original_frames else item[()]
        options: dict[str, object] = {}
        if np.asarray(data).ndim > 0 and np.asarray(data).nbytes >= 4096:
            options.update(compression="gzip", compression_opts=4, shuffle=True)
        copied = target.create_dataset(name, data=data, **options)
        _copy_attrs(item.attrs, copied.attrs)


def _decode_names(values: np.ndarray) -> set[str]:
    return {value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values}


def _select_demos(source: h5py.File, episodes: int) -> list[str]:
    """Select deterministic demos while covering train and validation when available."""
    available = sorted(source["data"].keys(), key=_numeric_demo_key)
    selected: list[str] = []
    masks = source.get("mask")
    if masks is not None:
        for split_name in ("train", "valid"):
            if split_name not in masks:
                continue
            split = _decode_names(masks[split_name][()])
            match = next((name for name in available if name in split), None)
            if match is not None and match not in selected:
                selected.append(match)
    selected.extend(name for name in available if name not in selected)
    return selected[:episodes]


def create_sample(source_path: Path, output_path: Path, *, episodes: int, max_frames: int | None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()

    with h5py.File(source_path, "r") as source, h5py.File(temporary, "w") as output:
        _copy_attrs(source.attrs, output.attrs)
        output.attrs["inspection_sample"] = True
        output.attrs["inspection_source_name"] = source_path.name

        source_data = source["data"]
        output_data = output.create_group("data")
        _copy_attrs(source_data.attrs, output_data.attrs)

        selected = _select_demos(source, episodes)
        total_frames = 0
        for demo_name in selected:
            source_demo = source_data[demo_name]
            original_frames = int(source_demo.attrs.get("num_samples", source_demo["actions"].shape[0]))
            kept_frames = original_frames if max_frames is None else min(original_frames, max_frames)
            output_demo = output_data.create_group(demo_name)
            _copy_group_sliced(
                source_demo,
                output_demo,
                original_frames=original_frames,
                kept_frames=kept_frames,
            )
            output_demo.attrs["inspection_original_num_samples"] = original_frames
            output_demo.attrs["num_samples"] = kept_frames
            total_frames += kept_frames

        original_num_demos = int(output_data.attrs.get("num_demos", len(source_data)))
        output_data.attrs["inspection_source_num_demos"] = original_num_demos
        output_data.attrs["num_demos"] = len(selected)
        output_data.attrs["total"] = total_frames
        output_mask = output.create_group("mask")
        if "mask" in source:
            _copy_attrs(source["mask"].attrs, output_mask.attrs)
            for split_name in source["mask"]:
                split_values = _decode_names(source["mask"][split_name][()])
                matching = [name.encode("utf-8") for name in selected if name in split_values]
                output_mask.create_dataset(split_name, data=np.asarray(matching, dtype="S"))

    temporary.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--multimodal", type=Path, default=DEFAULT_MULTIMODAL)
    parser.add_argument("--teacher-output", "--teacher_output", dest="teacher_output", type=Path)
    parser.add_argument("--multimodal-output", "--multimodal_output", dest="multimodal_output", type=Path)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Replace the tracked inspection samples in both curated releases.",
    )
    args = parser.parse_args()
    if args.publish and (args.teacher_output is not None or args.multimodal_output is not None):
        parser.error("--publish cannot be combined with explicit output paths")
    if args.publish:
        args.teacher_output = DEFAULT_TEACHER_OUTPUT
        args.multimodal_output = DEFAULT_MULTIMODAL_OUTPUT
    elif args.teacher_output is None or args.multimodal_output is None:
        parser.error("choose --publish or provide both --teacher-output and --multimodal-output")

    create_sample(
        args.teacher,
        args.teacher_output,
        episodes=4,
        max_frames=None,
    )
    create_sample(
        args.multimodal,
        args.multimodal_output,
        episodes=2,
        max_frames=8,
    )


if __name__ == "__main__":
    main()
