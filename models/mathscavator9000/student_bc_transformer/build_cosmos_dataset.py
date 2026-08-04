"""Append curated Cosmos RGB variants without changing geometry or labels."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.mathscavator9000.student_bc_transformer.contracts import DEFAULT_DATASET

MAX_FRAME_SLACK = 3


def _read_clip(path: Path, height: int, width: int) -> np.ndarray:
    import imageio.v3 as imageio
    from PIL import Image

    frames = imageio.imread(str(path))
    if frames.ndim == 3:
        frames = frames[None]
    result = np.empty((frames.shape[0], height, width, 3), dtype=np.uint8)
    for index, frame in enumerate(frames):
        image = Image.fromarray(np.asarray(frame[..., :3], dtype=np.uint8))
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        result[index] = np.asarray(image, dtype=np.uint8)
    return result


def _align_frames(frames: np.ndarray, target: int, name: str) -> np.ndarray:
    difference = int(frames.shape[0]) - int(target)
    if abs(difference) > MAX_FRAME_SLACK:
        raise ValueError(
            f"{name}: generated clip has {frames.shape[0]} frames, expected {target} "
            f"(maximum slack {MAX_FRAME_SLACK})"
        )
    if difference > 0:
        return frames[:target]
    if difference < 0:
        return np.concatenate(
            (frames, np.repeat(frames[-1:], -difference, axis=0)),
            axis=0,
        )
    return frames


def _accepted_entries(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("accepted", payload if isinstance(payload, list) else [])
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"accepted manifest contains no entries: {path}")
    return [dict(entry) for entry in entries]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Cosmos-augmented student dataset.")
    parser.add_argument("--source", default=str(DEFAULT_DATASET))
    parser.add_argument("--accepted", required=True)
    parser.add_argument("--clips_dir", default="")
    parser.add_argument(
        "--output",
        default=str(
            Path(__file__).resolve().parents[3]
            / "datasets"
            / "mathscavator9000"
            / "work"
            / "multimodal_perception"
            / "student_teacher1600_cosmos.hdf5"
        ),
    )
    args = parser.parse_args()
    source_path = Path(args.source).resolve()
    accepted_path = Path(args.accepted).resolve()
    clips_dir = Path(args.clips_dir).resolve() if args.clips_dir else accepted_path.parent
    output_path = Path(args.output).resolve()
    partial_path = output_path.with_name(output_path.name + ".partial")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    if partial_path.exists():
        raise FileExistsError(f"partial output already exists: {partial_path}")

    entries = _accepted_entries(accepted_path)
    try:
        with h5py.File(source_path, "r") as source, h5py.File(partial_path, "w") as output:
            source.copy("data", output)
            source.copy("mask", output)
            data = output["data"]
            mask = output["mask"]
            existing = sorted(
                (name for name in data if name.startswith("demo_")),
                key=lambda value: int(value.split("_")[1]),
            )
            train = list(mask["train"].asstr()[()])
            augmented: list[str] = []
            next_index = len(existing)
            added_steps = 0

            for entry in entries:
                source_name = str(entry["src_demo"])
                if source_name not in source["data"]:
                    raise KeyError(f"Cosmos source demo does not exist: {source_name}")
                clip_path = Path(str(entry["clip"]))
                if not clip_path.is_absolute():
                    clip_path = clips_dir / clip_path
                source_demo = source[f"data/{source_name}"]
                target = int(source_demo.attrs["num_samples"])
                height, width, channels = source_demo["obs/rgb"].shape[1:]
                if channels != 3:
                    raise ValueError(f"{source_name}: expected HWC RGB")
                frames = _align_frames(
                    _read_clip(clip_path, int(height), int(width)),
                    target,
                    clip_path.name,
                )

                new_name = f"demo_{next_index}"
                # The source demos were already copied into this output file.
                # Hard-link unchanged arrays so RGB augmentation does not
                # duplicate depth, LiDAR, proprio, labels, or telemetry.
                base_demo = data[source_name]
                demo = data.create_group(new_name)
                for key, value in base_demo.attrs.items():
                    demo.attrs[key] = value
                obs = demo.create_group("obs")
                for key in base_demo["obs"]:
                    if key != "rgb":
                        obs[key] = base_demo[f"obs/{key}"]
                for key in base_demo:
                    if key != "obs":
                        demo[key] = base_demo[key]
                obs.create_dataset(
                    "rgb",
                    data=frames,
                    compression="gzip",
                    compression_opts=1,
                    shuffle=True,
                    chunks=(1, *frames.shape[1:]),
                )
                demo.attrs["cosmos_source_demo"] = source_name
                demo.attrs["cosmos_variant"] = str(entry.get("variant", ""))
                demo.attrs["cosmos_prompt"] = str(entry.get("prompt", ""))
                demo.attrs["cosmos_clip"] = str(clip_path.resolve())
                train.append(new_name)
                augmented.append(new_name)
                next_index += 1
                added_steps += target
                print(
                    f"[cosmos-build] {len(augmented)}/{len(entries)} "
                    f"{source_name} -> {new_name}",
                    flush=True,
                )

            del mask["train"]
            mask.create_dataset(
                "train",
                data=np.asarray(train, dtype=h5py.string_dtype("utf-8")),
            )
            if "cosmos_aug" in mask:
                del mask["cosmos_aug"]
            mask.create_dataset(
                "cosmos_aug",
                data=np.asarray(augmented, dtype=h5py.string_dtype("utf-8")),
            )
            data.attrs["total"] = int(data.attrs.get("total", 0)) + int(added_steps)
            data.attrs["num_demos"] = int(data.attrs.get("num_demos", len(existing))) + len(augmented)
            data.attrs["cosmos_source_dataset"] = str(source_path)
            data.attrs["cosmos_accepted_manifest"] = str(accepted_path)
            data.attrs["cosmos_augmented_demos"] = len(augmented)
            output.flush()
        os.replace(partial_path, output_path)
    except Exception:
        # Retain a partial file for forensic inspection instead of silently
        # deleting a potentially expensive copy.
        raise
    print(f"[cosmos-build] published {output_path}", flush=True)


if __name__ == "__main__":
    main()
