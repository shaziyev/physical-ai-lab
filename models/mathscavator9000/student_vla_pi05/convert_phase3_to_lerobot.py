"""Convert the Phase 3 union to LeRobot with critical-window weighting.

Two changes from the bed-X/Y converter this derives from:

* the critical window starts at the carry step resolved by the shared
  ``carry_commit_index``, not at ``argmax(bucket) + 1``. That local rule put
  the window start inside the pile-contact transient, which is a different
  instant from the one every metric now uses;
* the manifest reports unique and weighted frame counts separately. Repeating
  the critical window is equivalent to weighted sampling, but reporting only
  the weighted total is what made a 45,000-frame run look like 108,344 frames
  and its 5,000 steps look like a fifth of an epoch instead of a ninth.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.mathscavator9000.contracts.subtasks import carry_commit_index
from models.mathscavator9000.student_vla_pi05.bed_xy_contracts import (
    PROPRIO_NAMES,
    STATE_DIM,
    append_bed_xy_state,
)
from models.mathscavator9000.student_vla_pi05.clearance_contracts import CLEARANCE_SCALE_M
from models.mathscavator9000.student_vla_pi05.contracts import (
    ACTION_DIM,
    ACTION_NAMES,
    FPS,
    IMAGE_FEATURES,
    PILOT_PROMPTS,
    RGB_HEIGHT,
    RGB_KEYS,
    RGB_WIDTH,
)


def _decode(values) -> list[str]:
    return [
        value.decode() if isinstance(value, bytes) else str(value)
        for value in values
    ]


def _append_clearance_state(
    proprio: np.ndarray,
    clearance_m: np.ndarray,
) -> np.ndarray:
    state = np.asarray(proprio, np.float32)
    clearance = np.asarray(clearance_m, np.float32)
    if state.shape[-1] != 18 or clearance.shape != state.shape[:-1]:
        raise ValueError(
            f"invalid proprio/clearance shapes {state.shape}, "
            f"{clearance.shape}"
        )
    normalized = np.clip(
        clearance / CLEARANCE_SCALE_M,
        -2.0,
        2.0,
    )[..., None]
    return np.concatenate((state, normalized), axis=-1)


def _features() -> dict[str, Any]:
    image = {
        "dtype": "image",
        "shape": (RGB_HEIGHT, RGB_WIDTH, 3),
        "names": ["height", "width", "channel"],
    }
    return {
        **{key: dict(image) for key in IMAGE_FEATURES},
        "state": {
            "dtype": "float32",
            "shape": (STATE_DIM,),
            "names": list(PROPRIO_NAMES),
        },
        "actions": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": list(ACTION_NAMES),
        },
    }


def _critical_window(group: h5py.Group) -> tuple[int, int]:
    count = int(group.attrs["num_samples"])
    bucket = np.asarray(group["bucket_mass_kg"], np.float32)
    delivered = np.asarray(group["delivered_mass_kg"], np.float32)
    delta = np.diff(delivered, prepend=delivered[0])
    delivery_indices = np.flatnonzero(delta > 1.0)
    first_delivery = (
        int(delivery_indices[0]) if len(delivery_indices) else count - 1
    )
    carry_start = carry_commit_index(bucket.astype(np.float64), first_delivery)
    reference = max(float(bucket[carry_start]), 1.0)
    empty = np.flatnonzero(
        (np.arange(count) >= first_delivery)
        & (bucket <= max(0.05 * reference, 10.0))
    )
    dump_end = int(empty[0]) if len(empty) else min(first_delivery + 30, count - 1)
    intervention = int(group.attrs.get("dagger_intervention_step", -1))
    starts = [max(carry_start - 8, 0)]
    ends = [min(dump_end + 16, count)]
    if intervention >= 0:
        starts.append(max(intervention - 8, 0))
        ends.append(min(intervention + 40, count))
    start = min(starts)
    stop = max(ends)
    if stop - start < 32:
        stop = min(start + 32, count)
    return start, stop


def _safe_remove(path: Path, repo_id: str) -> None:
    resolved = path.resolve()
    expected_tail = Path(*repo_id.split("/"))
    if resolved.parts[-len(expected_tail.parts) :] != expected_tail.parts:
        raise ValueError(f"refusing to remove unexpected path: {resolved}")
    shutil.rmtree(resolved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--repo-id",
        default="local/student_excavator_pi05_phase3_union525",
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--image-writer-threads", type=int, default=8)
    parser.add_argument(
        "--split",
        choices=("train", "valid"),
        default="train",
        help="Which HDF5 mask to convert. The held-out split is needed as a "
             "separate LeRobot repo so training can score validation loss.",
    )
    parser.add_argument(
        "--existing-critical-weight",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--targeted-critical-weight",
        type=int,
        default=3,
    )
    args = parser.parse_args()
    if (
        args.existing_critical_weight < 1
        or args.targeted_critical_weight < 1
    ):
        raise ValueError("critical-window weights must be positive")
    from lerobot.common.datasets.lerobot_dataset import (
        HF_LEROBOT_HOME,
        LeRobotDataset,
    )

    root = args.root or Path(HF_LEROBOT_HOME)
    dataset_root = root / Path(*args.repo_id.split("/"))
    if dataset_root.exists():
        if not args.overwrite:
            raise FileExistsError(dataset_root)
        _safe_remove(dataset_root, args.repo_id)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=dataset_root,
        robot_type="excavator_4dof_rate_direct_clearance_bedxy",
        fps=10,
        features=_features(),
        use_videos=True,
        image_writer_threads=args.image_writer_threads,
        image_writer_processes=0,
    )
    source_episodes = []
    converted_episodes = []
    total_frames = 0
    critical_source_frames = 0
    critical_weighted_frames = 0
    with h5py.File(args.input, "r") as handle:
        names = _decode(handle[f"mask/{args.split}"][:])
        for source_index, name in enumerate(names):
            group = handle[f"data/{name}"]
            base = np.asarray(group["obs/proprio"], np.float32)
            clearance_state = _append_clearance_state(
                base,
                np.asarray(group["estimated_clearance_m"], np.float32),
            )
            state = append_bed_xy_state(
                clearance_state,
                np.asarray(
                    group["estimated_bed_error_xy_m"],
                    np.float32,
                ),
            )
            actions = np.asarray(group["actions"], np.float32)
            images = {
                feature: np.asarray(group[f"obs/{key}"], np.uint8)
                for feature, key in zip(
                    IMAGE_FEATURES,
                    RGB_KEYS,
                    strict=True,
                )
            }
            critical = _critical_window(group)
            focus = str(
                group.attrs.get("recovery_focus", "general")
            )
            targeted = focus in {
                "high_clearance",
                "return_stall",
                "height_xy_mixed",
            }
            critical_weight = (
                int(args.targeted_critical_weight)
                if targeted
                else int(args.existing_critical_weight)
            )
            variants = [("full", 0, len(state))]
            variants.extend(
                (
                    f"critical_repeat_{repeat}",
                    *critical,
                )
                for repeat in range(1, critical_weight)
            )
            prompt = PILOT_PROMPTS[source_index % len(PILOT_PROMPTS)]
            for variant, start, stop in variants:
                for frame in range(start, stop):
                    dataset.add_frame(
                        {
                            **{
                                key: value[frame]
                                for key, value in images.items()
                            },
                            "state": state[frame],
                            "actions": actions[frame],
                            "task": prompt,
                        }
                    )
                dataset.save_episode()
                converted_episodes.append(
                    {
                        "source_demo": name,
                        "variant": variant,
                        "source_start": start,
                        "source_stop": stop,
                        "num_frames": stop - start,
                    }
                )
                total_frames += stop - start
            critical_length = critical[1] - critical[0]
            critical_source_frames += critical_length
            critical_weighted_frames += (
                critical_weight * critical_length
            )
            source_episodes.append(
                {
                    "source_demo": name,
                    "truck_side": str(group.attrs["truck_side"]),
                    "collection_mode": str(
                        group.attrs["collection_mode"]
                    ),
                    "recovery_focus": focus,
                    "targeted_height_return_recovery": targeted,
                    "critical_window_effective_weight": (
                        critical_weight
                    ),
                    "critical_window": list(critical),
                }
            )
            print(
                f"[{source_index + 1:03d}/{len(names):03d}] "
                f"{name} critical={critical[0]}:{critical[1]}",
                flush=True,
            )
    manifest = {
        "contract_version": 2,
        "source": str(args.input.resolve()),
        "source_split": args.split,
        "repo_id": args.repo_id,
        "dataset_root": str(dataset_root),
        "fps": FPS,
        "state_dim": STATE_DIM,
        "state_layout": list(PROPRIO_NAMES),
        "state_semantics": (
            "deployable physical-machine proprioception plus normalized "
            "LiDAR/FK bed-rim clearance and RGB/LiDAR/FK estimated "
            "bed-center-minus-bucket X/Y"
        ),
        "visual_streams": {
            "image": "front_rgbd_camera.rgb",
            "image_left": "cab_left_rgb_camera.rgb",
            "image_right": "cab_right_rgb_camera.rgb",
        },
        "visual_synchronization": "same_10hz_policy_step",
        "action_layout": list(ACTION_NAMES),
        "action_semantics": (
            "privileged teacher correction in normalized direct joint-rate "
            "physical machine frame"
        ),
        "openpi_delta_action_transform": False,
        "num_source_episodes": len(source_episodes),
        "num_converted_episodes": len(converted_episodes),
        "num_frames": total_frames,
        # The number to size a training budget from. `num_frames` counts the
        # repeated critical window, so an epoch over it is not an epoch over
        # the data.
        "num_unique_frames": 250 * len(source_episodes),
        "epoch_frames": 250 * len(source_episodes),
        "weighted_frames": total_frames,
        "weighted_to_unique_ratio": (
            total_frames / max(250 * len(source_episodes), 1)
        ),
        "critical_source_frames": critical_source_frames,
        "critical_weighted_frames": critical_weighted_frames,
        "critical_window_effective_weight": (
            float(args.existing_critical_weight)
            if args.existing_critical_weight
            == args.targeted_critical_weight
            else None
        ),
        "critical_window_effective_weights": {
            "existing": float(args.existing_critical_weight),
            "targeted_height_return": float(
                args.targeted_critical_weight
            ),
        },
        "weighting": (
            "one full episode plus configurable contiguous copies of "
            "the union of carry/dump and DAgger recovery windows; "
            f"existing={args.existing_critical_weight}x, "
            f"targeted={args.targeted_critical_weight}x"
        ),
        "source_episodes": source_episodes,
        "converted_episodes": converted_episodes,
    }
    path = dataset_root / "excavator_conversion.json"
    path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in manifest.items()
                if key not in {"source_episodes", "converted_episodes"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
