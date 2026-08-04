"""Convert the 19-D clean/DAgger excavator source to LeRobot for OpenPI."""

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

from models.mathscavator9000.student_vla_pi05.clearance_contracts import (
    ACTION_DIM,
    ACTION_NAMES,
    CLEARANCE_SCALE_M,
    FPS,
    IMAGE_FEATURES,
    PILOT_PROMPTS,
    PROPRIO_NAMES,
    RGB_HEIGHT,
    RGB_KEYS,
    RGB_WIDTH,
    STATE_DIM,
    inspect_clearance_source,
    selected_demos,
)


def _append_clearance_state(
    proprio: np.ndarray,
    clearance_m: np.ndarray,
) -> np.ndarray:
    base = np.asarray(proprio, dtype=np.float32)
    clearance = np.asarray(clearance_m, dtype=np.float32)
    if base.ndim != 2 or clearance.shape != base.shape[:-1]:
        raise ValueError(
            f"cannot append clearance {clearance.shape} to state {base.shape}"
        )
    normalized = np.clip(
        clearance / CLEARANCE_SCALE_M,
        -2.0,
        2.0,
    ).astype(np.float32)
    return np.concatenate((base, normalized[:, None]), axis=-1)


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


def _safe_remove(path: Path, repo_id: str) -> None:
    resolved = path.resolve()
    expected_tail = Path(*repo_id.split("/"))
    if resolved.parts[-len(expected_tail.parts) :] != expected_tail.parts:
        raise ValueError(f"refusing to remove unexpected path: {resolved}")
    shutil.rmtree(resolved)


def convert(args: argparse.Namespace) -> None:
    from lerobot.common.datasets.lerobot_dataset import (
        HF_LEROBOT_HOME,
        LeRobotDataset,
    )

    source = args.input.resolve()
    report = inspect_clearance_source(source, sample_images=False)
    if not report["passed"]:
        raise ValueError(
            "source QA failed:\n"
            + "\n".join(f"- {item}" for item in report["failures"])
        )
    root = args.root or Path(HF_LEROBOT_HOME)
    dataset_root = root / Path(*args.repo_id.split("/"))
    if dataset_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{dataset_root} exists; pass --overwrite to replace it"
            )
        _safe_remove(dataset_root, args.repo_id)

    with h5py.File(source, "r") as handle:
        names = selected_demos(handle, args.split)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=dataset_root,
        robot_type="excavator_4dof_rate_direct_clearance",
        fps=FPS,
        features=_features(),
        use_videos=True,
        image_writer_threads=args.image_writer_threads,
        image_writer_processes=0,
    )

    state_min = np.full(STATE_DIM, np.inf, np.float32)
    state_max = np.full(STATE_DIM, -np.inf, np.float32)
    action_min = np.full(ACTION_DIM, np.inf, np.float32)
    action_max = np.full(ACTION_DIM, -np.inf, np.float32)
    episodes: list[dict[str, Any]] = []
    total_frames = 0
    with h5py.File(source, "r") as handle:
        for demo_name in names:
            group = handle[f"data/{demo_name}"]
            base_state = np.asarray(group["obs/proprio"], np.float32)
            clearance = np.asarray(
                group["estimated_clearance_m"],
                np.float32,
            )
            state = _append_clearance_state(base_state, clearance)
            # DAgger requires the teacher correction, not the mixed behavior
            # command that produced the recovery state.
            actions = np.asarray(group["actions"], np.float32)
            images = {
                feature: np.asarray(group[f"obs/{key}"], np.uint8)
                for feature, key in zip(
                    IMAGE_FEATURES,
                    RGB_KEYS,
                    strict=True,
                )
            }
            count = state.shape[0]
            if state.shape != (count, STATE_DIM):
                raise ValueError(
                    f"{demo_name}: unexpected state shape {state.shape}"
                )
            if actions.shape != (count, ACTION_DIM):
                raise ValueError(
                    f"{demo_name}: unexpected action shape {actions.shape}"
                )
            if any(image.shape[0] != count for image in images.values()):
                raise ValueError(f"{demo_name}: unaligned images")
            if not np.isfinite(state).all() or not np.isfinite(actions).all():
                raise ValueError(f"{demo_name}: non-finite state/actions")

            prompt = PILOT_PROMPTS[len(episodes) % len(PILOT_PROMPTS)]
            for index in range(count):
                dataset.add_frame(
                    {
                        **{
                            key: image[index]
                            for key, image in images.items()
                        },
                        "state": state[index],
                        "actions": actions[index],
                        "task": prompt,
                    }
                )
            dataset.save_episode()
            state_min = np.minimum(state_min, state.min(axis=0))
            state_max = np.maximum(state_max, state.max(axis=0))
            action_min = np.minimum(action_min, actions.min(axis=0))
            action_max = np.maximum(action_max, actions.max(axis=0))
            total_frames += count
            episodes.append(
                {
                    "episode_index": len(episodes),
                    "source_demo": demo_name,
                    "source_num_samples": count,
                    "truck_side": str(group.attrs["truck_side"]),
                    "collection_mode": str(
                        group.attrs["collection_mode"]
                    ),
                    "prompt": prompt,
                }
            )
            print(
                f"[{len(episodes):03d}/{len(names):03d}] {demo_name} "
                f"{group.attrs['collection_mode']} {count} frames",
                flush=True,
            )

    manifest = {
        "contract_version": 2,
        "sources": [str(source)],
        "source_split": args.split,
        "repo_id": args.repo_id,
        "dataset_root": str(dataset_root),
        "fps": FPS,
        "num_episodes": len(episodes),
        "num_frames": total_frames,
        "visual_streams": {
            "image": "front_rgbd_camera.rgb",
            "image_left": "cab_left_rgb_camera.rgb",
            "image_right": "cab_right_rgb_camera.rgb",
        },
        "visual_synchronization": "same_10hz_policy_step",
        "state_dim": STATE_DIM,
        "state_layout": list(PROPRIO_NAMES),
        "state_semantics": (
            "deployable physical-machine proprioception plus normalized "
            "LiDAR/FK estimated bed-rim clearance"
        ),
        "state_min": state_min.tolist(),
        "state_max": state_max.tolist(),
        "action_layout": list(ACTION_NAMES),
        "action_semantics": (
            "privileged teacher correction in normalized direct joint-rate "
            "physical machine frame"
        ),
        "action_min": action_min.tolist(),
        "action_max": action_max.tolist(),
        "openpi_delta_action_transform": False,
        "episodes": episodes,
    }
    path = dataset_root / "excavator_conversion.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "episodes"},
            indent=2,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--repo-id",
        default="local/student_excavator_pi05_clearance_dagger100",
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--split",
        choices=("train", "valid", "all"),
        default="train",
    )
    parser.add_argument("--image-writer-threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
