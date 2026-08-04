"""Validate the 19-D three-camera clearance LeRobot dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from lerobot.common.datasets.lerobot_dataset import (
    HF_LEROBOT_HOME,
    LeRobotDataset,
    LeRobotDatasetMetadata,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.mathscavator9000.student_vla_pi05.clearance_contracts import (
    ACTION_DIM,
    IMAGE_FEATURES,
    STATE_DIM,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default="local/student_excavator_pi05_clearance_dagger100",
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root or (
        Path(HF_LEROBOT_HOME) / Path(*args.repo_id.split("/"))
    )
    metadata = LeRobotDatasetMetadata(args.repo_id, root=root)
    delta = {
        "actions": [
            index / metadata.fps
            for index in range(args.action_horizon)
        ]
    }
    dataset = LeRobotDataset(
        args.repo_id,
        root=root,
        delta_timestamps=delta,
    )
    if len(dataset) != 22_500:
        raise ValueError(f"expected 22500 frames, found {len(dataset)}")
    if metadata.total_episodes != 90:
        raise ValueError(
            f"expected 90 episodes, found {metadata.total_episodes}"
        )

    summaries = []
    for index in sorted({0, len(dataset) // 2, len(dataset) - 1}):
        sample = dataset[index]
        images = {
            key: np.asarray(sample[key]) for key in IMAGE_FEATURES
        }
        state = np.asarray(sample["state"])
        actions = np.asarray(sample["actions"])
        if state.shape != (STATE_DIM,):
            raise ValueError(
                f"sample {index}: state shape {state.shape}"
            )
        if actions.shape != (args.action_horizon, ACTION_DIM):
            raise ValueError(
                f"sample {index}: action shape {actions.shape}"
            )
        if not np.isfinite(state).all() or not np.isfinite(actions).all():
            raise ValueError(f"sample {index}: non-finite state/actions")
        for key, image in images.items():
            if image.shape[0] != 3 or float(image.std()) < 1e-3:
                raise ValueError(
                    f"sample {index}: invalid {key} shape/value"
                )
        if float(np.max(np.abs(actions))) > 1.0 + 1e-5:
            raise ValueError(f"sample {index}: action outside [-1,1]")
        summaries.append(
            {
                "index": index,
                "state_shape": list(state.shape),
                "clearance_state_value": float(state[-1]),
                "action_chunk_shape": list(actions.shape),
                "image_shapes": {
                    key: list(image.shape)
                    for key, image in images.items()
                },
            }
        )

    manifest_path = root / "excavator_conversion.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("state_dim") != STATE_DIM:
        raise ValueError("manifest state_dim mismatch")
    if manifest.get("openpi_delta_action_transform") is not False:
        raise ValueError("manifest action-transform mismatch")
    if set(manifest.get("visual_streams", {})) != set(IMAGE_FEATURES):
        raise ValueError("manifest visual-stream mismatch")
    result = {
        "passed": True,
        "repo_id": args.repo_id,
        "root": str(root),
        "frames": len(dataset),
        "episodes": metadata.total_episodes,
        "fps": metadata.fps,
        "features": metadata.features,
        "samples": summaries,
    }
    payload = json.dumps(result, indent=2, default=str)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
