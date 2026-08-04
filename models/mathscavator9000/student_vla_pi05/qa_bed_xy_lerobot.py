"""Validate the weighted 21-D three-camera bed-X/Y LeRobot dataset."""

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

from models.mathscavator9000.student_vla_pi05.bed_xy_contracts import STATE_DIM
from models.mathscavator9000.student_vla_pi05.contracts import ACTION_DIM, IMAGE_FEATURES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default=(
            "local/"
            "student_excavator_pi05_bedxy_dagger150_weighted3x"
        ),
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--expected-existing-critical-weight",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--expected-targeted-critical-weight",
        type=float,
        default=3.0,
    )
    args = parser.parse_args()
    root = args.root or (
        Path(HF_LEROBOT_HOME) / Path(*args.repo_id.split("/"))
    )
    manifest_path = root / "excavator_conversion.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_episodes = int(manifest["num_converted_episodes"])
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
    if len(dataset) != int(manifest["num_frames"]):
        raise ValueError(
            f"expected {manifest['num_frames']} frames, found {len(dataset)}"
        )
    if metadata.total_episodes != expected_episodes:
        raise ValueError(
            f"expected {expected_episodes} episodes, "
            f"found {metadata.total_episodes}"
        )
    if manifest.get("state_dim") != STATE_DIM:
        raise ValueError("manifest state_dim mismatch")
    weights = manifest.get("critical_window_effective_weights")
    if weights is None:
        common = manifest.get("critical_window_effective_weight")
        weights = {
            "existing": common,
            "targeted_height_return": common,
        }
    if float(weights["existing"]) != float(
        args.expected_existing_critical_weight
    ):
        raise ValueError("existing critical-window weight mismatch")
    if float(weights["targeted_height_return"]) != float(
        args.expected_targeted_critical_weight
    ):
        raise ValueError("targeted critical-window weight mismatch")
    if manifest.get("openpi_delta_action_transform") is not False:
        raise ValueError("manifest action-transform mismatch")
    if set(manifest.get("visual_streams", {})) != set(IMAGE_FEATURES):
        raise ValueError("manifest visual-stream mismatch")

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
        if float(np.max(np.abs(actions))) > 1.0 + 1e-5:
            raise ValueError(f"sample {index}: action outside [-1,1]")
        for key, image in images.items():
            if image.shape[0] != 3 or float(image.std()) < 1e-3:
                raise ValueError(
                    f"sample {index}: invalid {key} shape/value"
                )
        summaries.append(
            {
                "index": index,
                "state_shape": list(state.shape),
                "clearance_state_value": float(state[-3]),
                "bed_xy_state_value": state[-2:].tolist(),
                "action_chunk_shape": list(actions.shape),
                "image_shapes": {
                    key: list(image.shape)
                    for key, image in images.items()
                },
            }
        )

    result = {
        "passed": True,
        "repo_id": args.repo_id,
        "root": str(root),
        "frames": len(dataset),
        "episodes": metadata.total_episodes,
        "fps": metadata.fps,
        "features": metadata.features,
        "critical_window_effective_weights": weights,
        "samples": summaries,
    }
    payload = json.dumps(result, indent=2, default=str)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
