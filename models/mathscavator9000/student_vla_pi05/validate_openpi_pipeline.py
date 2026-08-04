"""Load one excavator batch through OpenPI's complete input transform stack."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
from openpi.training import config as _config
from openpi.training import data_loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="pi05_student_excavator_phase3_lora")
    parser.add_argument("--repo-id", default="local/student_excavator_pi05_phase3_union525")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--use-norm-stats", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = _config.get_config(args.config)
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, repo_id=args.repo_id),
        batch_size=args.batch_size,
        num_workers=0,
    )
    loader = data_loader.create_data_loader(
        config,
        shuffle=False,
        num_batches=1,
        skip_norm_stats=not args.use_norm_stats,
    )
    observation, actions = next(iter(loader))
    expected_keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    for key in expected_keys:
        mask = np.asarray(observation.image_masks[key])
        if not np.all(mask):
            raise ValueError(f"{key} is unexpectedly masked: {mask}")
        image = np.asarray(observation.images[key])
        if float(image.std()) < 1e-3:
            raise ValueError(f"{key} is constant after OpenPI transforms")
    result = {
        "config": args.config,
        "repo_id": args.repo_id,
        "batch_size": args.batch_size,
        "normalized": args.use_norm_stats,
        "state_shape": list(np.asarray(observation.state).shape),
        "action_shape": list(np.asarray(actions).shape),
        "image_shapes": {
            key: list(np.asarray(value).shape) for key, value in observation.images.items()
        },
        "image_masks": {
            key: np.asarray(value).tolist() for key, value in observation.image_masks.items()
        },
        "prompt_token_shape": list(np.asarray(observation.tokenized_prompt).shape),
        "actions_finite": bool(np.isfinite(np.asarray(actions)).all()),
        "action_abs_max_after_padding": float(np.abs(np.asarray(actions)).max()),
    }
    payload = json.dumps({"passed": True, **result}, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
