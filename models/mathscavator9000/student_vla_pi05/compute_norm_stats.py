"""Compute OpenPI normalization stats with an explicit LeRobot repo override."""

from __future__ import annotations

import dataclasses
import os
import sys


def main() -> None:
    sys.path.insert(0, "scripts")
    import compute_norm_stats as cns
    import numpy as np
    import openpi.shared.normalize as normalize
    import openpi.training.config as _config
    import tqdm

    config = _config.get_config(os.environ["CONFIG_NAME"])
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, repo_id=os.environ["REPO_ID"]),
    )
    data_config = config.data.create(config.assets_dirs, config.model)
    loader, num_batches = cns.create_torch_dataloader(
        data_config,
        config.model.action_horizon,
        config.batch_size,
        config.model,
        config.num_workers,
    )
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    for batch in tqdm.tqdm(loader, total=num_batches, desc="norm stats"):
        for key, running in stats.items():
            running.update(np.asarray(batch[key]))
    output = config.assets_dirs / data_config.repo_id
    print("writing stats to", output, flush=True)
    normalize.save(output, {key: running.get_statistics() for key, running in stats.items()})


if __name__ == "__main__":
    main()
