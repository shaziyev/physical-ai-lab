"""Export accepted excavator teleop captures as Isaac Lab Mimic source data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_pipeline.mathscavator9000.dataset_paths import RAW_TELEOP_ROOT, WORK_PRIVILEGED_STATE_ROOT
from data_pipeline.mathscavator9000.mimic.isaac_mimic_source import (
    accepted_reference_paths,
    build_source_episode,
    write_mimic_source_hdf5,
)

DEFAULT_TELEOP_ROOT = RAW_TELEOP_ROOT
DEFAULT_OUTPUT = WORK_PRIVILEGED_STATE_ROOT / "excavator_mimic_source.hdf5"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export accepted teleop episodes for Isaac Lab Mimic.")
    parser.add_argument("--teleop_root", type=str, default=str(DEFAULT_TELEOP_ROOT))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    references = accepted_reference_paths(args.teleop_root)
    if not references:
        raise FileNotFoundError(f"No accepted teleop references under {args.teleop_root}")

    episodes = []
    skipped: list[tuple[Path, str]] = []
    for reference in references:
        try:
            episodes.append(build_source_episode(reference))
        except ValueError as exc:
            skipped.append((reference, str(exc)))
    if not episodes:
        raise RuntimeError("No accepted episode has valid monotonic dig/carry/dump/return annotations")

    output = write_mimic_source_hdf5(args.output, episodes)
    print(
        f"[isaac-mimic-export] accepted={len(references)} exported={len(episodes)} "
        f"skipped={len(skipped)} -> {output}",
        flush=True,
    )
    for reference, reason in skipped:
        print(f"[isaac-mimic-export] SKIP {reference}: {reason}", flush=True)


if __name__ == "__main__":
    main()
