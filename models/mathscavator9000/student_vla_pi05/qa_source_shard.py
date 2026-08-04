"""Run the dependency-light VLA source-shard gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.mathscavator9000.student_vla_pi05.contracts import inspect_source

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = (
    PROJECT_ROOT
    / "datasets/mathscavator9000/work/multimodal_perception/student_clean01_rgb320x192_lidar64x512.hdf5"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-image-samples", action="store_true")
    args = parser.parse_args()

    report = inspect_source(args.dataset, sample_images=not args.no_image_samples)
    payload = json.dumps(report, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
