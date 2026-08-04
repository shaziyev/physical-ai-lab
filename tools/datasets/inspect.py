"""Print a compact schema summary for a robomimic-style HDF5 dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--demo", default="", help="Demo name; defaults to the first numeric demo")
    args = parser.parse_args()

    with h5py.File(args.dataset, "r") as handle:
        data = handle["data"]
        names = sorted(data, key=lambda value: int(value.rsplit("_", 1)[1]))
        demo_name = args.demo or names[0]
        demo = data[demo_name]
        print(f"dataset: {args.dataset}")
        print(f"episodes: {len(names)}")
        print(f"selected: {demo_name} ({int(demo.attrs.get('num_samples', 0))} samples)")
        print("fields:")

        def show(name: str, item: h5py.Group | h5py.Dataset) -> None:
            if isinstance(item, h5py.Dataset):
                print(f"  {name}: shape={item.shape}, dtype={item.dtype}")

        demo.visititems(show)
        if "mask" in handle:
            print("masks:")
            for name, values in handle["mask"].items():
                print(f"  {name}: {len(values)} episodes")


if __name__ == "__main__":
    main()
