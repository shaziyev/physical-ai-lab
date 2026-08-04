"""Re-split the Phase 3 union into proportional, side-balanced masks.

The assembly's equal-per-block hold-out gave every block the same number of
validation episodes, which put 18% clean in validation against a 75% clean
population. Validation loss computed on that split tracks recovery behaviour
rather than the training distribution.

This allocates proportionally with a floor, so validation still contains every
recovery behaviour -- the whole point of holding out rare blocks -- without
letting them dominate the loss. Only the two mask datasets are rewritten; the
episode data is untouched.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import h5py
import numpy as np


def block_of(group: h5py.Group) -> str:
    if str(group.attrs.get("collection_mode", "")) == "clean_teacher":
        return "clean"
    return "recovery_" + str(group.attrs.get("recovery_focus", "general"))


def allocate(sizes: dict[str, int], total: int, floor: int = 1) -> dict[str, int]:
    """Largest-remainder allocation with a per-block floor."""

    population = sum(sizes.values())
    exact = {k: max(floor, round(total * v / population)) for k, v in sizes.items()}
    # Trim or grow the largest block until the total matches exactly.
    order = sorted(sizes, key=lambda k: -sizes[k])
    while sum(exact.values()) > total:
        for key in order:
            if exact[key] > floor:
                exact[key] -= 1
                break
        else:
            break
    while sum(exact.values()) < total:
        exact[order[0]] += 1
    return exact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--valid-episodes", type=int, default=25)
    parser.add_argument("--seed", type=int, default=17500)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    with h5py.File(args.dataset, "r+") as handle:
        data = handle["data"]
        members: dict[str, dict[str, list[str]]] = collections.defaultdict(
            lambda: collections.defaultdict(list)
        )
        for name in data:
            group = data[name]
            members[block_of(group)][str(group.attrs.get("truck_side", ""))].append(
                name
            )

        sizes = {
            block: sum(len(v) for v in sides.values())
            for block, sides in members.items()
        }
        quota = allocate(sizes, int(args.valid_episodes))

        valid: list[str] = []
        for block, want in sorted(quota.items()):
            sides = members[block]
            # Alternate sides so an odd quota does not always favour one.
            keys = sorted(sides)
            picked: list[str] = []
            for index in range(want):
                side = keys[index % len(keys)]
                pool = [n for n in sides[side] if n not in set(picked)]
                if not pool:
                    pool = [
                        n
                        for other in keys
                        for n in sides[other]
                        if n not in set(picked)
                    ]
                    if not pool:
                        break
                picked.append(str(rng.choice(sorted(pool))))
            valid.extend(picked)

        valid_set = set(valid)
        train = sorted(n for n in data if n not in valid_set)

        del handle["mask/train"]
        del handle["mask/valid"]
        encoding = h5py.string_dtype("utf-8")
        handle["mask"].create_dataset(
            "train", data=np.asarray(train, dtype=object), dtype=encoding
        )
        handle["mask"].create_dataset(
            "valid", data=np.asarray(sorted(valid_set), dtype=object), dtype=encoding
        )

        def describe(names: list[str]) -> dict[str, object]:
            return {
                "episodes": len(names),
                "frames": sum(int(data[n].attrs["num_samples"]) for n in names),
                "blocks": dict(
                    collections.Counter(block_of(data[n]) for n in names)
                ),
                "sides": dict(
                    collections.Counter(
                        str(data[n].attrs.get("truck_side", "")) for n in names
                    )
                ),
            }

        report = {
            "dataset": str(args.dataset),
            "population_blocks": sizes,
            "valid_quota": quota,
            "train": describe(train),
            "valid": describe(sorted(valid_set)),
            "valid_demos": sorted(valid_set),
            "seed": int(args.seed),
        }
        handle["data"].attrs["phase3_split"] = json.dumps(
            {"train": len(train), "valid": len(valid_set), "quota": quota}
        )

    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("valid_quota", "train", "valid")}, indent=2))


if __name__ == "__main__":
    main()
