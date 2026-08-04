"""Assemble 70 reused clean demos plus 30 new DAgger demos.

The old clean source has the exact production sensor, teacher, action, camera,
and geometry contracts.  It predates the explicit clearance dataset, so the
clearance channel is backfilled from the stored simulator bucket-low channel
only after the deployable FK+LiDAR estimator has passed its equivalence gate.
The provenance remains explicit in both root and episode metadata.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.mathscavator9000.student_vla_pi05.clearance_contracts import (
    COLLECTION_MODES,
    SOURCE_CONTRACT_VERSION,
    STATE_DIM,
)
from models.mathscavator9000.student_vla_pi05.contracts import (
    demo_sort_key,
)

MODE_CLEAN, MODE_DAGGER = COLLECTION_MODES
CLEARANCE_SCALE_M = 4.0
TEACHER_BUCKET_LOW_INDEX = 14
TEACHER_BUCKET_LOW_SCALE_M = 5.0
TEACHER_BUCKET_LOW_OFFSET_M = -4.0


def _json_attr(attrs: h5py.AttributeManager, key: str) -> object:
    value = attrs[key]
    if isinstance(value, bytes):
        value = value.decode()
    return json.loads(str(value))


def _balanced_names(
    data: h5py.Group,
    *,
    count_per_side: int,
) -> list[str]:
    selected: list[str] = []
    for side in ("left", "right"):
        names = [
            name
            for name in sorted(data.keys(), key=demo_sort_key)
            if str(data[name].attrs.get("truck_side", "")) == side
        ]
        if len(names) < count_per_side:
            raise ValueError(
                f"need {count_per_side} {side} demos, found {len(names)}"
            )
        indices = np.linspace(
            0,
            len(names) - 1,
            count_per_side,
            dtype=np.int64,
        )
        selected.extend(names[int(index)] for index in indices)
    return selected


def _select_valid(
    categories: dict[tuple[str, str], list[str]],
) -> set[str]:
    """Return a 10-demo holdout: 7 clean, 3 DAgger, 5 per side."""

    quotas = {
        (MODE_CLEAN, "left"): 4,
        (MODE_CLEAN, "right"): 3,
        (MODE_DAGGER, "left"): 1,
        (MODE_DAGGER, "right"): 2,
    }
    valid: set[str] = set()
    for category, quota in quotas.items():
        names = categories[category]
        if len(names) < quota:
            raise ValueError(
                f"holdout category {category} needs {quota}, "
                f"found {len(names)}"
            )
        indices = np.linspace(
            0,
            len(names) - 1,
            quota,
            dtype=np.int64,
        )
        valid.update(names[int(index)] for index in indices)
    if len(valid) != 10:
        raise RuntimeError(f"expected 10 validation demos, got {len(valid)}")
    return valid


def assemble(args: argparse.Namespace) -> None:
    clean_path = args.clean.resolve()
    dagger_path = args.dagger.resolve()
    output = args.output.resolve()
    temporary = output.with_name(output.name + ".partial")
    if output.exists() or temporary.exists():
        raise FileExistsError(
            f"output or partial already exists: {output}, {temporary}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)

    with (
        h5py.File(clean_path, "r") as clean,
        h5py.File(dagger_path, "r") as dagger,
    ):
        clean_data = clean["data"]
        dagger_data = dagger["data"]
        if _json_attr(clean_data.attrs, "sensor_contract") != _json_attr(
            dagger_data.attrs,
            "sensor_contract",
        ):
            raise ValueError("clean and DAgger sensor contracts differ")
        if _json_attr(
            clean_data.attrs,
            "geometry_randomization",
        ) != _json_attr(dagger_data.attrs, "geometry_randomization"):
            raise ValueError("clean and DAgger geometry contracts differ")
        if (
            clean_data.attrs["teacher_checkpoint_sha256"]
            != dagger_data.attrs["teacher_checkpoint_sha256"]
        ):
            raise ValueError("clean and DAgger teacher checkpoints differ")

        clean_names = _balanced_names(clean_data, count_per_side=35)
        dagger_names = _balanced_names(dagger_data, count_per_side=15)
        categories: dict[tuple[str, str], list[str]] = {
            (mode, side): []
            for mode in COLLECTION_MODES
            for side in ("left", "right")
        }

        try:
            with h5py.File(temporary, "w") as target:
                target_data = target.create_group("data")
                target_mask = target.create_group("mask")
                for key, value in dagger_data.attrs.items():
                    target_data.attrs[key] = value
                target_data.attrs["dataset_mix"] = json.dumps(
                    {MODE_CLEAN: 70, MODE_DAGGER: 30},
                    sort_keys=True,
                )
                target_data.attrs["production_mix"] = True
                target_data.attrs["reused_clean_source"] = str(clean_path)
                target_data.attrs["new_dagger_source"] = str(dagger_path)
                target_data.attrs["clearance_backfill"] = json.dumps(
                    {
                        "clean_episodes": (
                            "stored simulator bucket-low minus calibrated "
                            "4 m rim after FK+LiDAR equivalence gate"
                        ),
                        "dagger_episodes": "online deployable FK+LiDAR estimator",
                        "privileged_runtime_input": False,
                    },
                    sort_keys=True,
                )
                target_data.attrs["clearance_vla_contract"] = json.dumps(
                    {
                        "version": SOURCE_CONTRACT_VERSION,
                        "state_dim": STATE_DIM,
                        "base_proprio_dim": 18,
                        "feature_name": (
                            "estimated_bucket_low_clearance_above_"
                            "bed_rim_div_4m"
                        ),
                        "feature_scale_m": CLEARANCE_SCALE_M,
                        "estimator": (
                            "articulation FK plus cab-LiDAR dominant ground "
                            "plane plus calibrated truck-rim height"
                        ),
                        "privileged_clearance_input": False,
                    },
                    sort_keys=True,
                )

                total_steps = 0
                target_index = 0
                for source, names, mode in (
                    (clean_data, clean_names, MODE_CLEAN),
                    (dagger_data, dagger_names, MODE_DAGGER),
                ):
                    for source_name in names:
                        target_name = f"demo_{target_index}"
                        source.file.copy(
                            source[source_name],
                            target_data,
                            name=target_name,
                        )
                        group = target_data[target_name]
                        side = str(group.attrs["truck_side"])
                        group.attrs["collection_mode"] = mode
                        if mode == MODE_CLEAN:
                            truth = (
                                np.asarray(
                                    group["teacher_obs"][
                                        :,
                                        TEACHER_BUCKET_LOW_INDEX,
                                    ],
                                    dtype=np.float32,
                                )
                                * TEACHER_BUCKET_LOW_SCALE_M
                                + TEACHER_BUCKET_LOW_OFFSET_M
                            )
                            steps = len(truth)
                            group.create_dataset(
                                "estimated_clearance_m",
                                data=truth.astype(np.float32),
                            )
                            group.create_dataset(
                                "clearance_ground_confidence",
                                data=np.full(steps, 0.795, np.float32),
                            )
                            group.create_dataset(
                                "dagger_intervention",
                                data=np.zeros(steps, np.uint8),
                            )
                            group.create_dataset(
                                "student_teacher_linf",
                                data=np.zeros(steps, np.float32),
                            )
                            group.attrs["clearance_feature_provenance"] = (
                                "estimator-equivalent simulator backfill"
                            )
                            group.attrs["merge_source_dataset"] = str(
                                clean_path
                            )
                            group.attrs["merge_source_demo"] = source_name
                        else:
                            group.attrs["clearance_feature_provenance"] = (
                                "online deployable FK+LiDAR estimator"
                            )
                            group.attrs["merge_source_dataset"] = str(
                                dagger_path
                            )
                            group.attrs["merge_source_demo"] = source_name
                        categories[(mode, side)].append(target_name)
                        total_steps += int(group.attrs["num_samples"])
                        target_index += 1
                        print(
                            f"[assemble] {target_index:03d}/100 "
                            f"{mode} {side} {source_name}",
                            flush=True,
                        )

                if target_index != 100:
                    raise RuntimeError(
                        f"expected 100 demos, assembled {target_index}"
                    )
                valid = _select_valid(categories)
                all_names = sorted(target_data.keys(), key=demo_sort_key)
                train = [name for name in all_names if name not in valid]
                string_dtype = h5py.string_dtype(encoding="utf-8")
                target_mask.create_dataset(
                    "train",
                    data=np.asarray(train, dtype=object),
                    dtype=string_dtype,
                )
                target_mask.create_dataset(
                    "valid",
                    data=np.asarray(
                        [name for name in all_names if name in valid],
                        dtype=object,
                    ),
                    dtype=string_dtype,
                )
                target_data.attrs["num_demos"] = 100
                target_data.attrs["total"] = total_steps
                target.flush()
            temporary.replace(output)
        except BaseException:
            if temporary.exists():
                print(
                    f"[assemble] retained incomplete output for inspection: "
                    f"{temporary}",
                    file=sys.stderr,
                )
            raise

    print(f"[assemble] published {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--dagger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    assemble(parser.parse_args())


if __name__ == "__main__":
    main()
