"""Assemble the Phase 3 union: every strict-passing episode that exists.

Each earlier generation reused the same 70 clean demonstrations out of the 400
that were collected, so 330 clean episodes have never reached a training run.
They were skipped because they predate the 19-D clearance and 21-D bed-X/Y
channels, not because of anything wrong with them -- they carry the full
three-camera RGB, LiDAR, depth, and proprioception the estimators need, so the
missing channels can be derived offline.

Clean episodes get:
  * ``estimated_clearance_m`` backfilled from the stored simulator bucket-low
    signal, which an online equivalence test matched to under a micrometre;
  * bed-X/Y from the calibrated deployable estimator plus the causal tracker;
  * zeroed DAgger and perturbation channels, so every episode has one schema.

Recovery episodes are copied unchanged -- they already carry all 21-D channels.

Episode selection uses the unified carry-start spill contract, recomputed from
the raw traces rather than trusting the figure stored at collection time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from data_pipeline.mathscavator9000.contracts.subtasks import infer_cycle_phases
from data_pipeline.mathscavator9000.teleop.teleop_quality import retention_metrics
from models.mathscavator9000.student_vla_pi05.assemble_bed_xy_dataset import _estimate_group
from models.mathscavator9000.student_vla_pi05.bed_xy_estimator import load_estimator

TEACHER_BUCKET_LOW_INDEX = 14
TEACHER_BUCKET_LOW_SCALE_M = 5.0
TEACHER_BUCKET_LOW_OFFSET_M = -4.0
GROUND_CONFIDENCE = 0.795
SWING_INDEX = 0
BUCKET_INDEX = 3
MODE_CLEAN = "clean_teacher"
MODE_RECOVERY = "dagger_recovery"


def strict_pass(group: h5py.Group) -> tuple[bool, float]:
    """Grade one episode on the same contract the policy is graded on."""

    metrics = json.loads(str(group.attrs["metrics"]))
    bucket = np.asarray(group["bucket_mass_kg"], np.float64)
    delivered = np.asarray(group["delivered_mass_kg"], np.float64)
    teacher = np.asarray(group["teacher_obs"], np.float32)
    phases, _ = infer_cycle_phases(
        np.zeros_like(bucket),
        (delivered > delivered[0] + 1.0e-6).astype(np.int64),
        bucket.astype(np.float32),
        teacher[:, SWING_INDEX],
        teacher[:, BUCKET_INDEX],
    )
    retention = retention_metrics(
        [
            {"phase": p, "bucket_mass_kg": float(a), "delivered_mass_kg": float(b)}
            for p, a, b in zip(phases, bucket, delivered)
        ]
    )
    spill = float(retention["spillage_ratio"])
    ok = (
        float(metrics["final_delivered_mass_kg"]) >= 700.0
        and spill < 0.20
        and bool(metrics.get("return_completed", True))
        and int(metrics.get("collision_steps", 0)) == 0
    )
    return ok, spill


def backfill_clean(group: h5py.Group) -> None:
    """Give a clean demo the channels the recovery demos already carry."""

    steps = int(group.attrs["num_samples"])
    clearance = (
        np.asarray(group["teacher_obs"][:, TEACHER_BUCKET_LOW_INDEX], np.float32)
        * TEACHER_BUCKET_LOW_SCALE_M
        + TEACHER_BUCKET_LOW_OFFSET_M
    )
    group.create_dataset("estimated_clearance_m", data=clearance.astype(np.float32))
    group.create_dataset(
        "clearance_ground_confidence",
        data=np.full(steps, GROUND_CONFIDENCE, np.float32),
    )
    for key in (
        "dagger_intervention",
        "return_stall_mask",
    ):
        group.create_dataset(key, data=np.zeros(steps, np.uint8))
    for key in (
        "student_teacher_linf",
        "height_boom_perturbation",
    ):
        group.create_dataset(key, data=np.zeros(steps, np.float32))
    group.attrs["collection_mode"] = MODE_CLEAN
    group.attrs["recovery_focus"] = "none"
    group.attrs["clearance_feature_provenance"] = (
        "estimator-equivalent simulator backfill"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, required=True)
    parser.add_argument("--estimator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--valid-episodes", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17500)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    device = torch.device(args.device)
    model, estimator_metadata = load_estimator(args.estimator, device=device)
    rng = np.random.default_rng(args.seed)
    rejected: list[dict[str, object]] = []
    blocks: dict[str, list[str]] = {}
    index = 0

    with (
        h5py.File(args.clean, "r") as clean,
        h5py.File(args.recovery, "r") as recovery,
        h5py.File(args.output, "w") as target,
    ):
        data = target.create_group("data")

        clean_names = sorted(clean["data"], key=lambda v: int(v.split("_")[-1]))
        for name in clean_names:
            source = clean[f"data/{name}"]
            ok, spill = strict_pass(source)
            if not ok:
                rejected.append(
                    {"source": "clean400", "demo": name, "spill": spill}
                )
                continue
            target_name = f"demo_{index}"
            clean.copy(source, data, name=target_name)
            group = data[target_name]
            backfill_clean(group)
            _estimate_group(
                model,
                group,
                device=device,
                batch_size=int(args.batch_size),
            )
            group.attrs["phase3_source"] = "clean400"
            group.attrs["phase3_source_demo"] = name
            group.attrs["phase3_carry_spill"] = float(spill)
            blocks.setdefault("clean", []).append(target_name)
            index += 1
            if index % 25 == 0:
                print(f"[phase3] {index} episodes written", flush=True)

        recovery_names = sorted(
            recovery["data"], key=lambda v: int(v.split("_")[-1])
        )
        for name in recovery_names:
            source = recovery[f"data/{name}"]
            if str(source.attrs.get("collection_mode", "")) != MODE_RECOVERY:
                # Its clean demos are the same 70 already taken from clean400.
                continue
            ok, spill = strict_pass(source)
            if not ok:
                rejected.append(
                    {"source": "recovery", "demo": name, "spill": spill}
                )
                continue
            target_name = f"demo_{index}"
            recovery.copy(source, data, name=target_name)
            group = data[target_name]
            group.attrs["phase3_source"] = "heightreturn200"
            group.attrs["phase3_source_demo"] = name
            group.attrs["phase3_carry_spill"] = float(spill)
            focus = str(source.attrs.get("recovery_focus", "general"))
            blocks.setdefault(f"recovery_{focus}", []).append(target_name)
            index += 1
            if index % 25 == 0:
                print(f"[phase3] {index} episodes written", flush=True)

        # Hold out episodes from every block and both sides, so validation
        # loss covers each behaviour rather than only the majority clean case.
        valid: list[str] = []
        per_block = max(1, int(args.valid_episodes) // max(len(blocks), 1))
        for block, members in sorted(blocks.items()):
            by_side: dict[str, list[str]] = {}
            for member in members:
                by_side.setdefault(
                    str(data[member].attrs.get("truck_side", "")), []
                ).append(member)
            for side_members in by_side.values():
                take = max(1, per_block // 2)
                picks = rng.choice(
                    side_members,
                    size=min(take, len(side_members)),
                    replace=False,
                )
                valid.extend(str(p) for p in picks)
        valid = sorted(set(valid))[: int(args.valid_episodes)]
        train = [name for name in data if name not in set(valid)]

        mask = target.create_group("mask")
        encoding = h5py.string_dtype("utf-8")
        mask.create_dataset("train", data=np.asarray(sorted(train), dtype=object), dtype=encoding)
        mask.create_dataset("valid", data=np.asarray(sorted(valid), dtype=object), dtype=encoding)

        sides = {
            side: sum(
                1
                for name in data
                if str(data[name].attrs.get("truck_side", "")) == side
            )
            for side in ("left", "right")
        }
        data.attrs["num_demos"] = index
        data.attrs["total"] = sum(
            int(data[name].attrs["num_samples"]) for name in data
        )
        data.attrs["phase3_contract"] = json.dumps(
            {
                "state_dim": 21,
                "selection": "mass>=700kg, carry_spill<20%, return complete, zero collisions",
                "spill_definition": "1 - retained / bucket load at carry start",
                "clean_source": str(args.clean),
                "recovery_source": str(args.recovery),
                "bed_xy_estimator": str(args.estimator),
                "bed_xy_estimator_metadata": estimator_metadata,
                "blocks": {k: len(v) for k, v in sorted(blocks.items())},
                "truck_sides": sides,
            }
        )

        report = {
            "output": str(args.output),
            "num_demos": index,
            "train": len(train),
            "valid": len(valid),
            "valid_demos": sorted(valid),
            "blocks": {k: len(v) for k, v in sorted(blocks.items())},
            "truck_sides": sides,
            "total_frames": int(data.attrs["total"]),
            "rejected": rejected,
        }

    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rejected"}, indent=2))
    print(f"rejected {len(rejected)} episodes; wrote {args.report}")


if __name__ == "__main__":
    main()
