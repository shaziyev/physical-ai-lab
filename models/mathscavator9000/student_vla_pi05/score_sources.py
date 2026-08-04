"""Re-score every candidate training source under the carry-start spill rule.

Phase 3 selects episodes on the same contract the policy is graded on, so the
spill figure stored at collection time -- computed before the metric was
unified -- cannot be trusted for filtering. This recomputes it from the raw
bucket and delivery traces.
"""

from __future__ import annotations

import collections
import json
import os
from pathlib import Path

import h5py
import numpy as np

from data_pipeline.mathscavator9000.contracts.subtasks import infer_cycle_phases
from data_pipeline.mathscavator9000.teleop.teleop_quality import retention_metrics

ROOT = Path(__file__).resolve().parents[3]
SWING_INDEX = 0
BUCKET_INDEX = 3
SOURCES = {
    "clean400": "student_teacher1600_clean400_rgb320x192_lidar64x512.hdf5",
    "heightreturn200": "student_vla_pi05_heightreturn_dagger200_rgb320x192_lidar64x512.hdf5",
    "bedxy150": "student_vla_pi05_bedxy_dagger150_rgb320x192_lidar64x512.hdf5",
    "clearance100": "student_vla_pi05_clearance_dagger100_rgb320x192_lidar64x512.hdf5",
    "bed_center50": "student_vla_pi05_bed_center_dagger50_rgb320x192_lidar64x512.hdf5",
    "height_return50": "student_vla_pi05_height_return_dagger50_rgb320x192_lidar64x512.hdf5",
    "dagger30": "student_vla_pi05_dagger30_rgb320x192_lidar64x512.hdf5",
}


def score(path: Path) -> dict[str, object]:
    with h5py.File(path, "r") as handle:
        names = sorted(handle["data"], key=lambda v: int(v.split("_")[-1]))
        rows = []
        provenance: collections.Counter[str] = collections.Counter()
        has_21d = None
        for name in names:
            group = handle[f"data/{name}"]
            metrics = json.loads(str(group.attrs["metrics"]))
            bucket = np.asarray(group["bucket_mass_kg"], np.float64)
            delivered = np.asarray(group["delivered_mass_kg"], np.float64)
            teacher = np.asarray(group["teacher_obs"], np.float32)
            # Same path the grader uses: infer phases first, then read the
            # carry reference. Scoring sources on the label-free path instead
            # would filter training episodes on a different number than the
            # one the policy is later judged by. `load` is shape-validated
            # only, and `in_bed` is needed just to locate first delivery.
            phases, _ = infer_cycle_phases(
                np.zeros_like(bucket),
                (delivered > delivered[0] + 1.0e-6).astype(np.int64),
                bucket.astype(np.float32),
                teacher[:, SWING_INDEX],
                teacher[:, BUCKET_INDEX],
            )
            retention = retention_metrics(
                [
                    {
                        "phase": phase,
                        "bucket_mass_kg": float(a),
                        "delivered_mass_kg": float(b),
                    }
                    for phase, a, b in zip(phases, bucket, delivered)
                ]
            )
            source = str(group.attrs.get("merge_source_dataset", "-"))
            provenance[os.path.basename(source)[:52]] += 1
            if has_21d is None:
                has_21d = "estimated_clearance_m" in group
            rows.append(
                {
                    "demo": name,
                    "side": str(group.attrs.get("truck_side", "")),
                    "mode": str(group.attrs.get("collection_mode", "clean_teacher")),
                    "mass_kg": float(metrics["final_delivered_mass_kg"]),
                    "old_spill": float(metrics.get("spillage_ratio") or 1.0),
                    "new_spill": float(retention["spillage_ratio"]),
                    "carry_step": int(retention["carry_start_step"]),
                    "collisions": int(metrics.get("collision_steps", 0)),
                    "return_ok": bool(metrics.get("return_completed", True)),
                }
            )
    return {"rows": rows, "provenance": dict(provenance), "has_21d": bool(has_21d)}


def main() -> None:
    report: dict[str, object] = {}
    header = (
        f"{'source':<18}{'n':>5}{'old<20%':>9}{'new<20%':>9}"
        f"{'>=700kg':>9}{'STRICT':>8}{'oldspill':>10}{'newspill':>10}{'21D':>5}"
    )
    print(header)
    print("-" * len(header))
    for label, filename in SOURCES.items():
        path = (
            ROOT
            / "datasets"
            / "mathscavator9000"
            / "work"
            / "multimodal_perception"
            / filename
        )
        if not path.exists():
            print(f"{label:<18}{'missing':>5}")
            continue
        scored = score(path)
        rows = scored["rows"]
        old_ok = sum(1 for r in rows if r["old_spill"] < 0.2)
        new_ok = sum(1 for r in rows if r["new_spill"] < 0.2)
        mass_ok = sum(1 for r in rows if r["mass_kg"] >= 700)
        strict = sum(
            1
            for r in rows
            if r["mass_kg"] >= 700
            and r["new_spill"] < 0.2
            and r["return_ok"]
            and r["collisions"] == 0
        )
        print(
            f"{label:<18}{len(rows):>5}{old_ok:>9}{new_ok:>9}{mass_ok:>9}"
            f"{strict:>8}"
            f"{float(np.mean([r['old_spill'] for r in rows])):>10.3f}"
            f"{float(np.mean([r['new_spill'] for r in rows])):>10.3f}"
            f"{'yes' if scored['has_21d'] else 'no':>5}"
        )
        report[label] = {
            "path": str(path),
            "num_demos": len(rows),
            "old_spill_pass": old_ok,
            "new_spill_pass": new_ok,
            "mass_pass": mass_ok,
            "strict_pass": strict,
            "has_21d_channels": scored["has_21d"],
            "provenance": scored["provenance"],
            "episodes": rows,
        }
    out = (
        ROOT
        / "models"
        / "mathscavator9000"
        / "student_vla_pi05"
        / "eval"
        / "phase3_source_scoring.json"
    )
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
