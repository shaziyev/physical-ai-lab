"""Validate the isolated high-clearance/return-stall DAgger source."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

EXPECTED_FOCUS = {
    ("left", "high_clearance"): 15,
    ("left", "return_stall"): 5,
    ("left", "height_xy_mixed"): 5,
    ("right", "high_clearance"): 15,
    ("right", "return_stall"): 10,
    ("right", "height_xy_mixed"): 0,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-demos", type=int, default=50)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    failures: list[str] = []
    sides: Counter[str] = Counter()
    focuses: Counter[tuple[str, str]] = Counter()
    reasons: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    cycle_success = 0
    spill_pass = 0
    collision_free = 0
    return_complete = 0
    residuals: list[np.ndarray] = []

    with h5py.File(args.input, "r") as handle:
        names = sorted(
            handle["data"],
            key=lambda value: int(value.split("_")[-1]),
        )
        if len(names) != int(args.expected_demos):
            failures.append(
                f"expected {args.expected_demos} demos, found {len(names)}"
            )
        train = {
            value.decode() if isinstance(value, bytes) else str(value)
            for value in handle["mask/train"][:]
        }
        valid = {
            value.decode() if isinstance(value, bytes) else str(value)
            for value in handle["mask/valid"][:]
        }
        if train & valid or train | valid != set(names):
            failures.append("train/valid masks do not partition all demos")

        for name in names:
            group = handle[f"data/{name}"]
            count = int(group.attrs.get("num_samples", -1))
            if count != 250:
                failures.append(f"{name}: expected 250 frames, got {count}")
                continue
            side = str(group.attrs.get("truck_side", ""))
            focus = str(group.attrs.get("recovery_focus", ""))
            reason = str(
                group.attrs.get("dagger_intervention_reason", "")
            )
            sides[side] += 1
            focuses[(side, focus)] += 1
            reasons[reason] += 1
            for key, shape in (
                ("estimated_clearance_m", (count,)),
                ("estimated_bed_error_xy_m", (count, 2)),
                ("truth_bed_error_xy_m", (count, 2)),
                ("height_boom_perturbation", (count,)),
                ("bed_centering_swing_perturbation", (count,)),
                ("return_stall_mask", (count,)),
                ("dagger_intervention", (count,)),
                ("actions", (count, 4)),
                ("actions_executed", (count, 4)),
            ):
                if key not in group or group[key].shape != shape:
                    failures.append(
                        f"{name}: {key} shape must be {shape}"
                    )
            if failures and failures[-1].startswith(f"{name}:"):
                continue

            boom = np.asarray(
                group["height_boom_perturbation"],
                np.float32,
            )
            swing = np.asarray(
                group["bed_centering_swing_perturbation"],
                np.float32,
            )
            stall = np.asarray(group["return_stall_mask"], np.uint8)
            if focus == "high_clearance":
                if not np.any(boom > 0.0) or np.any(stall):
                    failures.append(f"{name}: invalid high-clearance trace")
            elif focus == "height_xy_mixed":
                if (
                    not np.any(boom > 0.0)
                    or not np.any(np.abs(swing) > 0.0)
                    or np.any(stall)
                ):
                    failures.append(f"{name}: invalid mixed trace")
            elif focus == "return_stall":
                if int(np.sum(stall)) < 1 or np.any(boom > 0.0):
                    failures.append(f"{name}: invalid return-stall trace")
            else:
                failures.append(f"{name}: unknown focus {focus!r}")

            estimated = np.asarray(
                group["estimated_bed_error_xy_m"],
                np.float32,
            )
            truth = np.asarray(
                group["truth_bed_error_xy_m"],
                np.float32,
            )
            if not np.isfinite(estimated).all():
                failures.append(f"{name}: non-finite bed estimate")
            residuals.append(estimated - truth)

            metrics = json.loads(str(group.attrs["metrics"]))
            cycle_success += int(
                bool(metrics.get("cycle_success", False))
            )
            spill = metrics.get("spillage_ratio")
            spill_pass += int(
                spill is not None and float(spill) < 0.20
            )
            collision_free += int(
                int(metrics.get("collision_steps", -1)) == 0
            )
            return_complete += int(
                bool(metrics.get("return_completed", False))
            )
            source_counts[
                str(metrics.get("load_reference_source", ""))
            ] += 1

    if int(args.expected_demos) == 50:
        for key, expected in EXPECTED_FOCUS.items():
            if focuses[key] != expected:
                failures.append(
                    f"expected {expected} {key}, found {focuses[key]}"
                )
    expected_side = int(args.expected_demos) // 2
    if dict(sides) != {"left": expected_side, "right": expected_side}:
        failures.append(f"truck sides are not balanced: {dict(sides)}")
    for label, count in (
        ("cycle success", cycle_success),
        ("spill gate", spill_pass),
        ("collision free", collision_free),
        ("return complete", return_complete),
    ):
        if count != int(args.expected_demos):
            failures.append(
                f"only {count}/{args.expected_demos} pass {label}"
            )

    residual = (
        np.concatenate(residuals, axis=0)
        if residuals
        else np.zeros((0, 2), np.float32)
    )
    radial = np.linalg.norm(residual, axis=1)
    residual_metrics = {
        "radial_mean_m": (
            None if not len(radial) else float(np.mean(radial))
        ),
        "radial_p95_m": (
            None
            if not len(radial)
            else float(np.percentile(radial, 95))
        ),
        "radial_max_m": (
            None if not len(radial) else float(np.max(radial))
        ),
    }
    payload = {
        "path": str(args.input.resolve()),
        "num_demos": sum(sides.values()),
        "side_counts": dict(sides),
        "focus_counts": {
            f"{side}/{focus}": count
            for (side, focus), count in sorted(focuses.items())
        },
        "intervention_reasons": dict(reasons),
        "load_reference_sources": dict(source_counts),
        "cycle_success_count": cycle_success,
        "spill_below_20_percent_count": spill_pass,
        "collision_free_count": collision_free,
        "return_complete_count": return_complete,
        "estimator_residual": residual_metrics,
        "failures": failures,
        "passed": not failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    temporary.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, args.output)
    print(json.dumps(payload, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
