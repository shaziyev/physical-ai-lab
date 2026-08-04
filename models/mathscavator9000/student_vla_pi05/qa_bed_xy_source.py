"""QA a bed-centering DAgger or assembled 21-D VLA HDF5 source."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-demos", type=int, required=True)
    parser.add_argument("--expected-bed-recoveries", type=int, required=True)
    parser.add_argument("--critical-start-step", type=int, default=80)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    failures: list[str] = []
    sides: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    focuses: Counter[str] = Counter()
    residuals: list[np.ndarray] = []
    critical_residuals: list[np.ndarray] = []
    cycle_success = 0
    spill_pass = 0
    bed_cycle_success = 0
    bed_spill_pass = 0
    bed_perturbation_episodes = 0
    with h5py.File(args.input, "r") as handle:
        data = handle["data"]
        names = sorted(
            data,
            key=lambda value: int(value.split("_")[-1]),
        )
        if len(names) != args.expected_demos:
            failures.append(
                f"expected {args.expected_demos} demos, found {len(names)}"
            )
        for name in names:
            group = data[name]
            count = int(group.attrs.get("num_samples", -1))
            if count != 250:
                failures.append(f"{name}: expected 250 frames, got {count}")
                continue
            side = str(group.attrs.get("truck_side", ""))
            mode = str(group.attrs.get("collection_mode", ""))
            focus = str(group.attrs.get("recovery_focus", "general"))
            sides[side] += 1
            modes[mode] += 1
            focuses[focus] += 1
            for key, shape in (
                ("estimated_bed_error_xy_m", (count, 2)),
                ("truth_bed_error_xy_m", (count, 2)),
                ("estimated_clearance_m", (count,)),
                ("actions", (count, 4)),
                ("bed_centering_swing_perturbation", (count,)),
            ):
                if key not in group or group[key].shape != shape:
                    failures.append(
                        f"{name}: {key} shape must be {shape}"
                    )
            if failures and failures[-1].startswith(f"{name}:"):
                continue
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
            residual = estimated - truth
            residuals.append(residual)
            critical_residuals.append(
                residual[min(args.critical_start_step, count - 1) :]
            )
            metrics = json.loads(str(group.attrs["metrics"]))
            cycle_success += int(bool(metrics.get("cycle_success", False)))
            spill = metrics.get("spillage_ratio")
            spill_pass += int(
                spill is not None and float(spill) < 0.20
            )
            if focus == "bed_centering":
                bed_cycle_success += int(
                    bool(metrics.get("cycle_success", False))
                )
                bed_spill_pass += int(
                    spill is not None and float(spill) < 0.20
                )
                perturbation = np.asarray(
                    group["bed_centering_swing_perturbation"],
                    np.float32,
                )
                bed_perturbation_episodes += int(
                    bool(np.any(np.abs(perturbation) > 0.0))
                )
    if focuses["bed_centering"] != args.expected_bed_recoveries:
        failures.append(
            "expected "
            f"{args.expected_bed_recoveries} bed-centering recoveries, "
            f"found {focuses['bed_centering']}"
        )
    expected_per_side = args.expected_demos // 2
    if (
        args.expected_demos % 2 == 0
        and dict(sides)
        != {"left": expected_per_side, "right": expected_per_side}
    ):
        failures.append(
            f"expected balanced truck sides, found {dict(sides)}"
        )
    if bed_cycle_success != args.expected_bed_recoveries:
        failures.append(
            f"only {bed_cycle_success}/{args.expected_bed_recoveries} "
            "bed-centering episodes pass cycle success"
        )
    if bed_spill_pass != args.expected_bed_recoveries:
        failures.append(
            f"only {bed_spill_pass}/{args.expected_bed_recoveries} "
            "bed-centering episodes pass the 20% spill gate"
        )
    if bed_perturbation_episodes != args.expected_bed_recoveries:
        failures.append(
            f"only {bed_perturbation_episodes}/"
            f"{args.expected_bed_recoveries} bed-centering episodes "
            "contain the requested perturbation"
        )
    all_residual = np.concatenate(residuals) if residuals else np.zeros((0, 2))
    critical = (
        np.concatenate(critical_residuals)
        if critical_residuals
        else np.zeros((0, 2))
    )

    def metrics(values: np.ndarray) -> dict[str, float | None]:
        if len(values) == 0:
            return {
                "radial_mean_m": None,
                "radial_p95_m": None,
                "radial_max_m": None,
            }
        radial = np.linalg.norm(values, axis=1)
        return {
            "radial_mean_m": float(np.mean(radial)),
            "radial_p95_m": float(np.percentile(radial, 95)),
            "radial_max_m": float(np.max(radial)),
        }

    payload = {
        "path": str(args.input.resolve()),
        "expected_demos": args.expected_demos,
        "num_demos": sum(sides.values()),
        "side_counts": dict(sides),
        "mode_counts": dict(modes),
        "recovery_focus_counts": dict(focuses),
        "cycle_success_count": cycle_success,
        "spill_below_20_percent_count": spill_pass,
        "bed_cycle_success_count": bed_cycle_success,
        "bed_spill_below_20_percent_count": bed_spill_pass,
        "bed_perturbation_episode_count": bed_perturbation_episodes,
        "estimator_residual_all": metrics(all_residual),
        "estimator_residual_critical": metrics(critical),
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
