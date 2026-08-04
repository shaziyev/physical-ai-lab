"""Paired comparison of action-selection configs on one checkpoint.

Every config replays the same seeded scene sequence, so episode ``i`` is the
same truck pose, side, and ramp elevation in all of them. That makes this a
paired design: differences are read per scene rather than between independent
samples, which is what makes 20 episodes informative about the continuous
metrics even though it is far too few to rank binary success rates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

CONTINUOUS = (
    ("mean_clearance", "bucket clearance above rim (m)", -1),
    ("mean_dump_z", "release height (m)", -1),
    ("spillage_ratio", "carry spill ratio", -1),
    ("final_delivered_mass_kg", "delivered (kg)", +1),
    ("return_swing_progress", "return progress", +1),
    ("collision_steps", "collision steps", -1),
    ("boom_joint_jerk_rms_rad_s3", "boom jerk RMS", -1),
)
BINARY = (
    ("mass_success", "delivered >= 700 kg"),
    ("spillage_success", "spill < 20%"),
    ("return_completed", "return complete"),
    ("cycle_success", "full cycle"),
)


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return ((centre - margin) / denominator, (centre + margin) / denominator)


def signed_rank_p(deltas: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank p, normal approximation with ties."""

    values = [d for d in deltas if abs(d) > 1.0e-12]
    n = len(values)
    if n < 6:
        return float("nan")
    order = sorted(range(n), key=lambda i: abs(values[i]))
    ranks = [0.0] * n
    index = 0
    while index < n:
        stop = index
        while (
            stop + 1 < n
            and abs(abs(values[order[stop + 1]]) - abs(values[order[index]])) < 1.0e-12
        ):
            stop += 1
        shared = (index + stop) / 2.0 + 1.0
        for position in range(index, stop + 1):
            ranks[order[position]] = shared
        index = stop + 1
    positive = sum(rank for rank, value in zip(ranks, values) if value > 0)
    mean = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sigma <= 0.0:
        return float("nan")
    z = (positive - mean) / sigma
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar on discordant pairs."""

    n = only_a + only_b
    if n == 0:
        return float("nan")
    tail = sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1))
    return min(1.0, 2.0 * tail / (2.0**n))


def value(episode: dict[str, Any], key: str) -> float | None:
    raw = episode.get(key)
    return None if raw is None else float(raw)


def load(path: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return report, {
        int(episode["episode_index"]): episode for episode in report["episodes"]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    base_report, base = load(args.baseline)
    print(f"baseline : {args.baseline.name}")
    print(f"           {json.dumps(base_report.get('action_selection', {}))}")
    summary: dict[str, Any] = {"baseline": str(args.baseline), "candidates": []}

    for candidate_path in args.candidate:
        cand_report, cand = load(candidate_path)
        shared = sorted(set(base) & set(cand))
        print()
        print("=" * 78)
        print(f"candidate: {candidate_path.name}   ({len(shared)} paired scenes)")
        print(f"           {json.dumps(cand_report.get('action_selection', {}))}")
        print("-" * 78)
        entry: dict[str, Any] = {
            "path": str(candidate_path),
            "action_selection": cand_report.get("action_selection"),
            "paired_episodes": len(shared),
            "continuous": {},
            "binary": {},
        }

        print(
            f"{'metric':<28}{'baseline':>11}{'candidate':>11}"
            f"{'delta':>11}{'better':>8}{'p':>9}"
        )
        for key, label, direction in CONTINUOUS:
            pairs = [
                (value(base[i], key), value(cand[i], key))
                for i in shared
                if value(base[i], key) is not None
                and value(cand[i], key) is not None
            ]
            if not pairs:
                continue
            base_mean = sum(a for a, _ in pairs) / len(pairs)
            cand_mean = sum(b for _, b in pairs) / len(pairs)
            deltas = [b - a for a, b in pairs]
            improved = sum(
                1 for d in deltas if d * direction > 0
            )
            p = signed_rank_p(deltas)
            print(
                f"{label:<28}{base_mean:>11.3f}{cand_mean:>11.3f}"
                f"{cand_mean - base_mean:>+11.3f}"
                f"{improved:>5}/{len(pairs):<3}"
                f"{p:>9.3f}" if p == p else
                f"{label:<28}{base_mean:>11.3f}{cand_mean:>11.3f}"
                f"{cand_mean - base_mean:>+11.3f}"
                f"{improved:>5}/{len(pairs):<3}{'  n/a':>9}"
            )
            entry["continuous"][key] = {
                "baseline_mean": base_mean,
                "candidate_mean": cand_mean,
                "delta": cand_mean - base_mean,
                "improved_scenes": improved,
                "paired": len(pairs),
                "signed_rank_p": None if p != p else p,
            }

        print()
        print(
            f"{'outcome':<28}{'baseline':>11}{'candidate':>11}"
            f"{'  base 95% CI':>16}{'  cand 95% CI':>16}{'McNemar':>9}"
        )
        for key, label in BINARY:
            pairs = [
                (bool(base[i].get(key)), bool(cand[i].get(key))) for i in shared
            ]
            base_hits = sum(1 for a, _ in pairs if a)
            cand_hits = sum(1 for _, b in pairs if b)
            only_a = sum(1 for a, b in pairs if a and not b)
            only_b = sum(1 for a, b in pairs if b and not a)
            p = mcnemar_p(only_a, only_b)
            base_lo, base_hi = wilson(base_hits, len(pairs))
            cand_lo, cand_hi = wilson(cand_hits, len(pairs))
            print(
                f"{label:<28}{base_hits:>6}/{len(pairs):<4}"
                f"{cand_hits:>6}/{len(pairs):<4}"
                f"  [{base_lo:.2f}, {base_hi:.2f}]  [{cand_lo:.2f}, {cand_hi:.2f}]"
                + (f"{p:>9.3f}" if p == p else f"{'  n/a':>9}")
            )
            entry["binary"][key] = {
                "baseline": base_hits,
                "candidate": cand_hits,
                "total": len(pairs),
                "baseline_wilson95": [base_lo, base_hi],
                "candidate_wilson95": [cand_lo, cand_hi],
                "discordant_baseline_only": only_a,
                "discordant_candidate_only": only_b,
                "mcnemar_p": None if p != p else p,
            }
        summary["candidates"].append(entry)

    if args.output is not None:
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
