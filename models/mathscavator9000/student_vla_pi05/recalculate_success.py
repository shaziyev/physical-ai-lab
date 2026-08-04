"""Recalculate recorded evaluation success without rerunning simulation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

SPILLAGE_RATIO_EPS = 1.0e-12


def _side_summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "num_episodes": len(episodes),
        "task_success_rate": (
            sum(bool(item["revised_task_success"]) for item in episodes)
            / len(episodes)
        ),
        "return_completion_rate": (
            sum(bool(item["return_completed"]) for item in episodes)
            / len(episodes)
        ),
        "collision_free_rate": (
            sum(int(item["collision_steps"]) == 0 for item in episodes)
            / len(episodes)
        ),
        "full_cycle_success_rate": (
            sum(bool(item["revised_cycle_success"]) for item in episodes)
            / len(episodes)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delivered-mass-kg-min", type=float, default=700.0)
    parser.add_argument("--spillage-ratio-max", type=float, default=0.20)
    args = parser.parse_args()

    if not math.isfinite(args.delivered_mass_kg_min) or args.delivered_mass_kg_min < 0:
        raise ValueError("--delivered-mass-kg-min must be finite and non-negative")
    if not 0.0 <= args.spillage_ratio_max <= 1.0:
        raise ValueError("--spillage-ratio-max must lie in [0, 1]")
    source = args.input.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    original = json.loads(source.read_text(encoding="utf-8-sig"))
    original_contract = original.get("success_contract", {})
    spillage_definition = original_contract.get("spillage_definition")
    if not spillage_definition:
        transition_reference = any(
            item.get("load_reference_source") == "dig_to_carry_transition"
            for item in original["episodes"]
        )
        spillage_definition = (
            "(bucket load at inferred DIG-to-CARRY transition - "
            "bed mass delivered after that transition) / carry load"
            if transition_reference
            else "1 - final_delivered_mass_kg / peak_bucket_load_kg"
        )

    episodes: list[dict[str, Any]] = []
    for item in original["episodes"]:
        spill = item.get("spillage_ratio")
        mass_pass = (
            float(item["final_delivered_mass_kg"])
            >= float(args.delivered_mass_kg_min)
        )
        spill_pass = (
            spill is not None
            and float(spill) + SPILLAGE_RATIO_EPS
            < float(args.spillage_ratio_max)
        )
        task_success = bool(mass_pass and spill_pass)
        cycle_success = bool(
            task_success
            and bool(item["return_completed"])
            and int(item["collision_steps"]) == 0
        )
        episodes.append(
            {
                "episode_index": int(item["episode_index"]),
                "truck_side": str(item["truck_side"]),
                "video_path": item.get("video_path"),
                "final_delivered_mass_kg": float(
                    item["final_delivered_mass_kg"]
                ),
                "bucket_load_reference_kg": float(
                    item["bucket_load_reference_kg"]
                ),
                "load_reference_source": item.get(
                    "load_reference_source",
                    "peak_bucket_mass_fallback",
                ),
                "spill_mass_kg": (
                    float(item["spill_mass_kg"])
                    if item.get("spill_mass_kg") is not None
                    else max(
                        float(item["bucket_load_reference_kg"])
                        - float(item["final_delivered_mass_kg"]),
                        0.0,
                    )
                ),
                "spillage_ratio": (
                    None if spill is None else float(spill)
                ),
                "mass_pass": mass_pass,
                "spillage_pass": spill_pass,
                "return_completed": bool(item["return_completed"]),
                "collision_steps": int(item["collision_steps"]),
                "revised_task_success": task_success,
                "revised_cycle_success": cycle_success,
                "original_cycle_success": bool(item["cycle_success"]),
            }
        )

    by_side = {
        side: _side_summary(
            [item for item in episodes if item["truck_side"] == side]
        )
        for side in ("left", "right")
    }
    payload = {
        "source_result": str(source),
        "checkpoint": original["checkpoint"],
        "num_episodes": len(episodes),
        "success_contract": {
            "delivered_mass_kg_min_inclusive": float(
                args.delivered_mass_kg_min
            ),
            "spillage_ratio_max_exclusive": float(
                args.spillage_ratio_max
            ),
            "return_required": True,
            "collision_steps_max": 0,
            "spillage_definition": spillage_definition,
        },
        "task_success_rate": (
            sum(item["revised_task_success"] for item in episodes)
            / len(episodes)
        ),
        "return_completion_rate": (
            sum(item["return_completed"] for item in episodes)
            / len(episodes)
        ),
        "collision_free_rate": (
            sum(item["collision_steps"] == 0 for item in episodes)
            / len(episodes)
        ),
        "full_cycle_success_rate": (
            sum(item["revised_cycle_success"] for item in episodes)
            / len(episodes)
        ),
        "by_truck_side": by_side,
        "episodes": episodes,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
