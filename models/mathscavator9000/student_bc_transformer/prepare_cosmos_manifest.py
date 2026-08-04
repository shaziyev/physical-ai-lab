"""Prepare a coherence-gated Cosmos smoke manifest from generator sidecars.

This is an integration-smoke bridge, not a replacement for production
silhouette and semantic curation. The proven Transfer2.5 driver writes a JSON
sidecar only after its temporal-coherence gate accepts the generated clip.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a smoke-only accepted manifest from Cosmos sidecars."
    )
    parser.add_argument("--generated_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    if int(args.limit) <= 0:
        raise ValueError("--limit must be positive")

    generated = Path(args.generated_dir).resolve()
    sidecars = sorted(generated.glob("demo_*__*.json"))[: int(args.limit)]
    accepted: list[dict] = []
    for sidecar in sidecars:
        entry = dict(json.loads(sidecar.read_text(encoding="utf-8")))
        missing = [
            key
            for key in ("clip", "src_demo", "variant", "prompt", "num_frames")
            if key not in entry
        ]
        if missing:
            raise ValueError(f"{sidecar}: missing fields {missing}")
        clip = generated / str(entry["clip"])
        if not clip.is_file() or clip.stat().st_size <= 0:
            raise FileNotFoundError(f"generated clip is missing or empty: {clip}")
        entry["smoke_curation"] = "transfer_driver_temporal_coherence_gate_only"
        entry["production_semantic_curation_required"] = True
        accepted.append(entry)
    if not accepted:
        raise ValueError(f"no accepted Cosmos generator sidecars found in {generated}")

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    partial.write_text(
        json.dumps(
            {
                "accepted": accepted,
                "smoke_only": True,
                "production_semantic_curation_required": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(partial, output)
    print(f"[cosmos-manifest] wrote {len(accepted)} clip(s) -> {output}", flush=True)


if __name__ == "__main__":
    main()
