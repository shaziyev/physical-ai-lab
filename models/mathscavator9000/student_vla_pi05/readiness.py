"""Summarize source, runtime, collection, and launch readiness."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from models.mathscavator9000.student_vla_pi05.contracts import inspect_source

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = (
    PROJECT_ROOT
    / "datasets/mathscavator9000/work/multimodal_perception/student_clean01_rgb320x192_lidar64x512.hdf5"
)
DEFAULT_OPENPI = Path(os.environ.get("OPENPI_ROOT", PROJECT_ROOT.parent / "openpi")).expanduser().resolve()
PINNED_COMMIT = "15a9616a00943ada6c20a0f158e3adb39df2ccac"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _command(args: list[str]) -> tuple[int, str]:
    completed = subprocess.run(args, capture_output=True, text=True, check=False)
    return completed.returncode, (completed.stdout or completed.stderr).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--openpi-root", type=Path, default=DEFAULT_OPENPI)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-training-ready", action="store_true")
    args = parser.parse_args()

    source = inspect_source(args.dataset)
    existing_qa = _read_json(
        PROJECT_ROOT / "models/mathscavator9000/student_bc_transformer/eval/production_clean01_qa.json"
    )
    lerobot_smoke_qa = _read_json(
        PROJECT_ROOT / "models/mathscavator9000/student_vla_pi05/eval/lerobot_smoke_qa.json"
    )
    transform_smoke = _read_json(
        PROJECT_ROOT / "models/mathscavator9000/student_vla_pi05/eval/openpi_transform_smoke.json"
    )
    collection = _read_json(
        PROJECT_ROOT / "models/mathscavator9000/student_bc_transformer/logs/production_no_cosmos/status.json"
    )
    merged_source = (
        PROJECT_ROOT
        / (
            "datasets/mathscavator9000/work/multimodal_perception/"
            "student_teacher1600_clean400_rgb320x192_lidar64x512.hdf5"
        )
    )
    clean_shards = [
        PROJECT_ROOT
        / f"datasets/mathscavator9000/work/multimodal_perception/student_clean0{index}_rgb320x192_lidar64x512.hdf5"
        for index in range(1, 5)
    ]

    openpi_root = args.openpi_root.resolve()
    rc, commit = _command(["git", "-C", str(openpi_root), "rev-parse", "HEAD"])
    config_file = openpi_root / "src/openpi/training/config.py"
    config_text = config_file.read_text(encoding="utf-8") if config_file.is_file() else ""
    openpi = {
        "path": str(openpi_root),
        "exists": openpi_root.is_dir(),
        "commit": commit if rc == 0 else None,
        "pinned_commit_matches": rc == 0 and commit == PINNED_COMMIT,
        "student_config_installed": (
            (openpi_root / "src/openpi/policies/student_excavator_policy.py").is_file()
            and (openpi_root / "src/openpi/training/misc/student_excavator_config.py").is_file()
            and "get_student_excavator_configs" in config_text
        ),
        "reference_smoke_checkpoint_patch_present": "save_last_checkpoint" in config_text,
    }

    rc, gpu_raw = _command(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    gpu: dict[str, Any] = {"available": rc == 0, "raw": gpu_raw}
    if rc == 0:
        fields = [item.strip() for item in gpu_raw.splitlines()[0].split(",")]
        if len(fields) == 4:
            gpu.update(
                {
                    "name": fields[0],
                    "memory_total_mib": int(fields[1]),
                    "memory_used_mib": int(fields[2]),
                    "utilization_percent": int(fields[3]),
                }
            )

    first_shard_ready = bool(
        source.get("passed")
        and source.get("num_demos") == 100
        and source.get("total_steps") == 25_000
        and source.get("side_counts", {}).get("left") == 50
        and source.get("side_counts", {}).get("right") == 50
        and existing_qa
        and existing_qa.get("passed") is True
        and not existing_qa.get("failures")
        and not existing_qa.get("warnings")
    )
    clean_collection_complete = all(path.is_file() for path in clean_shards)
    gpu_idle_enough = bool(gpu.get("memory_used_mib", 10**9) <= 4096)
    full_source_ready = clean_collection_complete and merged_source.is_file()
    long_training_ready = bool(
        first_shard_ready
        and full_source_ready
        and openpi["pinned_commit_matches"]
        and openpi["student_config_installed"]
        and transform_smoke is not None
        and transform_smoke.get("passed") is True
        and gpu_idle_enough
    )

    blockers = []
    if not first_shard_ready:
        blockers.append("first production shard has not passed all source gates")
    if not clean_collection_complete:
        step = collection.get("step") if collection else "unknown"
        blockers.append(f"four-shard clean collection is still running ({step})")
    if not merged_source.is_file():
        blockers.append("merged clean400 HDF5 does not exist yet")
    if not openpi["student_config_installed"]:
        blockers.append("student three-camera OpenPI config is scaffolded but not installed")
    if not transform_smoke or transform_smoke.get("passed") is not True:
        blockers.append("three-camera OpenPI transform smoke has not passed")
    if not gpu_idle_enough:
        blockers.append(
            f"GPU baseline is {gpu.get('memory_used_mib', 'unknown')} MiB; launch gate is 4096 MiB"
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "first_shard_ready": first_shard_ready,
        "long_training_ready": long_training_ready,
        "source": source,
        "existing_source_qa": {
            "path": str(
                PROJECT_ROOT / "models/mathscavator9000/student_bc_transformer/eval/production_clean01_qa.json"
            ),
            "passed": existing_qa.get("passed") if existing_qa else None,
            "failures": existing_qa.get("failures") if existing_qa else None,
            "warnings": existing_qa.get("warnings") if existing_qa else None,
        },
        "lerobot_smoke_qa": {
            "path": str(PROJECT_ROOT / "models/mathscavator9000/student_vla_pi05/eval/lerobot_smoke_qa.json"),
            "passed": lerobot_smoke_qa.get("passed") if lerobot_smoke_qa else None,
            "episodes": lerobot_smoke_qa.get("episodes") if lerobot_smoke_qa else None,
            "frames": lerobot_smoke_qa.get("frames") if lerobot_smoke_qa else None,
        },
        "openpi_transform_smoke": {
            "path": str(PROJECT_ROOT / "models/mathscavator9000/student_vla_pi05/eval/openpi_transform_smoke.json"),
            "passed": transform_smoke.get("passed") if transform_smoke else None,
            "state_shape": transform_smoke.get("state_shape") if transform_smoke else None,
            "action_shape": transform_smoke.get("action_shape") if transform_smoke else None,
            "image_masks": transform_smoke.get("image_masks") if transform_smoke else None,
        },
        "collection": collection,
        "clean_shards": [
            {"path": str(path), "exists": path.is_file()} for path in clean_shards
        ],
        "clean_collection_complete": clean_collection_complete,
        "merged_source": str(merged_source),
        "merged_source_exists": merged_source.is_file(),
        "openpi": openpi,
        "gpu": gpu,
        "blockers": blockers,
    }
    payload = json.dumps(report, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    if args.require_training_ready and not long_training_ready:
        raise SystemExit(1)
    if not first_shard_ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
