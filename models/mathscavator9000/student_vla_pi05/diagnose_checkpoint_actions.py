"""Compare served pi0.5 action chunks with teacher labels near the dump phase."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OPENPI_ROOT = Path(os.environ.get("OPENPI_ROOT", PROJECT_ROOT.parent / "openpi")).expanduser().resolve()
OPENPI_CLIENT = (
    OPENPI_ROOT
    / "packages"
    / "openpi-client"
    / "src"
)
sys.path.insert(0, str(OPENPI_CLIENT))

from openpi_client import websocket_client_policy  # noqa: E402

PROMPT = "load one scoop of soil into the haul truck"
ACTION_NAMES = ("swing", "boom", "stick", "bucket")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--split", default="train")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17500)
    parser.add_argument("--execution_horizon", type=int, default=8)
    parser.add_argument(
        "--samples_per_observation",
        type=int,
        default=1,
        help="Repeated stochastic policy samples for each identical observation.",
    )
    return parser


def _decode(values) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ]


def _release_index(group: h5py.Group) -> int:
    mass = np.asarray(group["bucket_mass_kg"], dtype=np.float32)
    obs = np.asarray(group["teacher_obs"], dtype=np.float32)
    over_bed = obs[:, 28] > 0.5
    delta = np.diff(mass, prepend=mass[0])
    indices = np.flatnonzero(
        (delta < -10.0) & over_bed & (mass > 100.0)
    )
    if not indices.size:
        raise ValueError(f"{group.name}: no dump release found")
    return int(indices[0])


def _record(
    client,
    group: h5py.Group,
    demo_name: str,
    frame: int,
    release: int,
    execution_horizon: int,
    samples_per_observation: int,
) -> dict[str, Any]:
    observation = {
        "observation/image": np.asarray(group["obs/rgb"][frame]),
        "observation/image_left": np.asarray(group["obs/rgb_left"][frame]),
        "observation/image_right": np.asarray(group["obs/rgb_right"][frame]),
        "observation/state": np.asarray(
            group["obs/proprio"][frame],
            dtype=np.float32,
        ),
        "prompt": PROMPT,
    }
    predictions = []
    for _ in range(samples_per_observation):
        result = client.infer(observation)
        predictions.append(
            np.asarray(result["actions"], dtype=np.float32)[:, :4]
        )
    predicted_samples = np.stack(predictions)
    predicted = np.mean(predicted_samples, axis=0)
    ground_truth = np.asarray(group["actions_executed"], dtype=np.float32)
    indices = np.minimum(
        np.arange(frame, frame + len(predicted)),
        len(ground_truth) - 1,
    )
    target = ground_truth[indices]
    horizon = min(execution_horizon, len(predicted))
    pred_h = predicted[:horizon]
    target_h = target[:horizon]
    teacher_obs = np.asarray(group["teacher_obs"][frame], dtype=np.float32)
    return {
        "demo": demo_name,
        "truck_side": str(group.attrs["truck_side"]),
        "frame": int(frame),
        "offset_from_release": int(frame - release),
        "bucket_center_z_m": float(teacher_obs[10] * 8.0),
        "over_bed": bool(teacher_obs[28] > 0.5),
        "predicted_first": predicted[0].tolist(),
        "target_first": target[0].tolist(),
        "chunk_bias": np.mean(pred_h - target_h, axis=0).tolist(),
        "chunk_mae": np.mean(np.abs(pred_h - target_h), axis=0).tolist(),
        "predicted_chunk_mean": np.mean(pred_h, axis=0).tolist(),
        "target_chunk_mean": np.mean(target_h, axis=0).tolist(),
        "predicted_chunk_integral": np.sum(pred_h, axis=0).tolist(),
        "target_chunk_integral": np.sum(target_h, axis=0).tolist(),
        "sampling_std": np.mean(
            np.std(
                predicted_samples[:, :horizon],
                axis=0,
                ddof=0,
            ),
            axis=0,
        ).tolist(),
    }


def _aggregate(records: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = np.asarray([record[key] for record in records], dtype=np.float64)
    mean = values.mean(axis=0)
    return {
        name: float(value)
        for name, value in zip(ACTION_NAMES, mean, strict=True)
    }


def main() -> None:
    args = _parser().parse_args()
    if args.samples_per_observation < 1:
        raise ValueError("--samples_per_observation must be at least 1")
    dataset = Path(args.dataset).resolve()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    client = websocket_client_policy.WebsocketClientPolicy(
        host=args.host,
        port=args.port,
    )

    records: list[dict[str, Any]] = []
    with h5py.File(dataset, "r") as hdf5_file:
        names = _decode(hdf5_file[f"mask/{args.split}"][...])
        selected = random.Random(args.seed).sample(names, args.episodes)
        for demo_name in selected:
            group = hdf5_file["data"][demo_name]
            release = _release_index(group)
            frames = sorted(
                {
                    max(0, release - 30),
                    max(0, release - 20),
                    max(0, release - 10),
                    release,
                    min(len(group["actions_executed"]) - 1, release + 10),
                }
            )
            for frame in frames:
                record = _record(
                    client,
                    group,
                    demo_name,
                    frame,
                    release,
                    args.execution_horizon,
                    args.samples_per_observation,
                )
                records.append(record)
                print(
                    f"[action-audit] {demo_name} offset={frame - release:+d} "
                    f"boom_bias={record['chunk_bias'][1]:+.3f} "
                    f"boom_pred={record['predicted_chunk_mean'][1]:+.3f} "
                    f"boom_target={record['target_chunk_mean'][1]:+.3f} "
                    f"boom_sample_std={record['sampling_std'][1]:.3f}",
                    flush=True,
                )

    approach = [record for record in records if record["offset_from_release"] < 0]
    release = [record for record in records if record["offset_from_release"] >= 0]
    report = {
        "checkpoint_server_metadata": client.get_server_metadata(),
        "dataset": str(dataset),
        "seed": args.seed,
        "execution_horizon": args.execution_horizon,
        "samples_per_observation": args.samples_per_observation,
        "selected_demo_names": sorted({record["demo"] for record in records}),
        "num_queries": len(records),
        "num_policy_inferences": len(records) * args.samples_per_observation,
        "all": {
            "mean_chunk_bias": _aggregate(records, "chunk_bias"),
            "mean_chunk_mae": _aggregate(records, "chunk_mae"),
            "mean_sampling_std": _aggregate(records, "sampling_std"),
            "mean_predicted_chunk": _aggregate(
                records,
                "predicted_chunk_mean",
            ),
            "mean_target_chunk": _aggregate(records, "target_chunk_mean"),
        },
        "approach_before_release": {
            "num_queries": len(approach),
            "mean_chunk_bias": _aggregate(approach, "chunk_bias"),
            "mean_predicted_chunk": _aggregate(
                approach,
                "predicted_chunk_mean",
            ),
            "mean_target_chunk": _aggregate(
                approach,
                "target_chunk_mean",
            ),
        },
        "release_and_after": {
            "num_queries": len(release),
            "mean_chunk_bias": _aggregate(release, "chunk_bias"),
            "mean_predicted_chunk": _aggregate(
                release,
                "predicted_chunk_mean",
            ),
            "mean_target_chunk": _aggregate(
                release,
                "target_chunk_mean",
            ),
        },
        "records": records,
    }
    temporary = output.with_suffix(".partial.json")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(f"[action-audit] wrote {output}", flush=True)


if __name__ == "__main__":
    main()
