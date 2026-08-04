"""Migrate a 50D v3 raw-rate dataset to the v4 direct-rate contract.

V3 actions are raw commands before the environment EMA. The executed command
for transition ``t`` is stored in ``next_obs[t, 31:35]``. V4 uses that value as
the supervised action, disables the environment EMA, and normalizes episode
progress by a fixed 25-second task horizon.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from data_pipeline.mathscavator9000.dataset_paths import WORK_PRIVILEGED_STATE_ROOT
from robots.mathscavator9000.constants import (
    ACTION_MODE_RATE_DIRECT,
    ACTION_SCHEMA_VERSION,
    OBS_SCHEMA_VERSION,
    PREVIOUS_OBS_SCHEMA_VERSION,
    RAW_RATE_ACTION_SCHEMA_VERSION,
)

DEFAULT_INPUT = WORK_PRIVILEGED_STATE_ROOT / "isaac_mimic_loading_cycles_500_v3b.hdf5"
DEFAULT_OUTPUT = WORK_PRIVILEGED_STATE_ROOT / "isaac_mimic_loading_cycles_500_v4.hdf5"
FILTERED_ACTION_SLICE = slice(31, 35)


def _decode(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def relabel_transition_arrays(
    obs: np.ndarray,
    next_obs: np.ndarray,
    raw_actions: np.ndarray,
    *,
    source_filter_alpha: float,
    source_progress_horizon_s: float,
    target_progress_horizon_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return v4 obs, next_obs, actions and the maximum EMA identity error."""

    obs = np.asarray(obs, dtype=np.float32)
    next_obs = np.asarray(next_obs, dtype=np.float32)
    raw_actions = np.asarray(raw_actions, dtype=np.float32)
    if obs.shape != next_obs.shape or obs.ndim != 2 or obs.shape[1] != 50:
        raise ValueError(f"obs and next_obs must have matching (N, 50) shapes; got {obs.shape}, {next_obs.shape}")
    if raw_actions.shape != (obs.shape[0], 4):
        raise ValueError(f"raw_actions must have shape ({obs.shape[0]}, 4); got {raw_actions.shape}")
    alpha = float(source_filter_alpha)
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f"source_filter_alpha must be in [0, 1); got {alpha}")
    source_horizon = float(source_progress_horizon_s)
    target_horizon = float(target_progress_horizon_s)
    if source_horizon <= 0.0 or target_horizon <= 0.0:
        raise ValueError("progress horizons must be positive")

    expected_executed = alpha * obs[:, FILTERED_ACTION_SLICE] + (1.0 - alpha) * raw_actions
    executed_actions = next_obs[:, FILTERED_ACTION_SLICE].copy()
    ema_error = float(np.max(np.abs(executed_actions - expected_executed), initial=0.0))

    obs_v4 = obs.copy()
    next_obs_v4 = next_obs.copy()
    progress_scale = source_horizon / target_horizon
    obs_v4[:, 30] = np.clip(obs_v4[:, 30] * progress_scale, 0.0, 1.0)
    next_obs_v4[:, 30] = np.clip(next_obs_v4[:, 30] * progress_scale, 0.0, 1.0)
    return obs_v4, next_obs_v4, executed_actions, ema_error


def _update_contract_metadata(
    data: h5py.Group,
    *,
    input_path: Path,
    source_filter_alpha: float,
    source_progress_horizon_s: float,
    target_progress_horizon_s: float,
) -> None:
    env_args = json.loads(_decode(data.attrs.get("env_args", "{}")))
    env_kwargs = dict(env_args.get("env_kwargs", {}))
    env_kwargs.update(
        {
            "observation_schema_version": int(OBS_SCHEMA_VERSION),
            "action_schema_version": int(ACTION_SCHEMA_VERSION),
            "action_mode": ACTION_MODE_RATE_DIRECT,
            "action_filter_alpha": 0.0,
            "episode_progress_horizon_s": float(target_progress_horizon_s),
            "source_observation_schema_version": int(PREVIOUS_OBS_SCHEMA_VERSION),
            "source_action_schema_version": int(RAW_RATE_ACTION_SCHEMA_VERSION),
            "source_action_filter_alpha": float(source_filter_alpha),
            "source_episode_progress_horizon_s": float(source_progress_horizon_s),
        }
    )
    env_args["env_kwargs"] = env_kwargs
    data.attrs["env_args"] = json.dumps(env_args)
    data.attrs["observation_schema_version"] = int(OBS_SCHEMA_VERSION)
    data.attrs["action_schema_version"] = int(ACTION_SCHEMA_VERSION)
    data.attrs["action_contract"] = "direct_executed_joint_rate"
    data.attrs["episode_progress_horizon_s"] = float(target_progress_horizon_s)
    data.attrs["relabel_source"] = str(input_path.resolve())


def migrate_dataset(
    input_path: Path,
    output_path: Path,
    *,
    source_filter_alpha: float,
    source_progress_horizon_s: float,
    target_progress_horizon_s: float,
    ema_tolerance: float,
) -> dict[str, float | int | str]:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must be different")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    handle, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        shutil.copyfile(input_path, temp_path)
        max_ema_error = 0.0
        total_samples = 0
        action_deltas: list[np.ndarray] = []
        with h5py.File(temp_path, "r+") as hdf5_file:
            data = hdf5_file["data"]
            source_obs_schema = int(data.attrs.get("observation_schema_version", -1))
            source_action_schema = int(data.attrs.get("action_schema_version", -1))
            if source_obs_schema != PREVIOUS_OBS_SCHEMA_VERSION:
                raise ValueError(
                    f"expected source observation schema v{PREVIOUS_OBS_SCHEMA_VERSION}; "
                    f"got v{source_obs_schema}"
                )
            if source_action_schema != RAW_RATE_ACTION_SCHEMA_VERSION:
                raise ValueError(
                    f"expected source action schema v{RAW_RATE_ACTION_SCHEMA_VERSION}; "
                    f"got v{source_action_schema}"
                )

            demos = sorted(name for name in data if str(name).startswith("demo_"))
            if not demos:
                raise ValueError("source dataset contains no demonstrations")
            for demo_name in demos:
                demo = data[demo_name]
                obs = demo["obs/flat"][:]
                next_obs = demo["next_obs/flat"][:]
                raw_actions = demo["actions"][:]
                obs_v4, next_obs_v4, actions_v4, ema_error = relabel_transition_arrays(
                    obs,
                    next_obs,
                    raw_actions,
                    source_filter_alpha=source_filter_alpha,
                    source_progress_horizon_s=source_progress_horizon_s,
                    target_progress_horizon_s=target_progress_horizon_s,
                )
                max_ema_error = max(max_ema_error, ema_error)
                if ema_error > float(ema_tolerance):
                    raise ValueError(
                        f"{demo_name}: EMA identity error {ema_error:.3e} exceeds "
                        f"tolerance {float(ema_tolerance):.3e}"
                    )
                if "actions_raw_v3" in demo:
                    del demo["actions_raw_v3"]
                demo.create_dataset(
                    "actions_raw_v3",
                    data=raw_actions.astype(np.float32),
                    compression="gzip",
                    compression_opts=2,
                )
                demo["obs/flat"][...] = obs_v4
                demo["next_obs/flat"][...] = next_obs_v4
                demo["actions"][...] = actions_v4
                demo.attrs["source_observation_schema_version"] = int(PREVIOUS_OBS_SCHEMA_VERSION)
                demo.attrs["source_action_schema_version"] = int(RAW_RATE_ACTION_SCHEMA_VERSION)
                demo.attrs["observation_schema_version"] = int(OBS_SCHEMA_VERSION)
                demo.attrs["action_schema_version"] = int(ACTION_SCHEMA_VERSION)
                demo.attrs["action_mode"] = ACTION_MODE_RATE_DIRECT
                demo.attrs["action_filter_alpha"] = 0.0
                demo.attrs["episode_progress_horizon_s"] = float(target_progress_horizon_s)
                demo.attrs["action_relabel"] = "next_obs.filtered_action"
                total_samples += int(actions_v4.shape[0])
                if actions_v4.shape[0] > 1:
                    action_deltas.append(np.diff(actions_v4, axis=0))

            _update_contract_metadata(
                data,
                input_path=input_path,
                source_filter_alpha=source_filter_alpha,
                source_progress_horizon_s=source_progress_horizon_s,
                target_progress_horizon_s=target_progress_horizon_s,
            )
            hdf5_file.flush()

        os.replace(temp_path, output_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    deltas = np.concatenate(action_deltas, axis=0) if action_deltas else np.zeros((0, 4), dtype=np.float32)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "observation_schema_version": int(OBS_SCHEMA_VERSION),
        "action_schema_version": int(ACTION_SCHEMA_VERSION),
        "episodes": len(demos),
        "samples": total_samples,
        "max_ema_identity_error": max_ema_error,
        "mean_abs_action_delta_boom": float(np.mean(np.abs(deltas[:, 1]))) if deltas.size else 0.0,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source_filter_alpha", type=float, default=0.58)
    parser.add_argument("--source_progress_horizon_s", type=float, default=45.0)
    parser.add_argument("--target_progress_horizon_s", type=float, default=25.0)
    parser.add_argument("--ema_tolerance", type=float, default=1.0e-6)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = migrate_dataset(
        args.input,
        args.output,
        source_filter_alpha=float(args.source_filter_alpha),
        source_progress_horizon_s=float(args.source_progress_horizon_s),
        target_progress_horizon_s=float(args.target_progress_horizon_s),
        ema_tolerance=float(args.ema_tolerance),
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
