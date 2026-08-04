"""Open-loop probe: what do the trained policy's actions look like?

Feeds held-out demonstration observation histories through the checkpoint and
compares the predicted action stream against the demo's raw and filtered
actions. No simulator needed -- this is a teacher-forced forward pass only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATASET = (
    ROOT
    / "datasets"
    / "mathscavator9000"
    / "curated"
    / "privileged_state"
    / "isaac_mimic_loading_cycles_500"
    / "isaac_mimic_loading_cycles_500.hdf5"
)
ALPHA = 0.58  # robots/mathscavator9000/env_cfg.py action_filter_alpha
CHANS = ["swing", "boom", "stick", "bucket"]


def smoothness(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (lag-1 autocorr, sign-flip rate, mean |delta|) per channel."""
    c = a - a.mean(0)
    ac = (c[:-1] * c[1:]).sum(0) / ((c * c).sum(0) + 1e-9)
    sf = np.mean(np.sign(a[:-1]) * np.sign(a[1:]) < 0, axis=0)
    dl = np.abs(np.diff(a, axis=0)).mean(0)
    return ac, sf, dl


def ema(x: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Replicate the environment's action filter."""
    y = np.zeros_like(x)
    prev = np.zeros(x.shape[1], dtype=x.dtype)
    for t in range(len(x)):
        prev = alpha * prev + (1.0 - alpha) * x[t]
        y[t] = prev
    return y


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="robomimic checkpoint to probe")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--device", default="auto", help="Torch device; auto selects CUDA when available")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    global h5py, np, torch, FileUtils
    import h5py
    import numpy as np
    import torch
    from robomimic.utils import file_utils as FileUtils

    checkpoint = args.checkpoint.resolve()
    dataset = args.dataset.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset}")

    device_name = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    policy, _ = FileUtils.policy_from_checkpoint(ckpt_path=str(checkpoint), device=device, verbose=False)
    ctx = 10

    with h5py.File(dataset, "r") as dataset_file:
        demos = dataset_file["data"]
        valid = [key.decode() if isinstance(key, bytes) else str(key) for key in dataset_file["mask"]["valid"][:]]
        print(f"probing {len(valid)} held-out demos on {device}\n")

        pred_s, raw_s, filt_s = [], [], []
        track_pred, track_raw = [], []

        with torch.inference_mode():
            for key in valid:
                obs = np.asarray(demos[key]["obs/flat"][:], dtype=np.float32)
                raw = np.asarray(demos[key]["actions"][:], dtype=np.float32)
                filt = np.asarray(demos[key]["obs/flat"][:, 31:35], dtype=np.float32)
                sequence_length = len(raw)
                padded = np.concatenate([np.repeat(obs[:1], ctx - 1, axis=0), obs], axis=0)
                policy.start_episode()
                predicted = np.zeros_like(raw)
                for timestep in range(sequence_length):
                    window = padded[timestep : timestep + ctx]
                    predicted[timestep] = np.asarray(policy({"flat": window}), dtype=np.float32).reshape(-1)
                pred_s.append(smoothness(predicted))
                raw_s.append(smoothness(raw))
                filt_s.append(smoothness(filt))
                # How well does each command stream reproduce the demo's executed command?
                track_pred.append(np.abs(ema(predicted) - filt).mean(0))
                track_raw.append(np.abs(ema(raw) - filt).mean(0))

    def avg(rows, i):
        return np.mean([r[i] for r in rows], axis=0)

    hdr = f"{'channel':<9}{'lag1 autocorr':>15}{'sign-flip':>12}{'mean |delta|':>14}"
    for label, rows in [
        ("DEMO raw action (current BC target)", raw_s),
        ("DEMO filtered action (executed cmd)", filt_s),
        ("POLICY predicted action", pred_s),
    ]:
        print(f"--- {label} ---")
        print(hdr)
        ac, sf, dl = avg(rows, 0), avg(rows, 1), avg(rows, 2)
        for i, n in enumerate(CHANS):
            print(f"{n:<9}{ac[i]:15.3f}{100 * sf[i]:11.1f}%{dl[i]:14.3f}")
        print()

    print("--- executed-command tracking error (MAE vs demo filtered action) ---")
    tp, tr = np.mean(track_pred, axis=0), np.mean(track_raw, axis=0)
    print(f"{'channel':<9}{'EMA(policy out)':>18}{'EMA(demo raw)':>16}")
    for i, n in enumerate(CHANS):
        print(f"{n:<9}{tp[i]:18.4f}{tr[i]:16.4f}")


if __name__ == "__main__":
    main()
