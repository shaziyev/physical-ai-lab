"""Checkpoint and observation-history helpers shared by student entry points."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import torch

from robots.mathscavator9000.side_canonicalization import validate_canonicalization_metadata

TorchRngState = tuple[torch.Tensor, list[torch.Tensor] | None]


def capture_torch_rng_state() -> TorchRngState:
    """Capture the CPU/CUDA RNG stream used by stochastic teacher policies."""

    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return torch.get_rng_state().clone(), (
        [state.clone() for state in cuda_state] if cuda_state is not None else None
    )


def restore_torch_rng_state(state: TorchRngState) -> None:
    """Restore a teacher RNG stream after observation-only RTX work."""

    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)


def checkpoint_config(checkpoint_dict: dict[str, Any]) -> dict[str, Any]:
    raw = checkpoint_dict.get("config", {})
    if isinstance(raw, str):
        return dict(json.loads(raw))
    if hasattr(raw, "to_dict"):
        return dict(raw.to_dict())
    return dict(raw)


def checkpoint_context(checkpoint_dict: dict[str, Any]) -> tuple[bool, int]:
    transformer = checkpoint_config(checkpoint_dict).get("algo", {}).get("transformer", {})
    enabled = bool(transformer.get("enabled", False))
    return enabled, max(1, int(transformer.get("context_length", 1)) if enabled else 1)


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        parsed = json.loads(value)
        return dict(parsed) if isinstance(parsed, dict) else {}
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    return dict(value) if isinstance(value, dict) else {}


def checkpoint_canonical_side(checkpoint_dict: dict[str, Any]) -> str:
    """Require the canonical-left contract used by the selected teacher."""

    env_metadata = _mapping(checkpoint_dict.get("env_metadata", {}))
    env_kwargs = _mapping(env_metadata.get("env_kwargs", {}))
    if int(env_kwargs.get("side_canonicalization_version", 0)) > 0:
        return validate_canonicalization_metadata(env_kwargs)
    dataset = Path(str(checkpoint_config(checkpoint_dict).get("train", {}).get("data", "")))
    if dataset.is_file():
        with h5py.File(dataset, "r") as source:
            data = source.get("data")
            if data is not None:
                metadata = {str(key): data.attrs[key] for key in data.attrs}
                if int(metadata.get("side_canonicalization_version", 0)) > 0:
                    return validate_canonicalization_metadata(metadata)
    raise ValueError(
        "checkpoint has no canonical-side provenance; this student pipeline "
        "requires the selected canonical-left v4 teacher"
    )


def initialize_history(
    observation: dict[str, np.ndarray],
    keys: Iterable[str],
    context: int,
) -> dict[str, deque[np.ndarray]]:
    result: dict[str, deque[np.ndarray]] = {}
    for key in keys:
        value = np.asarray(observation[key]).copy()
        result[key] = deque((value.copy() for _ in range(int(context))), maxlen=int(context))
    return result


def stacked_history(history: dict[str, deque[np.ndarray]]) -> dict[str, np.ndarray]:
    return {
        key: np.stack(list(values), axis=0)
        for key, values in history.items()
    }
