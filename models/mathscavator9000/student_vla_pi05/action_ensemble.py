"""Action selection from overlapping pi0.5 chunk predictions.

Two selection modes share one buffer:

``non_overlapping``
    The shipped behaviour. Query, execute the first ``execution_horizon``
    actions of that chunk open loop, discard it, query again. Between queries
    the machine acts on a prediction up to ``execution_horizon`` steps stale,
    and each new chunk is an independent draw from the flow-matching sampler,
    so every boundary is a discontinuity.

``temporal_ensemble``
    Query every ``query_every`` steps and blend every prediction that still
    covers the current step, weighting recent chunks up. Feedback arrives at
    the query rate while the blend suppresses per-draw sampler noise, which a
    plain short horizon does not: dropping ``execution_horizon`` to 2 measured
    1.3 m less bucket clearance but pushed return completion 0.90 -> 0.60 and
    collision steps 0.5 -> 2.4, because it injects five independent draws per
    second with nothing averaging them.
"""

from __future__ import annotations

import numpy as np


class ChunkEnsembler:
    """Buffers chunk predictions and resolves one action per step."""

    def __init__(
        self,
        action_dim: int,
        action_horizon: int,
        *,
        execution_horizon: int = 8,
        temporal_ensemble: bool = False,
        query_every: int = 2,
        ensemble_decay: float = 0.15,
    ) -> None:
        if int(action_dim) < 1:
            raise ValueError(f"action_dim must be positive; got {action_dim}")
        if int(action_horizon) < 1:
            raise ValueError(
                f"action_horizon must be positive; got {action_horizon}"
            )
        if not 1 <= int(execution_horizon) <= int(action_horizon):
            raise ValueError(
                f"execution_horizon must lie in [1, {action_horizon}]; "
                f"got {execution_horizon}"
            )
        if int(query_every) < 1:
            raise ValueError(f"query_every must be positive; got {query_every}")
        if float(ensemble_decay) < 0.0:
            raise ValueError(
                f"ensemble_decay cannot be negative; got {ensemble_decay}"
            )
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.execution_horizon = int(execution_horizon)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.query_every = (
            int(query_every) if self.temporal_ensemble else self.execution_horizon
        )
        self.ensemble_decay = float(ensemble_decay)
        self._pending: list[tuple[int, np.ndarray]] = []
        self._steps_since_query = self.query_every

    def reset(self) -> None:
        self._pending.clear()
        self._steps_since_query = self.query_every

    @property
    def should_query(self) -> bool:
        return self._steps_since_query >= self.query_every

    def submit(self, step: int, chunk: np.ndarray) -> None:
        """Record a prediction issued at ``step``."""

        array = np.asarray(chunk, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != self.action_dim:
            raise ValueError(
                f"chunk must be (steps, {self.action_dim}); got {array.shape}"
            )
        self._pending.append((int(step), array))
        self._steps_since_query = 0

    def action(self, step: int) -> np.ndarray:
        """Blend every prediction still covering ``step``."""

        if not self.temporal_ensemble:
            # Only the newest chunk drives, and only within its execution
            # horizon, which is exactly the shipped open-loop behaviour.
            self._pending = self._pending[-1:]
        reach = (
            self.action_horizon
            if self.temporal_ensemble
            else self.execution_horizon
        )
        active = [
            (int(step) - issued, chunk)
            for issued, chunk in self._pending
            if 0 <= int(step) - issued < min(int(chunk.shape[0]), reach)
        ]
        if not active:
            return np.zeros(self.action_dim, dtype=np.float32)
        ages = np.asarray([age for age, _ in active], dtype=np.float64)
        # Recency is weighted up: the drift this exists to remove comes from
        # acting on predictions made before the machine moved.
        weights = np.exp(-self.ensemble_decay * ages)
        weights /= float(weights.sum())
        blended = np.zeros(self.action_dim, dtype=np.float64)
        for weight, (age, chunk) in zip(weights, active, strict=True):
            blended += float(weight) * chunk[age].astype(np.float64)
        return np.clip(blended, -1.0, 1.0).astype(np.float32)

    def advance(self, next_step: int) -> None:
        """Retire predictions that no longer cover ``next_step``."""

        self._steps_since_query += 1
        self._pending = [
            (issued, chunk)
            for issued, chunk in self._pending
            if int(next_step) - issued < int(chunk.shape[0])
        ]

    @staticmethod
    def average(chunks: list[np.ndarray]) -> np.ndarray | None:
        """Mean of independent draws from one observation.

        The audit measured per-dimension sampling standard deviation of
        0.093-0.110 against a chunk MAE of 0.102-0.148, so most single-draw
        error is sampler noise rather than fit error; the mean of n draws has
        1/sqrt(n) of that spread.
        """

        if not chunks:
            return None
        width = min(int(chunk.shape[0]) for chunk in chunks)
        stacked = np.stack(
            [np.asarray(chunk, dtype=np.float32)[:width] for chunk in chunks],
            axis=0,
        )
        return stacked.mean(axis=0).astype(np.float32)

    def contract(self) -> dict[str, object]:
        return {
            "temporal_ensemble": self.temporal_ensemble,
            "query_every": self.query_every,
            "execution_horizon": self.execution_horizon,
            "ensemble_decay": self.ensemble_decay,
            "action_horizon": self.action_horizon,
        }
