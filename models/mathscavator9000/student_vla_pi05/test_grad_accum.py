"""Verify streamed gradient accumulation against a single large batch.

Runs on a tiny nnx model so it exercises the two things that can actually
break -- slicing the batch and accumulating/averaging nnx ``State`` gradients
-- without loading pi0.5.

Run inside the OpenPI venv:

    PYTHONPATH=. python \\
      models/mathscavator9000/student_vla_pi05/test_grad_accum.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.mathscavator9000.student_vla_pi05.openpi_integration.train_accum import (  # noqa: E402
    _accumulate_microbatches,
    _average_accumulated,
)


class Tiny(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.a = nnx.Linear(6, 8, rngs=rngs)
        self.b = nnx.Linear(8, 4, rngs=rngs)

    def __call__(self, x):
        return self.b(nnx.tanh(self.a(x)))


def make(seed: int = 0):
    model = Tiny(nnx.Rngs(seed))
    diff_state = nnx.DiffState(0, nnx.Param)

    def loss_fn(model, rng, observation, actions):
        # Deterministic in rng so single-batch and accumulated paths are
        # directly comparable; the rng-dependence is covered separately.
        return jnp.mean((model(observation) - actions) ** 2)

    return model, diff_state, loss_fn


def flat(grads) -> np.ndarray:
    return np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(grads)])


def check(name: str, got, want, tol: float = 5e-4) -> bool:
    # A large-batch reduction and an average of microbatch reductions use
    # different floating-point summation orders. On the pinned JAX stack the
    # resulting gradient delta is about 2.1e-4 even though the losses agree to
    # better than 3e-7; 5e-4 catches arithmetic errors without requiring
    # non-associative reductions to be bitwise-equivalent.
    delta = float(np.max(np.abs(got - want)))
    ok = delta <= tol
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<46} max|delta|={delta:.3e}")
    return ok


def main() -> None:
    rng = jax.random.key(0)
    batch = 8
    observation = jax.random.normal(jax.random.key(1), (batch, 6))
    actions = jax.random.normal(jax.random.key(2), (batch, 4))

    model, diff_state, loss_fn = make()
    grad_of = nnx.value_and_grad(loss_fn, argnums=diff_state)
    ref_loss, ref_grads = grad_of(model, rng, observation, actions)
    ref = flat(ref_grads)
    print(f"reference: single batch of {batch}, loss={float(ref_loss):.6f}")

    results = []
    for accum in (1, 2, 4, 8):

        def grad_step(base_rng, _state, microbatch, _index):
            obs_i, act_i = microbatch
            return grad_of(model, base_rng, obs_i, act_i)

        loss_sum, grads_sum = _accumulate_microbatches(
            grad_step,
            lambda left, right: jax.tree.map(jnp.add, left, right),
            rng,
            None,
            (observation, actions),
            accum,
        )
        loss, grads = _average_accumulated(loss_sum, grads_sum, accum)
        results.append(
            check(
                f"stream accum={accum} grads match single batch",
                flat(grads),
                ref,
            )
        )
        results.append(
            check(
                f"stream accum={accum} loss  matches single batch",
                np.asarray([float(loss)]),
                np.asarray([float(ref_loss)]),
            )
        )

    # A batch size not divisible by accum must fail loudly, not silently drop
    # samples.
    try:
        _accumulate_microbatches(
            grad_step,
            lambda left, right: jax.tree.map(jnp.add, left, right),
            rng,
            None,
            (observation, actions),
            3,
        )
        print("  FAIL  indivisible batch raised nothing")
        results.append(False)
    except ValueError as exc:
        print(f"  PASS  indivisible batch rejected: {str(exc)[:52]}")
        results.append(True)

    # Each microbatch must see a different index, which the production gradient
    # step folds into its flow-matching RNG. Make the loss a pure function of
    # that folded key and compare against both hypotheses.
    def rng_probe(model, key, observation, actions):
        return jax.random.uniform(key, ()) + 0.0 * jnp.mean(model(observation))

    accum = 4
    rng_grad_of = nnx.value_and_grad(rng_probe, argnums=diff_state)

    def rng_grad_step(base_rng, _state, microbatch, index):
        obs_i, act_i = microbatch
        return rng_grad_of(
            model,
            jax.random.fold_in(base_rng, index),
            obs_i,
            act_i,
        )

    loss_sum, grads_sum = _accumulate_microbatches(
        rng_grad_step,
        lambda left, right: jax.tree.map(jnp.add, left, right),
        rng,
        None,
        (observation, actions),
        accum,
    )
    got, _ = _average_accumulated(loss_sum, grads_sum, accum)
    folded = float(np.mean([float(jax.random.uniform(jax.random.fold_in(rng, i), ())) for i in range(accum)]))
    shared = float(jax.random.uniform(rng, ()))
    results.append(
        check("rng folded per microbatch (matches expected)", np.asarray([float(got)]), np.asarray([folded]))
    )
    distinct = abs(float(got) - shared) > 1e-6
    print(
        f"  {'PASS' if distinct else 'FAIL'}  rng differs from shared-key case"
        f"{'':<14} got={float(got):.6f} shared={shared:.6f}"
    )
    results.append(distinct)

    print()
    print("ALL PASS" if all(results) else "FAILURES PRESENT")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
