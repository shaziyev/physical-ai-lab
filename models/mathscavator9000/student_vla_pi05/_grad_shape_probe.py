"""Is the DiffState gradient tree the full param set or only the trainable subset?

If it is the full tree, the scan carries zeros for every frozen parameter and
the accumulator costs far more memory than the trainable params justify --
which would explain the 7 GiB accumulation overhead.
"""

from __future__ import annotations

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np


class Net(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.frozen = nnx.Linear(64, 512, rngs=rngs)
        self.trainable_lora = nnx.Linear(512, 8, rngs=rngs)


def size_of(tree) -> int:
    return sum(int(np.asarray(x).size) for x in jax.tree.leaves(tree))


model = Net(nnx.Rngs(0))
total = size_of(nnx.state(model))

# Mimic OpenPI: freeze everything except the "lora" path.
trainable = nnx.All(nnx.Param, lambda path, _: "lora" in "/".join(str(p) for p in path))
diff_state = nnx.DiffState(0, trainable)


def loss_fn(model, rng, x, y):
    return jnp.mean((model.trainable_lora(model.frozen(x)) - y) ** 2)


x = jax.random.normal(jax.random.key(1), (4, 64))
y = jax.random.normal(jax.random.key(2), (4, 8))
_, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(
    model, jax.random.key(0), x, y
)

grad_size = size_of(grads)
trainable_size = size_of(nnx.state(model).filter(trainable))
print(f"  full param tree      : {total:>10,} values")
print(f"  trainable subset     : {trainable_size:>10,} values")
print(f"  DiffState grad tree  : {grad_size:>10,} values")
if grad_size > trainable_size * 1.5:
    print("  -> grads span the FULL tree; filter before accumulating")
else:
    print("  -> grads are already trainable-only; accumulator is not the cause")

filtered = grads.filter(trainable) if hasattr(grads, "filter") else None
if filtered is not None:
    print(f"  after .filter()      : {size_of(filtered):>10,} values")
