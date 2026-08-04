"""Pinned OpenPI trainer extended with gradient accumulation and validation.

Derived from OpenPI ``scripts/train.py`` at commit
15a9616a00943ada6c20a0f158e3adb39df2ccac under Apache 2.0.
"""

import dataclasses
import functools
import logging
import os
import platform
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders
import optax
import tqdm_loggable.auto as tqdm
import wandb
from flax.training import common_utils


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


def _grad_accum_steps() -> int:
    """Microbatches per optimizer update, from ``OPENPI_GRAD_ACCUM``.

    Read from the environment rather than added as a ``TrainConfig`` field so
    the pinned upstream dataclass stays untouched.
    """

    value = int(os.environ.get("OPENPI_GRAD_ACCUM", "1"))
    if value < 1:
        raise ValueError(f"OPENPI_GRAD_ACCUM must be >= 1; got {value}")
    return value


def _average_accumulated(loss_sum, grads_sum, accum: int):
    """Return the mean loss and gradient represented by accumulated sums."""

    return loss_sum / accum, jax.tree.map(lambda value: value / accum, grads_sum)


def _accumulate_microbatches(grad_step, add_grads, rng, state, batch, accum: int):
    """Stream one batch through a compiled microbatch gradient executable.

    Keeping the loop outside JIT is deliberate: pi0.5's batch-1
    forward/backward fits on a 32 GB GPU, while an in-graph scan caused XLA to
    retain the activations for every microbatch. ``grad_step`` folds the
    microbatch index into the flow-matching RNG.
    """

    batch_size = int(jax.tree.leaves(batch)[0].shape[0])
    if batch_size % accum != 0:
        raise ValueError(f"batch dimension {batch_size} is not divisible by OPENPI_GRAD_ACCUM={accum}")

    microbatch_size = batch_size // accum
    loss_sum = None
    grads_sum = None
    for microbatch_index in range(accum):
        start = microbatch_index * microbatch_size
        stop = start + microbatch_size
        microbatch = jax.tree.map(lambda value: value[start:stop], batch)
        loss_i, grads_i = grad_step(
            rng,
            state,
            microbatch,
            jnp.asarray(microbatch_index, dtype=jnp.uint32),
        )
        jax.block_until_ready(loss_i)
        if loss_sum is None:
            loss_sum = loss_i
            grads_sum = grads_i
        else:
            loss_sum = loss_sum + loss_i
            grads_sum = add_grads(grads_sum, grads_i)
            jax.block_until_ready(loss_sum)
    return loss_sum, grads_sum


def val_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> at.Array:
    """Mean loss on held-out data. No gradients, no state change.

    Scored on the EMA parameters when EMA is enabled, because those are the
    weights that would actually be deployed -- validating the raw params would
    measure a model nobody runs.

    Microbatched exactly like training: activation memory is the binding
    constraint at ~17.9 GiB for a single sample, so a full validation batch
    cannot be forwarded at once even without a backward pass.
    """

    params = state.ema_params if state.ema_params is not None else state.params
    model = nnx.merge(state.model_def, params)
    model.eval()

    observation, actions = batch
    accum = _grad_accum_steps()

    def loss_of(obs_i, act_i, key):
        return jnp.mean(model.compute_loss(key, obs_i, act_i, train=False))

    if accum <= 1:
        return loss_of(observation, actions, rng)

    def split(x):
        return x.reshape(accum, x.shape[0] // accum, *x.shape[1:])

    micro = jax.tree.map(split, (observation, actions))

    def body(total, scanned):
        index, (obs_i, act_i) = scanned
        return total + loss_of(obs_i, act_i, jax.random.fold_in(rng, index)), None

    total, _ = jax.lax.scan(body, jnp.zeros(()), (jnp.arange(accum), micro))
    return total / accum


@at.typecheck
def loss_and_grad_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
    microbatch_index: at.Array,
) -> tuple[at.Array, Any]:
    """Compute one microbatch gradient without updating optimizer state."""

    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    if _grad_accum_steps() > 1:
        train_rng = jax.random.fold_in(train_rng, microbatch_index)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    return nnx.value_and_grad(loss_fn, argnums=diff_state)(model, train_rng, observation, actions)


@at.typecheck
def apply_grad_step(
    config: _config.TrainConfig,
    state: training_utils.TrainState,
    loss_sum: at.Array,
    grads_sum: Any,
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    """Average accumulated gradients and apply one optimizer update."""

    model = nnx.merge(state.model_def, state.params)
    model.train()

    loss, grads = _average_accumulated(loss_sum, grads_sum, _grad_accum_steps())
    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    trainable_new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, trainable_new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        # Reporting the norm of every frozen pi0.5 kernel forced the separate
        # optimizer executable to materialize another full-model reduction.
        # The trainable norm is the useful diagnostic for LoRA fine-tuning and
        # keeps the update comfortably within a 32 GB GPU.
        "param_norm": optax.global_norm(trainable_new_params),
    }
    return new_state, info


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    """Upstream-compatible single-batch optimizer step."""

    loss, grads = loss_and_grad_step(
        config,
        rng,
        state,
        batch,
        jnp.asarray(0, dtype=jnp.uint32),
    )
    return apply_grad_step(config, state, loss, grads)


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )
    accum = _grad_accum_steps()
    if config.batch_size % accum != 0:
        raise ValueError(f"Batch size {config.batch_size} must be divisible by OPENPI_GRAD_ACCUM={accum}.")

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)

    # Held-out validation. OpenPI's loop has none, so every generation so far
    # selected checkpoints on 20-episode closed-loop rollouts alone -- which
    # cannot separate a 45% policy from a 30% one. A validation curve is the
    # cheap signal that can.
    #
    # OPENPI_VAL_REPO_ID names a separately converted LeRobot dataset holding
    # the episodes excluded from training. It deliberately reuses the training
    # asset_id so held-out data is normalized with training statistics.
    val_repo_id = os.environ.get("OPENPI_VAL_REPO_ID", "")
    val_interval = int(os.environ.get("OPENPI_VAL_INTERVAL", "1000"))
    val_batches = int(os.environ.get("OPENPI_VAL_BATCHES", "20"))
    val_loader = None
    if val_repo_id:
        val_config = dataclasses.replace(
            config,
            data=dataclasses.replace(
                config.data,
                repo_id=val_repo_id,
                assets=_config.AssetsConfig(asset_id=config.data.repo_id),
            ),
            num_workers=0,
        )
        val_loader = _data_loader.create_data_loader(
            val_config,
            sharding=data_sharding,
            shuffle=False,
            num_batches=val_batches,
        )
        logging.info(
            f"Validation: {val_repo_id}, {val_batches} batches every "
            f"{val_interval} steps, scored on "
            f"{'EMA' if config.ema_decay is not None else 'raw'} params"
        )
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Log images from first batch to sanity check.
    images_to_log = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    ptrain_step = None
    pgrad_step = None
    papply_grad_step = None
    padd_grads = None
    if accum == 1:
        ptrain_step = jax.jit(
            functools.partial(train_step, config),
            in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
            out_shardings=(train_state_sharding, replicated_sharding),
            donate_argnums=(1,),
        )
    else:
        # Compile a single microbatch forward/backward. Calling this executable
        # repeatedly keeps activation memory at the batch-1 level; putting all
        # microbatches inside one scan made XLA retain a ~21 GiB graph and then
        # request another ~10 GiB temporary allocation on a 32 GB RTX 5090.
        pgrad_step = jax.jit(functools.partial(loss_and_grad_step, config))
        papply_grad_step = jax.jit(
            functools.partial(apply_grad_step, config),
            # The old state is not needed after an optimizer update, so let
            # XLA reuse its buffers for the new state.
            donate_argnums=(0,),
        )
        padd_grads = jax.jit(
            lambda left, right: jax.tree.map(jnp.add, left, right),
            # One output tree can alias one input tree. Donating both inputs
            # only produces JAX's unused-donation warning.
            donate_argnums=(0,),
        )
    # Not donated: validation must not consume the train state.
    pval_step = (
        jax.jit(
            functools.partial(val_step, config),
            in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
            out_shardings=replicated_sharding,
        )
        if val_loader is not None
        else None
    )

    def run_validation(step: int) -> float | None:
        if pval_step is None:
            return None
        losses = []
        for val_batch in val_loader:
            with sharding.set_mesh(mesh):
                losses.append(float(pval_step(train_rng, train_state, val_batch)))
        return float(np.mean(losses)) if losses else None

    start_step = int(train_state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            if accum == 1:
                train_state, info = ptrain_step(train_rng, train_state, batch)
            else:
                loss_sum, grads_sum = _accumulate_microbatches(
                    pgrad_step,
                    padd_grads,
                    train_rng,
                    train_state,
                    batch,
                    accum,
                )
                train_state, info = papply_grad_step(train_state, loss_sum, grads_sum)
        infos.append(info)
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            pbar.write(f"Step {step}: {info_str}")
            wandb.log(reduced_info, step=step)
            infos = []
        batch = next(data_iter)

        if val_loader is not None and step % val_interval == 0 and step > start_step:
            val_loss = run_validation(step)
            if val_loss is not None:
                pbar.write(f"Step {step}: val_loss={val_loss:.4f}")
                wandb.log({"val_loss": val_loss}, step=step)

        checkpoints_disabled = os.environ.get("OPENPI_DISABLE_CHECKPOINTS", "0") == "1"
        save_interval_step = step % config.save_interval == 0 and step > start_step
        save_final_step = step == config.num_train_steps - 1
        if not checkpoints_disabled and (save_interval_step or save_final_step):
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
