"""Offline robomimic BC-Transformer-GMM trainer for excavator demos."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import torch
from robomimic.config import config_factory
from robomimic.scripts.train import train
from robomimic.utils import torch_utils as TorchUtils
from robomimic.utils import train_utils as TrainUtils

from data_pipeline.common.config_utils import validate_nonnegative, validate_positive
from models.mathscavator9000.teacher_bc_transformer.return_weighted_dataset import ReturnWeightedSequenceDataset
from robots.mathscavator9000.constants import ACTION_SCHEMA_VERSION, OBS_DIM, OBS_SCHEMA_VERSION
from robots.mathscavator9000.side_canonicalization import validate_canonicalization_metadata

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = (
    ROOT
    / "datasets"
    / "mathscavator9000"
    / "curated"
    / "privileged_state"
    / "isaac_mimic_loading_cycles_500"
    / "isaac_mimic_loading_cycles_500.hdf5"
)
DEFAULT_OUTPUT = ROOT / "models" / "mathscavator9000" / "teacher_bc_transformer" / "runs"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train robomimic BC_Transformer_GMM on excavator HDF5 demos.")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--name", type=str, default="bc_xfmr_v4_direct")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--context_length", type=int, default=10)
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--steps_per_epoch", type=int, default=100)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--filter_key", type=str, default="train")
    parser.add_argument("--valid_key", type=str, default="valid")
    parser.add_argument("--cache_mode", type=str, default="all")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument(
        "--normalize_obs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Normalize observations (default: disabled because this robomimic build "
            "does not support normalization together with a validation split)."
        ),
    )
    parser.add_argument(
        "--supervise_all_steps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Supervise all transformer tokens instead of only the final token (default: enabled).",
    )
    parser.add_argument(
        "--return_sample_weight",
        type=float,
        default=1.0,
        help=(
            "Relative sampling probability for inferred RETURN-phase frames in "
            "the training split. Use 1.0 for uniform sampling."
        ),
    )
    parser.add_argument(
        "--allow_uncanonicalized",
        action="store_true",
        help="Allow a physical left/right dataset instead of requiring canonical-left arrays.",
    )
    parser.add_argument("--wandb", action="store_true")
    return parser


def build_config(args: argparse.Namespace):
    config = config_factory(algo_name="bc")
    with config.values_unlocked():
        config.experiment.name = str(args.name)
        config.experiment.validate = bool(args.valid_key)
        config.experiment.logging.terminal_output_to_txt = True
        config.experiment.logging.log_tb = True
        config.experiment.logging.log_wandb = bool(args.wandb)
        config.experiment.save.enabled = True
        config.experiment.save.every_n_epochs = int(args.save_every)
        config.experiment.save.on_best_validation = False
        config.experiment.save.on_best_rollout_return = False
        config.experiment.save.on_best_rollout_success_rate = False
        config.experiment.epoch_every_n_steps = int(args.steps_per_epoch)
        config.experiment.validation_epoch_every_n_steps = max(10, min(int(args.steps_per_epoch), 100))
        config.experiment.rollout.enabled = False
        config.experiment.render_video = False

        config.train.data = str(Path(args.dataset).resolve())
        config.train.output_dir = str(Path(args.output_dir).resolve())
        config.train.num_data_workers = int(args.num_workers)
        config.train.hdf5_cache_mode = str(args.cache_mode)
        config.train.hdf5_use_swmr = True
        config.train.hdf5_load_next_obs = False
        config.train.hdf5_normalize_obs = bool(args.normalize_obs)
        config.train.hdf5_filter_key = str(args.filter_key) if args.filter_key else None
        config.train.hdf5_validation_filter_key = str(args.valid_key) if args.valid_key else None
        config.train.frame_stack = int(args.context_length)
        config.train.seq_length = 1
        config.train.pad_frame_stack = True
        config.train.pad_seq_length = True
        config.train.dataset_keys = ("actions",)
        config.train.batch_size = int(args.batch_size)
        config.train.num_epochs = int(args.epochs)
        config.train.seed = int(args.seed)
        config.train.cuda = not str(args.device).lower().startswith("cpu")

        config.observation.modalities.obs.low_dim = ["flat"]
        config.observation.modalities.obs.rgb = []
        config.observation.modalities.obs.depth = []
        config.observation.modalities.obs.scan = []
        config.observation.modalities.goal.low_dim = []
        config.observation.modalities.goal.rgb = []
        config.observation.modalities.goal.depth = []
        config.observation.modalities.goal.scan = []

        config.algo.optim_params.policy.learning_rate.initial = float(args.lr)
        config.algo.actor_layer_dims = ()
        config.algo.gaussian.enabled = False
        config.algo.gmm.enabled = True
        config.algo.rnn.enabled = False
        config.algo.transformer.enabled = True
        config.algo.transformer.context_length = int(args.context_length)
        config.algo.transformer.embed_dim = int(args.embed_dim)
        config.algo.transformer.num_layers = int(args.num_layers)
        config.algo.transformer.num_heads = int(args.num_heads)
        config.algo.transformer.supervise_all_steps = bool(args.supervise_all_steps)
    with config.train.unlocked():
        # Custom provenance field consumed by this entry point's sampler.
        config.train.return_sample_weight = float(args.return_sample_weight)
    return config


def validate_args(args: argparse.Namespace) -> None:
    """Fail early on invalid training settings or dataset masks."""
    dataset = Path(args.dataset)
    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset}")
    for name in (
        "epochs",
        "save_every",
        "context_length",
        "embed_dim",
        "num_layers",
        "num_heads",
        "batch_size",
        "steps_per_epoch",
    ):
        validate_positive(f"--{name}", int(getattr(args, name)))
    validate_nonnegative("--num_workers", int(args.num_workers))
    validate_positive("--lr", float(args.lr))
    if float(args.return_sample_weight) < 1.0:
        raise ValueError("--return_sample_weight must be at least 1.0")
    if int(args.embed_dim) % int(args.num_heads) != 0:
        raise ValueError("--embed_dim must be divisible by --num_heads")
    if bool(args.normalize_obs) and bool(args.valid_key):
        raise ValueError(
            "This robomimic build cannot combine observation normalization with "
            "validation data. Use --no-normalize_obs to retain validation, or "
            '--valid_key "" to run a normalization-only ablation.'
        )

    with h5py.File(dataset, "r") as hdf5_file:
        data = hdf5_file.get("data")
        if data is None:
            raise ValueError(f"Dataset has no data group: {dataset}")
        schema_version = int(data.attrs.get("observation_schema_version", -1))
        if schema_version != OBS_SCHEMA_VERSION:
            raise ValueError(
                f"Dataset observation schema v{schema_version} does not match required v{OBS_SCHEMA_VERSION}: {dataset}"
            )
        action_schema_version = int(data.attrs.get("action_schema_version", -1))
        if action_schema_version != ACTION_SCHEMA_VERSION:
            raise ValueError(
                f"Dataset action schema v{action_schema_version} does not match required "
                f"v{ACTION_SCHEMA_VERSION}: {dataset}"
            )
        demos = sorted(name for name in data.keys() if str(name).startswith("demo_"))
        if not demos:
            raise ValueError(f"Dataset contains no demonstrations: {dataset}")
        first_shape = tuple(data[demos[0]]["obs/flat"].shape)
        if len(first_shape) != 2 or first_shape[1] != OBS_DIM:
            raise ValueError(f"Dataset observations must have {OBS_DIM} columns; got {first_shape}: {dataset}")
        if not bool(args.allow_uncanonicalized):
            metadata = {str(key): data.attrs[key] for key in data.attrs}
            try:
                validate_canonicalization_metadata(metadata)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Dataset is not a supported canonical-side dataset: {dataset}. "
                    "Run data_pipeline/mathscavator9000/transforms/canonicalize_side_dataset.py first, or pass "
                    "--allow_uncanonicalized for an intentional ablation."
                ) from exc
        masks = hdf5_file.get("mask")
        for option, key in (("--filter_key", args.filter_key), ("--valid_key", args.valid_key)):
            if key and (masks is None or key not in masks or len(masks[key]) == 0):
                raise ValueError(f"{option}={key!r} is missing or empty in {dataset}")


def main() -> None:
    args = _build_parser().parse_args()
    validate_args(args)
    if float(args.return_sample_weight) > 1.0:
        ReturnWeightedSequenceDataset.return_sample_weight = float(
            args.return_sample_weight
        )
        ReturnWeightedSequenceDataset.sampler_seed = int(args.seed)
        ReturnWeightedSequenceDataset.training_filter_key = str(args.filter_key)
        TrainUtils.SequenceDataset = ReturnWeightedSequenceDataset
    config = build_config(args)
    if args.device:
        device = torch.device(args.device)
    else:
        device = TorchUtils.get_torch_device(try_to_use_cuda=config.train.cuda)
    config.lock()
    train(config, device=device)


if __name__ == "__main__":
    main()
