"""Offline multimodal BC-Transformer-GMM trainer for the perception student."""

from __future__ import annotations

import argparse
import copy
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch
from robomimic.config import config_factory
from robomimic.scripts.train import train
from robomimic.utils import file_utils as FileUtils
from robomimic.utils import torch_utils as TorchUtils
from robomimic.utils import train_utils as TrainUtils

# Registration must happen before Robomimic constructs networks or reloads a
# serialized config.
from models.mathscavator9000.student_bc_transformer import robomimic_extensions as _extensions  # noqa: F401
from models.mathscavator9000.student_bc_transformer.contracts import (
    DEFAULT_OUTPUT,
    DEFAULT_TRAINING_DATASET,
)
from models.mathscavator9000.student_bc_transformer.dataset_contracts import (
    TrainingDatasetInfo,
    validate_training_dataset,
)
from models.mathscavator9000.student_bc_transformer.return_weighted_dataset import (
    StudentReturnWeightedSequenceDataset,
)

ALL_MODALITIES = ("proprio", "rgb", "depth", "scan")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a perception student from privileged-teacher demonstrations."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_TRAINING_DATASET))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--name", default="student_rgbd_lidar_color_crop")
    parser.add_argument(
        "--modalities",
        default="proprio,rgb,depth,scan",
        help="Comma-separated subset of proprio,rgb,depth,scan.",
    )
    parser.add_argument(
        "--rgb_augmentation",
        choices=("none", "crop", "color_crop"),
        default="color_crop",
    )
    parser.add_argument("--crop_height", type=int, default=176)
    parser.add_argument("--crop_width", type=int, default=304)
    parser.add_argument("--range_augmentation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--range_noise_std", type=float, default=0.005)
    parser.add_argument("--range_dropout_prob", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=1800)
    parser.add_argument("--steps_per_epoch", type=int, default=100)
    parser.add_argument("--validation_steps", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--context_length", type=int, default=10)
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--gmm_modes", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--return_sample_weight",
        type=float,
        default=1.5,
        help="Relative training probability for inferred RETURN-phase frames.",
    )
    parser.add_argument("--filter_key", default="train")
    parser.add_argument("--valid_key", default="valid")
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--wandb", action="store_true")
    return parser


def parse_modalities(value: str) -> tuple[str, ...]:
    modalities = tuple(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    unknown = sorted(set(modalities) - set(ALL_MODALITIES))
    if not modalities or unknown:
        raise ValueError(
            f"--modalities must be a non-empty subset of {ALL_MODALITIES}; "
            f"got {modalities}, unknown={unknown}"
        )
    return modalities


def _configure_rgb_encoder(config, args: argparse.Namespace) -> None:
    encoder = config.observation.encoder.rgb
    encoder.core_class = "VisualCore"
    encoder.core_kwargs.feature_dimension = 64
    encoder.core_kwargs.backbone_class = "ResNet18Conv"
    encoder.core_kwargs.backbone_kwargs.pretrained = False
    encoder.core_kwargs.backbone_kwargs.input_coord_conv = False
    encoder.core_kwargs.pool_class = "SpatialSoftmax"
    encoder.core_kwargs.pool_kwargs.num_kp = 32
    if args.rgb_augmentation == "crop":
        encoder.obs_randomizer_class = "CropRandomizer"
        encoder.obs_randomizer_kwargs.crop_height = int(args.crop_height)
        encoder.obs_randomizer_kwargs.crop_width = int(args.crop_width)
        encoder.obs_randomizer_kwargs.num_crops = 1
        encoder.obs_randomizer_kwargs.pos_enc = False
    elif args.rgb_augmentation == "color_crop":
        encoder.obs_randomizer_class = "ColorCropRandomizer"
        encoder.obs_randomizer_kwargs.crop_height = int(args.crop_height)
        encoder.obs_randomizer_kwargs.crop_width = int(args.crop_width)
        encoder.obs_randomizer_kwargs.num_crops = 1
        encoder.obs_randomizer_kwargs.pos_enc = False
        encoder.obs_randomizer_kwargs.brightness = 0.4
        encoder.obs_randomizer_kwargs.contrast = 0.4
        encoder.obs_randomizer_kwargs.saturation = 0.4
        encoder.obs_randomizer_kwargs.hue = 0.08
        encoder.obs_randomizer_kwargs.num_samples = 1


def _configure_range_encoder(config, args: argparse.Namespace) -> None:
    encoder = config.observation.encoder.scan
    encoder.core_class = "RangeImageCore"
    encoder.core_kwargs.channels = [16, 32, 64]
    encoder.core_kwargs.feature_dimension = 64
    if bool(args.range_augmentation):
        encoder.obs_randomizer_class = "RangeImageRandomizer"
        encoder.obs_randomizer_kwargs.noise_std = float(args.range_noise_std)
        encoder.obs_randomizer_kwargs.dropout_prob = float(args.range_dropout_prob)


def build_config(
    args: argparse.Namespace,
    modalities: tuple[str, ...],
    dataset_info: TrainingDatasetInfo,
):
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
        config.experiment.validation_epoch_every_n_steps = int(args.validation_steps)
        config.experiment.rollout.enabled = False
        config.experiment.render_video = False

        config.train.data = str(Path(args.dataset).resolve())
        config.train.output_dir = str(Path(args.output_dir).resolve())
        config.train.num_data_workers = int(args.num_workers)
        config.train.hdf5_cache_mode = "low_dim"
        config.train.hdf5_use_swmr = True
        config.train.hdf5_load_next_obs = False
        config.train.hdf5_normalize_obs = False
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

        config.observation.modalities.obs.low_dim = ["proprio"] if "proprio" in modalities else []
        config.observation.modalities.obs.rgb = ["rgb"] if "rgb" in modalities else []
        # Depth is already CHW with a validity channel, so both range images
        # use the identity-processing scan modality and the same encoder class.
        config.observation.modalities.obs.depth = []
        config.observation.modalities.obs.scan = [
            key for key in ("depth", "scan") if key in modalities
        ]
        config.observation.modalities.goal.low_dim = []
        config.observation.modalities.goal.rgb = []
        config.observation.modalities.goal.depth = []
        config.observation.modalities.goal.scan = []

        _configure_rgb_encoder(config, args)
        _configure_range_encoder(config, args)

        config.algo.optim_params.policy.learning_rate.initial = float(args.lr)
        config.algo.actor_layer_dims = ()
        config.algo.gaussian.enabled = False
        config.algo.gmm.enabled = True
        config.algo.gmm.num_modes = int(args.gmm_modes)
        config.algo.rnn.enabled = False
        config.algo.transformer.enabled = True
        config.algo.transformer.context_length = int(args.context_length)
        config.algo.transformer.embed_dim = int(args.embed_dim)
        config.algo.transformer.num_layers = int(args.num_layers)
        config.algo.transformer.num_heads = int(args.num_heads)
        config.algo.transformer.supervise_all_steps = True
    with config.train.unlocked():
        config.train.return_sample_weight = float(args.return_sample_weight)
        config.train.dataset_contract = str(dataset_info.contract)
        config.train.dataset_contract_metadata = dict(dataset_info.checkpoint_metadata)
    return config


def validate_args(args: argparse.Namespace) -> tuple[tuple[str, ...], TrainingDatasetInfo]:
    modalities = parse_modalities(args.modalities)
    dataset_info = validate_training_dataset(
        args.dataset,
        modalities=modalities,
        train_key=args.filter_key,
        valid_key=args.valid_key,
    )
    for name in (
        "epochs",
        "steps_per_epoch",
        "validation_steps",
        "batch_size",
        "context_length",
        "embed_dim",
        "num_layers",
        "num_heads",
        "gmm_modes",
        "save_every",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name} must be positive")
    if int(args.embed_dim) % int(args.num_heads):
        raise ValueError("--embed_dim must be divisible by --num_heads")
    if int(args.num_workers) < 0:
        raise ValueError("--num_workers cannot be negative")
    if float(args.lr) <= 0.0:
        raise ValueError("--lr must be positive")
    if float(args.return_sample_weight) < 1.0:
        raise ValueError("--return_sample_weight must be at least 1.0")
    return modalities, dataset_info


@contextmanager
def _robomimic_environment_metadata(
    dataset: str | Path,
    dataset_info: TrainingDatasetInfo,
) -> Iterator[None]:
    """Supply missing Phase-3 env metadata without mutating the source HDF5."""

    if not dataset_info.synthetic_env_metadata:
        yield
        return

    target = Path(dataset).resolve()
    original = FileUtils.get_env_metadata_from_dataset

    def compatible_metadata(dataset_path):
        if Path(dataset_path).resolve() == target:
            return copy.deepcopy(dataset_info.env_metadata)
        return original(dataset_path)

    FileUtils.get_env_metadata_from_dataset = compatible_metadata
    try:
        yield
    finally:
        FileUtils.get_env_metadata_from_dataset = original


def main() -> None:
    args = _build_parser().parse_args()
    modalities, dataset_info = validate_args(args)
    if float(args.return_sample_weight) > 1.0:
        StudentReturnWeightedSequenceDataset.return_sample_weight = float(
            args.return_sample_weight
        )
        StudentReturnWeightedSequenceDataset.sampler_seed = int(args.seed)
        StudentReturnWeightedSequenceDataset.training_filter_key = str(args.filter_key)
        TrainUtils.SequenceDataset = StudentReturnWeightedSequenceDataset
    config = build_config(args, modalities, dataset_info)
    device = (
        torch.device(args.device)
        if args.device
        else TorchUtils.get_torch_device(try_to_use_cuda=config.train.cuda)
    )
    print(
        f"[student-train] dataset={Path(args.dataset).resolve()} "
        f"modalities={modalities} rgb_aug={args.rgb_augmentation} "
        f"range_aug={bool(args.range_augmentation)} "
        f"return_weight={float(args.return_sample_weight):.2f} "
        f"validation_steps={int(args.validation_steps)} "
        f"contract={dataset_info.contract} "
        f"demos={dataset_info.num_demos} frames={dataset_info.total_steps} "
        f"device={device}",
        flush=True,
    )
    config.lock()
    with _robomimic_environment_metadata(args.dataset, dataset_info):
        train(config, device=device)


if __name__ == "__main__":
    main()
