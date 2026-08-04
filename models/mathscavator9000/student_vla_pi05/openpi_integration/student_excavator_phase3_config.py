"""Phase 3: fresh pi0.5-base training on the 525-episode union.

Earlier experiments fine-tuned clearance, bed-centering, and return-recovery
datasets in sequence. This selected configuration starts from untouched
pi0.5-base and mixes those behaviors into one dataset to reduce forgetting.

The RTX 5090 training profile uses an effective batch of four, streamed as four
batch-1 forward/backward passes. Streaming is important: placing all
microbatches in one compiled graph exceeded 32 GB because XLA retained their
activations. EMA is disabled so it does not keep a second full parameter tree
resident during LoRA training.

Accumulation is selected through ``OPENPI_GRAD_ACCUM`` rather than a custom
``TrainConfig`` field, which keeps the pinned upstream dataclass unchanged.
The selected run used batch 4, accumulation 4, and therefore microbatch 1.
"""

from __future__ import annotations

import dataclasses
import pathlib

import openpi.models.pi0_config as pi0_config
import openpi.policies.student_excavator_phase3_policy as phase3_policy
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms
from typing_extensions import override

REPO_ID = "local/student_excavator_pi05_phase3_union525"

# 125,000 unique training frames.
TRAIN_FRAMES = 125_000
# Sized to a 3-4 hour budget on one RTX 5090.
#
# Wall clock is set by total samples, not by how they are grouped: every
# microbatch is one forward/backward pass. At the measured ~6 samples/s,
# 80,000 samples is ~3.7 h.
#
# 20,000 steps x batch 4 keeps the exact step count gen2 used to produce a
# working model from pi0.5 base, while giving 4x less gradient noise and 4x the
# samples. Batch 32 would have bought 32x less noise but only 2,500 steps -- of
# which just 1,500 sit past warmup, with no evidence that is enough to move a
# fresh LoRA off the base weights.
EFFECTIVE_BATCH = 4
NUM_TRAIN_STEPS = 20_000
TOTAL_SAMPLES = NUM_TRAIN_STEPS * EFFECTIVE_BATCH
# 0.64 -- deliberately under one pass. Still ~4x the samples of the largest
# prior run (gen1, 20,000) and 16x the most recent (gen4, 5,000), over 2.8x
# more unique data. Raise to >=1 epoch by budgeting 125,000 samples (~5.8 h).
EPOCHS = TOTAL_SAMPLES / TRAIN_FRAMES

# Retain the upstream-compatible 5,000-step grid while writing checkpoints
# every 1,000 steps. Candidate checkpoints can be copied out for evaluation
# before the next save prunes them; checkpoint 17,000 was preserved this way.
KEEP_PERIOD = 5_000


def get_student_excavator_phase3_configs():
    from openpi.training.config import (
        DataConfig,
        DataConfigFactory,
        ModelTransformFactory,
        TrainConfig,
    )

    @dataclasses.dataclass(frozen=True)
    class _Phase3DataConfig(DataConfigFactory):
        @override
        def create(self, assets_dirs: pathlib.Path, model_config) -> DataConfig:
            repack = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "observation/image": "image",
                            "observation/image_left": "image_left",
                            "observation/image_right": "image_right",
                            "observation/state": "state",
                            "actions": "actions",
                            "prompt": "prompt",
                        }
                    )
                ]
            )
            data_transforms = _transforms.Group(
                inputs=[phase3_policy.StudentExcavatorPhase3Inputs(model_type=model_config.model_type)],
                outputs=[phase3_policy.StudentExcavatorPhase3Outputs()],
            )
            return dataclasses.replace(
                self.create_base_config(assets_dirs, model_config),
                repack_transforms=repack,
                data_transforms=data_transforms,
                model_transforms=ModelTransformFactory()(model_config),
            )

    model = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=16,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    return [
        TrainConfig(
            name="pi05_student_excavator_phase3_lora",
            model=model,
            data=_Phase3DataConfig(
                repo_id=REPO_ID,
                base_config=DataConfig(prompt_from_task=True),
            ),
            # Effective optimizer batch. The trainer splits this into four
            # microbatches of one when OPENPI_GRAD_ACCUM=4.
            batch_size=EFFECTIVE_BATCH,
            num_workers=4,
            # Same 1,000-step warmup and 20,000-step horizon gen2 used, so the
            # schedule shape is comparable. Peak doubled from its 2.5e-5:
            # sqrt(4) scaling for an effective batch of 4, which is the safer
            # convention for Adam than scaling linearly.
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1_000,
                peak_lr=5.0e-5,
                decay_steps=NUM_TRAIN_STEPS,
                decay_lr=5.0e-6,
            ),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            # The untouched foundation checkpoint, not any prior excavator or
            # student checkpoint.
            weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
            freeze_filter=model.get_freeze_filter(),
            ema_decay=None,
            num_train_steps=NUM_TRAIN_STEPS,
            # Save every 1,000 so a crash costs at most 1,000 steps while
            # upstream OpenPI retains the 5,000-step grid.
            save_interval=1_000,
            keep_period=KEEP_PERIOD,
            wandb_enabled=False,
            policy_metadata={
                "embodiment": "excavator_4dof",
                "control_hz": 10,
                "physical_action_dims": 4,
                "action_semantics": ("normalized_direct_joint_rate_physical_machine_frame"),
                "state_dims": 21,
                "clearance_feature": ("lidar_fk_estimated_bucket_low_clearance_div_4m"),
                "bed_xy_features": [
                    "estimated_bed_center_minus_bucket_x_div_10m",
                    "estimated_bed_center_minus_bucket_y_div_10m",
                ],
                "visual_streams": [
                    "cab_front_rgb",
                    "cab_left_rgb",
                    "cab_right_rgb",
                ],
                "dataset": REPO_ID,
                "dataset_mix": {
                    "clean_teacher": 376,
                    "general_recovery": 29,
                    "bed_centering_recovery": 48,
                    "high_clearance_recovery": 29,
                    "return_stall_recovery": 14,
                    "height_xy_mixed_recovery": 4,
                },
                "train_episodes": 500,
                "train_frames": TRAIN_FRAMES,
                "held_out_episodes": 25,
                "effective_batch": EFFECTIVE_BATCH,
                "epochs": round(EPOCHS, 2),
                "total_samples": TOTAL_SAMPLES,
                "episode_selection": ("mass>=700kg, carry-start spill<20%, return complete, zero collisions"),
                "initialization": "pi05_base (fresh, not a fine-tune chain)",
                "language_scope": "single-task paraphrase pilot",
            },
        )
    ]
