"""Robomimic dataset sampler with modest RETURN-phase oversampling."""

from __future__ import annotations

import h5py
import numpy as np
import torch
from robomimic.utils.dataset import SequenceDataset

from data_pipeline.mathscavator9000.contracts.subtasks import infer_cycle_phases


class ReturnWeightedSequenceDataset(SequenceDataset):
    """Give RETURN control frames extra probability in the training sampler."""

    return_sample_weight = 1.0
    sampler_seed = 0
    training_filter_key = "train"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sample_weights: torch.Tensor | None = None
        self._return_samples = 0
        if (
            float(self.return_sample_weight) > 1.0
            and str(self.filter_by_attribute) == str(self.training_filter_key)
        ):
            self._sample_weights = self._build_sample_weights()

    def _build_sample_weights(self) -> torch.Tensor:
        weights = np.ones(len(self), dtype=np.float64)
        return_samples = 0
        with h5py.File(self.hdf5_path, "r") as hdf5_file:
            for demo_name in self.demos:
                group = hdf5_file[f"data/{demo_name}"]
                joint_pos = np.asarray(group["joint_pos"], dtype=np.float32)
                phases, _ = infer_cycle_phases(
                    np.asarray(group["load"]),
                    np.asarray(group["in_bed"]),
                    np.asarray(group["bucket_mass_kg"], dtype=np.float32),
                    joint_pos[:, 0],
                    joint_pos[:, 3],
                )
                start = int(self._demo_id_to_start_indices[demo_name])
                demo_sequences = sum(
                    self._index_to_demo_id[index] == demo_name
                    for index in range(start, min(start + len(phases), len(self)))
                )
                for offset, phase in enumerate(phases[:demo_sequences]):
                    if phase == "RETURN":
                        weights[start + offset] = float(self.return_sample_weight)
                        return_samples += 1
        self._return_samples = int(return_samples)
        return torch.as_tensor(weights, dtype=torch.double)

    def get_dataset_sampler(self):
        if self._sample_weights is None:
            return None
        raw_fraction = self._return_samples / max(len(self), 1)
        weighted_fraction = (
            self._return_samples * float(self.return_sample_weight)
            / float(self._sample_weights.sum())
        )
        print(
            "[return-sampler] "
            f"frames={self._return_samples}/{len(self)} "
            f"raw={100.0 * raw_fraction:.1f}% "
            f"weight={float(self.return_sample_weight):.2f} "
            f"effective={100.0 * weighted_fraction:.1f}%",
            flush=True,
        )
        generator = torch.Generator()
        generator.manual_seed(int(self.sampler_seed))
        return torch.utils.data.WeightedRandomSampler(
            self._sample_weights,
            num_samples=len(self._sample_weights),
            replacement=True,
            generator=generator,
        )
