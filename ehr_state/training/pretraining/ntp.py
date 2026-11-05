from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from ehr_state.datasets.mimic_iv.dataset import SEQUENCE_FIELDS as SEQUENCE_FIELDS
from ehr_state.datasets.mimic_iv.dataset import ParquetSequenceStore


class NTPSubset(Subset):
    """A fixed validation subset retaining the sampler's length/epoch contract."""

    def sample_length(self, index: int) -> int:
        return self.dataset.sample_length(int(self.indices[index]))

    def set_epoch(self, epoch: int) -> None:
        self.dataset.set_epoch(epoch)


class CausalWindowDataset(Dataset):
    """Left-shift NTP within encounter windows, with no future time/content input.

    Each input has at most max_events positions and a separate next-event label
    at each position. Consecutive windows overlap by one raw event (the preceding
    window's final label), so every adjacent pair occurs exactly once per epoch.
    Cached event order, including timestamp ties, is preserved. Singleton
    encounters have no next-event label and are excluded.
    """

    def __init__(
        self,
        sequences: Sequence[dict],
        max_events: int,
        *,
        time_unit: str = "days",
    ) -> None:
        if max_events < 1:
            raise ValueError("Causal windows require max_events > 0")
        if time_unit not in {"days", "hours"}:
            raise ValueError("Causal time targets require days or hours")
        self.time_unit = time_unit
        self.sequences = sequences
        self.max_events = max_events
        lengths = (
            sequences.index["row_count"].to_numpy(dtype=np.int64)
            if isinstance(sequences, ParquetSequenceStore)
            else np.asarray([len(row["event_ids"]) for row in sequences], dtype=np.int64)
        )
        counts = (np.maximum(lengths - 1, 0) + max_events - 1) // max_events
        self.rows = np.repeat(np.arange(len(lengths)), counts)
        ends = np.cumsum(counts)
        starts = np.repeat(ends - counts, counts)
        self.offsets = (np.arange(len(self.rows)) - starts) * max_events
        self.lengths = np.minimum(max_events, lengths[self.rows] - self.offsets - 1)
        sources = (
            sequences.index["dataset"].to_numpy()
            if isinstance(sequences, ParquetSequenceStore)
            else np.asarray([row.get("dataset", "unknown") for row in sequences])
        )
        self.dataset_names = sorted(set(sources.tolist()))
        self.dataset_ids = np.searchsorted(self.dataset_names, sources)[self.rows]
        if not len(self.rows):
            raise ValueError("No adjacent event pairs found")

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        """Windows are deterministic; only the sampler changes epoch ordering."""

    def sample_length(self, index: int) -> int:
        return int(self.lengths[index])

    def __getitem__(self, index: int) -> dict:
        sample = self.sequences[int(self.rows[index])]
        start = int(self.offsets[index])
        end = start + self.sample_length(index)
        result = {field: sample[field][start:end] for field in SEQUENCE_FIELDS}
        result["next_event_ids"] = sample["event_ids"][start + 1 : end + 1]
        # Difference before collation casts attained ages to float32: at old ages,
        # float32 subtraction can erase real sub-minute event intervals.
        times = np.asarray(sample["times"][start : end + 1], dtype=np.float64)
        intervals = np.diff(times) / (24.0 if self.time_unit == "hours" else 1.0)
        if not np.isfinite(intervals).all() or (intervals < 0).any():
            raise ValueError("Next-event intervals must be finite and nonnegative")
        result["next_delta_times"] = intervals
        result["dataset_id"] = int(self.dataset_ids[index])
        return result


def _aligned_targets(batch: list[dict], field: str, dtype: torch.dtype) -> list[torch.Tensor]:
    targets = [torch.as_tensor(sample[field], dtype=dtype) for sample in batch]
    if any(
        len(values) != len(sample["event_ids"])
        for sample, values in zip(batch, targets, strict=True)
    ):
        raise ValueError(f"{field} must contain one target per causal input position")
    return targets


def _batch_plan(batch: list[dict]) -> dict[str, torch.Tensor]:
    plan = batch[0]["batch_plan"]
    if any(sample["batch_plan"] != plan for sample in batch[1:]):
        raise ValueError("A batch must belong to one planned micro-batch")
    return {
        "batch_plan": torch.tensor(plan, dtype=torch.long),
        "target_weights": torch.tensor(
            [sample["target_weight"] for sample in batch], dtype=torch.float32
        ),
    }


def collate_sequences(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Pad encoded histories and preserve NTP target metadata when present."""
    max_length = max(len(sample["event_ids"]) for sample in batch)
    result: dict[str, torch.Tensor] = {}
    integer_fields = ("event_ids", "item_ids", "unit_ids", "value_text_ids", "type_ids")
    float_fields = ("times", "numeric_values", "numeric_mask")
    for field in integer_fields:
        values = torch.zeros(len(batch), max_length, dtype=torch.long)
        for row, sample in enumerate(batch):
            sample_values = torch.as_tensor(sample[field], dtype=torch.long)
            values[row, : sample_values.numel()] = sample_values
        result[field] = values
    for field in float_fields:
        values = torch.zeros(len(batch), max_length, dtype=torch.float32)
        for row, sample in enumerate(batch):
            sample_values = torch.as_tensor(sample[field], dtype=torch.float32)
            values[row, : sample_values.numel()] = sample_values
        result[field] = values
    result["seq_mask"] = result["event_ids"].ne(0)
    if "dataset_id" in batch[0]:
        result["dataset_ids"] = torch.tensor([sample["dataset_id"] for sample in batch])
    if "next_event_ids" in batch[0]:
        labels = torch.full((len(batch), max_length), -100, dtype=torch.long)
        for row, values in enumerate(_aligned_targets(batch, "next_event_ids", torch.long)):
            if batch[row].get("target_weight", 1.0):
                labels[row, : len(values)] = values
        result["next_event_ids"] = labels
        if "next_delta_times" in batch[0]:
            intervals = torch.zeros(len(batch), max_length, dtype=torch.float32)
            targets = _aligned_targets(batch, "next_delta_times", torch.float32)
            for row, values in enumerate(targets):
                intervals[row, : len(values)] = values
            result["next_delta_times"] = intervals
    if "batch_plan" in batch[0]:
        result.update(_batch_plan(batch))
    return result


def collate_packed_sequences(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Concatenate causal windows and retain their independent attention boundaries."""
    lengths = torch.tensor([len(sample["event_ids"]) for sample in batch], dtype=torch.long)
    integer_fields = ("event_ids", "item_ids", "unit_ids", "value_text_ids", "type_ids")
    float_fields = ("times", "numeric_values", "numeric_mask")
    result: dict[str, torch.Tensor] = {}
    for field in integer_fields:
        result[field] = torch.cat(
            [torch.as_tensor(sample[field], dtype=torch.long) for sample in batch]
        ).unsqueeze(0)
    for field in float_fields:
        result[field] = torch.cat(
            [torch.as_tensor(sample[field], dtype=torch.float32) for sample in batch]
        ).unsqueeze(0)
    result["seq_mask"] = torch.ones_like(result["event_ids"], dtype=torch.bool)
    result["sequence_lengths"] = lengths
    result["cu_seqlens"] = torch.cat(
        (torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).to(torch.int32))
    )
    result["packed_max_seqlen"] = lengths.max().to(torch.int32)
    result["sample_ids"] = torch.repeat_interleave(
        torch.arange(len(batch), dtype=torch.long), lengths
    ).unsqueeze(0)
    labels = [
        values if sample.get("target_weight", 1.0) else torch.full_like(values, -100)
        for sample, values in zip(
            batch, _aligned_targets(batch, "next_event_ids", torch.long), strict=True
        )
    ]
    result["next_event_ids"] = torch.cat(labels).unsqueeze(0)
    if "next_delta_times" in batch[0]:
        intervals = _aligned_targets(batch, "next_delta_times", torch.float32)
        result["next_delta_times"] = torch.cat(intervals).unsqueeze(0)
    if "dataset_id" in batch[0]:
        result["dataset_ids"] = torch.tensor([sample["dataset_id"] for sample in batch])
    result.update(_batch_plan(batch))
    return result


__all__ = [
    "SEQUENCE_FIELDS",
    "collate_packed_sequences",
    "collate_sequences",
]
