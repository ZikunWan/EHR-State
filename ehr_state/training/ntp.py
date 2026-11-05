from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator, Sequence, Sized

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, Subset

from ehr_state.datasets.dataset import SEQUENCE_FIELDS as SEQUENCE_FIELDS
from ehr_state.datasets.dataset import ShardedTimelineSequences


class ShardedTargetIndex:
    """Resolve (sequence, time_start, time_end, target) rows in constant memory per target."""

    def __init__(self, sequences: ShardedTimelineSequences) -> None:
        self.sequences = sequences
        self.counts = (
            sequences.index["row_count"].to_numpy() - sequences.index["initial_count"].to_numpy()
        )
        self.ends = self.counts.cumsum(dtype=np.int64)
        self.last_index = -1
        self.last_sample: dict = {}

    def __len__(self) -> int:
        return int(self.ends[-1])

    def __getitem__(self, index: int) -> tuple[int, int, int, int]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        sequence = int(np.searchsorted(self.ends, index, side="right"))
        previous = int(self.ends[sequence - 1]) if sequence else 0
        target = index - previous + int(self.sequences.index.iloc[sequence]["initial_count"])
        if self.last_index != sequence:
            self.last_sample = self.sequences[sequence]
            self.last_index = sequence
        times = self.last_sample["times"]
        start = int(np.searchsorted(times, times[target], side="left"))
        end = int(np.searchsorted(times, times[target], side="right"))
        return sequence, start, end, target


class BlockShuffleSampler(Sampler[int]):
    """Shuffle bounded target blocks and their contents, partitioned across ranks.

    This deliberately uses block-local shuffling rather than a global randperm
    of hundreds of millions of targets. Every retained target occurs once per
    epoch, and ranks are disjoint. At most world_size-1 targets are dropped.
    """

    def __init__(
        self,
        dataset: Sized,
        *,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
        block_size: int = 4096,
    ) -> None:
        if not 0 <= rank < world_size or block_size < 1:
            raise ValueError("Invalid rank/world_size or block_size")
        self.size = len(dataset)
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.block_size, self.epoch = block_size, 0

    def __len__(self) -> int:
        return self.size // self.world_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        block_count = (self.size + self.block_size - 1) // self.block_size
        position, retained = 0, len(self) * self.world_size
        for block in rng.permutation(block_count):
            begin = int(block) * self.block_size
            values = rng.permutation(min(self.block_size, self.size - begin)) + begin
            offset = (self.rank - position) % self.world_size
            for local in range(offset, min(len(values), retained - position), self.world_size):
                yield int(values[local])
            position += len(values)
            if position >= retained:
                break


def build_target_index(
    sequences: list[dict],
    *,
    one_per_sequence: bool = False,
    seed: int = 0,
) -> torch.Tensor:
    """Index every event at every non-initial timestamp.

    Each row stores ``(sequence, time_start, time_end, target)``. Events at the
    target timestamp other than ``target`` are visible context; the selected
    target row is appended last and its clinical content is masked.
    """
    chunks: list[torch.Tensor] = []
    for sequence_index, sample in enumerate(sequences):
        times = sample["times"]
        targets: list[tuple[int, int, int, int]] = []
        start = 0
        while start < len(times):
            end = start + 1
            while end < len(times) and times[end] == times[start]:
                end += 1
            if start > 0:
                targets.extend((sequence_index, start, end, target) for target in range(start, end))
            start = end
        if one_per_sequence and targets:
            subject_id = sample.get("subject_id", sequence_index)
            digest = hashlib.sha256(f"{seed}:{subject_id}".encode()).digest()
            targets = [targets[int.from_bytes(digest[:8], "big") % len(targets)]]
        if targets:
            chunks.append(torch.tensor(targets, dtype=torch.int32))
    if not chunks:
        return torch.empty((0, 4), dtype=torch.int32)
    return torch.cat(chunks)


def _select(sample: dict, indices: list[int]) -> dict:
    missing = [field for field in SEQUENCE_FIELDS if field not in sample]
    if missing:
        raise KeyError(f"Encoded sequence is missing fields: {missing}")
    return {field: [sample[field][index] for index in indices] for field in SEQUENCE_FIELDS}


class NextTimePointDataset(Dataset):
    """Masked time-point prediction examples from encoded patient histories."""

    def __init__(
        self,
        sequences: Sequence[dict],
        max_events: int,
        *,
        one_per_sequence: bool = False,
        recent_events: int | None = None,
        seed: int = 0,
        targets: torch.Tensor | ShardedTargetIndex | None = None,
    ) -> None:
        if max_events < 2:
            raise ValueError("max_events must be at least 2")
        if recent_events is not None and not 0 <= recent_events < max_events:
            raise ValueError("recent_events must be in [0, max_events)")
        self.sequences = sequences
        self.max_events = int(max_events)
        self.recent_events = recent_events
        self.seed = int(seed)
        self.epoch = 0
        self.targets = (
            build_target_index(
                sequences,
                one_per_sequence=one_per_sequence,
                seed=seed,
            )
            if targets is None
            else targets
            if isinstance(targets, ShardedTargetIndex)
            else torch.as_tensor(targets, dtype=torch.int32)
        )
        if isinstance(self.targets, torch.Tensor) and (
            self.targets.ndim != 2 or self.targets.size(1) != 4
        ):
            raise ValueError("targets must have shape [N, 4]")
        if not len(self.targets):
            raise ValueError("No non-initial time-point target was found")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.targets)

    def sample_length(self, index: int) -> int:
        """Exact cropped length, including same-time peers and the masked target."""
        return min(self.max_events, int(self.targets[index][2]))

    def _history(self, end: int, capacity: int, sequence_index: int, target: int) -> list[int]:
        if capacity == 0:
            return []
        history = list(range(end))
        if len(history) <= capacity:
            return history
        if self.recent_events is None:
            return history[-capacity:]
        recent_count = min(self.recent_events, capacity)
        recent = history[-recent_count:] if recent_count else []
        older = history[:-recent_count] if recent_count else history
        rng = random.Random(f"{self.seed}:{self.epoch}:{sequence_index}:{target}")
        sampled = sorted(rng.sample(older, capacity - recent_count))
        return sampled + recent

    def __getitem__(self, index: int) -> dict:
        sequence_index, start, end, target = map(int, self.targets[index])
        sample = self.sequences[sequence_index]
        same_time = [row for row in range(start, end) if row != target]
        same_time = same_time[-(self.max_events - 1) :]
        history_capacity = self.max_events - len(same_time) - 1
        indices = self._history(start, history_capacity, sequence_index, target)
        indices.extend(same_time)
        indices.append(target)
        result = _select(sample, indices)
        result["target_mask"] = [False] * (len(indices) - 1) + [True]
        result["target_event_id"] = int(sample["event_ids"][target])
        result["target_delta_time"] = max(
            0.0,
            float(sample["times"][target]) - float(sample["times"][start - 1]),
        )
        return result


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
        seed: int = 0,
        recent_events: int | None = None,
        time_unit: str = "days",
    ) -> None:
        if max_events < 1 or recent_events is not None:
            raise ValueError("Causal windows require max_events > 0 and no history resampling")
        if time_unit not in {"days", "hours"}:
            raise ValueError("Causal time targets require days or hours")
        self.time_unit = time_unit
        self.sequences = sequences
        self.max_events = max_events
        lengths = (
            sequences.index["row_count"].to_numpy(dtype=np.int64)
            if isinstance(sequences, ShardedTimelineSequences)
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
            if isinstance(sequences, ShardedTimelineSequences)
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


class ShardedNextTimePointDataset(NextTimePointDataset):
    """Apply the standard NTP sampling rule to a compact sharded target index."""

    def __init__(
        self,
        sequences: ShardedTimelineSequences,
        max_events: int,
        *,
        recent_events: int | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(
            sequences,
            max_events,
            recent_events=recent_events,
            seed=seed,
            targets=ShardedTargetIndex(sequences),
        )


def collate_sequences(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Pad encoded histories and preserve NTP target metadata when present."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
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
        for row, sample in enumerate(batch):
            values = torch.as_tensor(sample["next_event_ids"], dtype=torch.long)
            if len(values) != len(sample["event_ids"]):
                raise ValueError("Each causal input position requires one next-event label")
            if sample.get("target_weight", 1.0):
                labels[row, : len(values)] = values
        result["next_event_ids"] = labels
        if "next_delta_times" in batch[0]:
            intervals = torch.zeros(len(batch), max_length, dtype=torch.float32)
            for row, sample in enumerate(batch):
                values = torch.as_tensor(sample["next_delta_times"], dtype=torch.float32)
                if len(values) != len(sample["event_ids"]):
                    raise ValueError("Each causal input requires one next-event interval")
                intervals[row, : len(values)] = values
            result["next_delta_times"] = intervals
    if "batch_plan" in batch[0]:
        plan = batch[0]["batch_plan"]
        if any(sample.get("batch_plan") != plan for sample in batch):
            raise ValueError("A batch must belong to one planned micro-batch")
        result["batch_plan"] = torch.tensor(plan, dtype=torch.long)
        result["target_weights"] = torch.tensor(
            [sample["target_weight"] for sample in batch], dtype=torch.float32
        )
    if "target_mask" in batch[0]:
        target_mask = torch.zeros(len(batch), max_length, dtype=torch.bool)
        for row, sample in enumerate(batch):
            values = torch.as_tensor(sample["target_mask"], dtype=torch.bool)
            target_mask[row, : values.numel()] = values
        result["target_mask"] = target_mask
        result["target_event_ids"] = torch.tensor(
            [sample["target_event_id"] for sample in batch],
            dtype=torch.long,
        )
        result["target_delta_times"] = torch.tensor(
            [sample["target_delta_time"] for sample in batch],
            dtype=torch.float32,
        )
    return result


def collate_packed_sequences(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Concatenate causal windows and retain their independent attention boundaries."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    if "next_event_ids" not in batch[0] or "batch_plan" not in batch[0]:
        raise ValueError("Packed collation requires planned causal-window samples")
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
    labels = []
    for sample in batch:
        values = torch.as_tensor(sample["next_event_ids"], dtype=torch.long)
        if len(values) != len(sample["event_ids"]):
            raise ValueError("Each causal input position requires one next-event label")
        if not sample.get("target_weight", 1.0):
            values = torch.full_like(values, -100)
        labels.append(values)
    result["next_event_ids"] = torch.cat(labels).unsqueeze(0)
    if "next_delta_times" in batch[0]:
        intervals = [torch.as_tensor(s["next_delta_times"], dtype=torch.float32) for s in batch]
        if any(len(values) != int(length) for values, length in zip(intervals, lengths, strict=True)):
            raise ValueError("Each causal input requires one next-event interval")
        result["next_delta_times"] = torch.cat(intervals).unsqueeze(0)
    if "dataset_id" in batch[0]:
        result["dataset_ids"] = torch.tensor([sample["dataset_id"] for sample in batch])
    plan = batch[0]["batch_plan"]
    if any(sample["batch_plan"] != plan for sample in batch):
        raise ValueError("A batch must belong to one planned micro-batch")
    result["batch_plan"] = torch.tensor(plan, dtype=torch.long)
    result["target_weights"] = torch.tensor(
        [sample["target_weight"] for sample in batch], dtype=torch.float32
    )
    return result


__all__ = [
    "NextTimePointDataset",
    "ShardedNextTimePointDataset",
    "SEQUENCE_FIELDS",
    "build_target_index",
    "collate_packed_sequences",
    "collate_sequences",
]
