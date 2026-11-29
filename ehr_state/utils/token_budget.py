"""Deterministic, padding-aware NTP batches with fixed global target windows."""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple, Protocol

import numpy as np
from torch.utils.data import Dataset


class LengthIndexedDataset(Protocol):
    """Sampling needs lengths, not decoded sample contents."""

    def __len__(self) -> int: ...

    def sample_length(self, index: int) -> int: ...


class BatchPlan(NamedTuple):
    """All samples in a micro-batch share this optimizer-window identity."""

    epoch: int
    update: int
    micro: int
    micros: int
    global_targets: int


class PlannedIndex(NamedTuple):
    index: int
    plan: BatchPlan
    valid: bool = True
    target_start: int = 0
    target_stop: int | None = None


class PlannedDataset(Dataset):
    """Carry epoch and update metadata through asynchronous DataLoader workers."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, key: PlannedIndex) -> dict:
        # Epoch travels with the request; prefetch cannot accidentally use a
        # newer epoch's history seed for an older batch.
        self.dataset.set_epoch(key.plan.epoch)
        sample = self.dataset[key.index]
        if key.target_stop is not None:
            labels = np.array(sample["next_event_ids"], copy=True)
            labels[: key.target_start] = -100
            labels[key.target_stop :] = -100
            sample = {**sample, "next_event_ids": labels}
        return {**sample, "batch_plan": key.plan, "target_weight": float(key.valid)}


class TargetSpanDataset(LengthIndexedDataset, Protocol):
    """A full causal context with a contiguous interval of supervised positions."""

    def target_bounds(self, index: int) -> tuple[int, int]: ...


class ExactTargetSampler:
    """Plan exact event-target updates independently of data-parallel world size.

    Context windows stay intact. Only loss labels are masked when an optimizer
    or rank boundary falls inside a window. Every selected label occurs once
    per epoch. Empty ranks perform a zero-weight forward, preserving collective
    order even when the number of GPUs exceeds the number of context windows.
    """

    def __init__(
        self,
        dataset: TargetSpanDataset,
        *,
        global_targets: int,
        max_tokens: int,
        max_samples: int,
        world_size: int,
        rank: int,
        seed: int,
    ) -> None:
        if min(global_targets, max_tokens, max_samples, world_size) < 1:
            raise ValueError("Exact target and physical batch budgets must be positive")
        if not 0 <= rank < world_size:
            raise ValueError("Invalid data-parallel rank")
        self.dataset = dataset
        self.global_targets = global_targets
        self.max_tokens = max_tokens
        self.max_samples = max_samples
        self.world_size = world_size
        self.rank = rank
        self.seed = seed
        self.lengths = [dataset.sample_length(i) for i in range(len(dataset))]
        self.bounds = [dataset.target_bounds(i) for i in range(len(dataset))]
        if not self.lengths or max(self.lengths) > max_tokens:
            raise ValueError("Every causal context must fit max_tokens_per_gpu")
        if any(not 0 <= a < b <= n for (a, b), n in zip(self.bounds, self.lengths, strict=True)):
            raise ValueError("Invalid supervised target interval")
        self.targets_per_epoch = sum(b - a for a, b in self.bounds)
        self.updates_per_epoch = (self.targets_per_epoch + global_targets - 1) // global_targets
        self.dummy = min(range(len(self.lengths)), key=self.lengths.__getitem__)

    def _pack_spans(self, spans: list[tuple[int, int, int]]) -> list[list[tuple[int, int, int]]]:
        batches, batch, tokens = [], [], 0
        for span in spans:
            length = self.lengths[span[0]]
            if batch and (tokens + length > self.max_tokens or len(batch) >= self.max_samples):
                batches.append(batch)
                batch, tokens = [], 0
            batch.append(span)
            tokens += length
        if batch:
            batches.append(batch)
        return batches

    def updates(self, epoch: int, start_update: int = 0) -> Iterator[list[list[PlannedIndex]]]:
        """Yield rank-local microbatches for each committed optimizer update."""
        order = np.arange(len(self.dataset))
        np.random.default_rng([self.seed, epoch]).shuffle(order)
        cursor, offset = 0, 0
        for update in range(self.updates_per_epoch):
            count = min(self.global_targets, self.targets_per_epoch - update * self.global_targets)
            ranks = []
            for rank in range(self.world_size):
                remaining = count // self.world_size + int(rank < count % self.world_size)
                spans = []
                while remaining:
                    index = int(order[cursor])
                    left, right = self.bounds[index]
                    take = min(remaining, right - left - offset)
                    spans.append((index, left + offset, left + offset + take))
                    remaining -= take
                    offset += take
                    if left + offset == right:
                        cursor, offset = cursor + 1, 0
                ranks.append(self._pack_spans(spans))
            if update < start_update:
                continue
            micros = max(map(len, ranks))
            local = ranks[self.rank]
            result = []
            for micro in range(micros):
                plan = BatchPlan(epoch, update, micro, micros, count)
                if micro < len(local):
                    result.append(
                        [
                            PlannedIndex(index, plan, True, left, right)
                            for index, left, right in local[micro]
                        ]
                    )
                else:
                    result.append([PlannedIndex(self.dummy, plan, False)])
            yield result
