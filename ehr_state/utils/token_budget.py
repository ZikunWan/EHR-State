"""Deterministic, padding-aware NTP batches with fixed global target windows."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import islice
from typing import NamedTuple, Protocol

import numpy as np
from torch.utils.data import Dataset, Sampler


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
        return {**sample, "batch_plan": key.plan, "target_weight": float(key.valid)}


class TokenBudgetSampler(Sampler[list[PlannedIndex]]):
    """Pack fixed global target windows under a per-rank padded-event budget.

    A token is one EHR event position, not a text subword. Every local batch
    satisfies ``len(batch) * max(sample_lengths) <= max_tokens`` as well as
    ``len(batch) <= max_samples``. Samples are never concatenated or truncated
    here. Length sorting within each global window reduces padding; strided
    assignment balances ranks. Splitting batches equalizes backward counts
    across ranks. The final uneven window uses zero-weight synchronization
    samples; every real target contributes exactly once, including the tail.

    No targets are dropped. Shuffle state costs O(N/block_size)
    and planning costs O(global_targets), not O(N) event/target objects.

    The cursor advances ONLY on commit after a successful optimizer update,
    never when DataLoader prefetch requests a batch. Micro-batch count is
    data-dependent; this sampler intentionally does not implement __len__.
    """

    def __init__(
        self,
        dataset: LengthIndexedDataset,
        *,
        max_tokens: int = 8192,
        max_samples: int = 32,
        global_targets: int = 256,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        block_size: int = 4096,
        accumulation_steps: int = 1,
    ) -> None:
        if not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        budgets = (max_tokens, max_samples, global_targets, block_size, accumulation_steps)
        if min(budgets) < 1 or seed < 0:
            raise ValueError("Budgets/block size must be positive and seed nonnegative")
        if global_targets % world_size:
            raise ValueError("global_targets must be divisible by world_size")
        if len(dataset) < 1:
            raise ValueError("At least one NTP target is required")
        self.dataset = dataset
        self.rank = rank
        self.settings = dict(
            size=len(dataset),
            max_tokens=max_tokens,
            max_samples=max_samples,
            global_targets=global_targets,
            world_size=world_size,
            seed=seed,
            block_size=block_size,
            accumulation_steps=accumulation_steps,
        )
        self.dropped_targets_per_epoch = 0
        self.retained = len(dataset)
        self.updates_per_epoch = (self.retained + global_targets - 1) // global_targets
        self.epoch, self.update = 0, 0

    def state_dict(self) -> dict:
        """Serialize the consumed cursor, independent of prefetched batches."""
        return dict(version=2, settings=dict(self.settings), epoch=self.epoch, update=self.update)

    def updates_for_epochs(self, epochs: int) -> int:
        return epochs * self.updates_per_epoch

    def load_state_dict(self, state: dict) -> None:
        """Reject incompatible budgets, topology, or index size before resuming."""
        if state.get("version") != 2 or state["settings"] != self.settings:
            raise ValueError("TokenBudgetSampler checkpoint configuration mismatch")
        epoch, update = int(state["epoch"]), int(state["update"])
        if epoch < 0 or not 0 <= update < self.updates_per_epoch:
            raise ValueError("Invalid TokenBudgetSampler checkpoint cursor")
        self.epoch, self.update = epoch, update

    def commit(self, plan: BatchPlan) -> None:
        """Advance only after the last micro-batch's optimizer step succeeds."""
        if (plan.epoch, plan.update) != (self.epoch, self.update) or plan.micro != plan.micros - 1:
            raise ValueError("Out-of-order or incomplete optimizer-window commit")
        self.update += 1
        if self.update == self.updates_per_epoch:
            self.epoch, self.update = self.epoch + 1, 0

    def _indices(self, epoch: int, offset: int) -> Iterator[int]:
        size, block_size, seed = (self.settings[k] for k in ("size", "block_size", "seed"))
        order = np.random.default_rng([seed, epoch]).permutation(
            (size + block_size - 1) // block_size
        )
        for block in order:
            begin = int(block) * block_size
            count = min(block_size, size - begin)
            if offset >= count:
                offset -= count
                continue
            local = np.random.default_rng([seed, epoch, int(block), 1]).permutation(count)
            yield from (int(i) + begin for i in local[offset:])
            offset = 0

    def _pack(self, items: Iterable[tuple[int, int]]) -> list[list[int]]:
        batches: list[list[int]] = []
        current: list[int] = []
        longest = 0
        for index, length in items:
            if not 1 <= length <= self.settings["max_tokens"]:
                raise ValueError(
                    "A sample exceeds max_tokens; increase budget or reduce context_events"
                )
            proposed = max(longest, length)
            if current and (
                (len(current) + 1) * proposed > self.settings["max_tokens"]
                or len(current) == self.settings["max_samples"]
            ):
                batches.append(current)
                current, longest = [], 0
            current.append(index)
            longest = max(longest, length)
        if current:
            batches.append(current)
        return batches

    def __iter__(self) -> Iterator[list[PlannedIndex]]:
        epoch, first_update = self.epoch, self.update
        window = self.settings["global_targets"]
        ranks = self.settings["world_size"]
        indices = self._indices(epoch, first_update * window)
        for update in range(first_update, self.updates_per_epoch):
            count = min(window, self.retained - update * window)
            window_indices = list(islice(indices, count))
            window_indices.extend([window_indices[-1]] * (-count % ranks))
            items = [
                (position, self.dataset.sample_length(index))
                for position, index in enumerate(window_indices)
            ]
            items.sort(key=lambda pair: pair[1], reverse=True)
            packed = [self._pack(items[rank::ranks]) for rank in range(ranks)]
            micros = max(map(len, packed))
            for batches in packed:
                while len(batches) < micros:
                    largest = max(range(len(batches)), key=lambda i: len(batches[i]))
                    batch = batches[largest]
                    middle = len(batch) // 2
                    if not middle:
                        raise RuntimeError(
                            "Cannot equalize rank micro-batch counts without duplication"
                        )
                    batches[largest : largest + 1] = [batch[:middle], batch[middle:]]
            for micro, batch in enumerate(packed[self.rank]):
                plan = BatchPlan(epoch, update, micro, micros, count)
                yield [
                    PlannedIndex(window_indices[position], plan, position < count)
                    for position in batch
                ]


class WindowTokenBudgetSampler(TokenBudgetSampler):
    """One padded-budget batch per rank per update; no fixed target accumulation.

    Length metadata is read once per epoch, never clinical event contents.
    Tail ranks receive zero-weight windows to keep collective calls aligned.
    The committed cursor indexes global groups of rank-local batches.
    """

    def __init__(self, dataset: LengthIndexedDataset, **kwargs) -> None:
        kwargs.pop("global_targets", None)
        super().__init__(dataset, global_targets=kwargs.get("world_size", 1), **kwargs)
        self.settings["mode"] = "causal_window_batch_v1"
        self._planned_epoch = -1
        self._batches: list[list[int]] = []
        self._prepare(0)

    def _prepare(self, epoch: int) -> None:
        if self._planned_epoch == epoch:
            return
        self._batches = self._pack(
            (index, self.dataset.sample_length(index)) for index in self._indices(epoch, 0)
        )
        ranks = self.settings["world_size"]
        batches_per_update = ranks * self.settings["accumulation_steps"]
        self.updates_per_epoch = (len(self._batches) + batches_per_update - 1) // (
            batches_per_update
        )
        self._planned_epoch = epoch

    def updates_for_epochs(self, epochs: int) -> int:
        total = 0
        for epoch in range(epochs):
            self._prepare(epoch)
            total += self.updates_per_epoch
        self._prepare(self.epoch)
        return total

    def load_state_dict(self, state: dict) -> None:
        if state.get("version") != 2 or state.get("settings") != self.settings:
            raise ValueError("Causal window sampler checkpoint configuration mismatch")
        self._prepare(int(state["epoch"]))
        super().load_state_dict(state)

    def commit(self, plan: BatchPlan) -> None:
        super().commit(plan)
        self._prepare(self.epoch)

    def __iter__(self) -> Iterator[list[PlannedIndex]]:
        epoch, first_update = self.epoch, self.update
        self._prepare(epoch)
        batches = self._batches
        ranks = self.settings["world_size"]
        accumulation_steps = self.settings["accumulation_steps"]
        for update in range(first_update, self.updates_per_epoch):
            start = update * ranks * accumulation_steps
            update_batches = batches[start : start + ranks * accumulation_steps]
            count = sum(
                self.dataset.sample_length(index)
                for batch in update_batches
                for index in batch
            )
            micros = (len(update_batches) + ranks - 1) // ranks
            for micro in range(micros):
                group = update_batches[micro * ranks : (micro + 1) * ranks]
                valid = self.rank < len(group)
                batch = group[self.rank] if valid else group[0]
                plan = BatchPlan(epoch, update, micro, micros, count)
                yield [PlannedIndex(index, plan, valid) for index in batch]


class FixedWindowBatchSampler(WindowTokenBudgetSampler):
    """Fixed windows per rank, using the same order and tail contract as token budgets.

    Only the final batch may be smaller. max_tokens does not affect grouping;
    callers must select a batch size that fits the longest allowed windows.
    """

    def __init__(self, dataset: LengthIndexedDataset, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        self.settings["mode"] = "causal_fixed_batch_v1"

    def _pack(self, items: Iterable[tuple[int, int]]) -> list[list[int]]:
        indices = [index for index, _ in items]
        size = self.settings["max_samples"]
        return [indices[start : start + size] for start in range(0, len(indices), size)]


class PackedWindowBatchSampler(WindowTokenBudgetSampler):
    """Pack globally shuffled windows by their real event count, without padding."""

    def __init__(self, dataset: LengthIndexedDataset, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        self.settings["mode"] = "causal_packed_batch_v1"

    def _pack(self, items: Iterable[tuple[int, int]]) -> list[list[int]]:
        batches: list[list[int]] = []
        current: list[int] = []
        tokens = 0
        for index, length in items:
            if not 1 <= length <= self.settings["max_tokens"]:
                raise ValueError(
                    "A sample exceeds max_tokens; increase budget or reduce context_events"
                )
            if current and (
                tokens + length > self.settings["max_tokens"]
                or len(current) == self.settings["max_samples"]
            ):
                batches.append(current)
                current, tokens = [], 0
            current.append(index)
            tokens += length
        if current:
            batches.append(current)
        return batches


class TrainerWindowBatchSampler(PackedWindowBatchSampler):
    """Keep packed optimizer windows fixed and shuffle their order each epoch."""

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.updates_per_epoch * self.settings["accumulation_steps"]

    def __iter__(self) -> Iterator[list[PlannedIndex]]:
        world = self.settings["world_size"]
        micros = self.settings["accumulation_steps"]
        order = np.arange(self.updates_per_epoch)
        if self.epoch:
            np.random.default_rng([self.settings["seed"], self.epoch]).shuffle(order)
        for update, window in enumerate(order):
            start = int(window) * world * micros
            batches = self._batches[start : start + world * micros]
            count = sum(self.dataset.sample_length(index) for batch in batches for index in batch)
            for micro in range(micros):
                slot = micro * world + self.rank
                valid = slot < len(batches)
                batch = batches[slot] if valid else batches[0]
                plan = BatchPlan(self.epoch, update, micro, micros, count)
                yield [PlannedIndex(index, plan, valid) for index in batch]
