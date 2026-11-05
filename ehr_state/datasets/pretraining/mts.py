from __future__ import annotations

import json
import random
from bisect import bisect_right

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ehr_state.datasets.pretraining.ntp import SEQUENCE_FIELDS, collate_sequences
from ehr_state.models.objectives import TASK_CLASSIFICATION


def active_task_ids(metadata: dict, task_name: str | None = None) -> list[int]:
    """Select current tasks without renumbering IDs stored in legacy caches."""
    selected = []
    for task_id, spec in enumerate(metadata["task_specs"]):
        name = spec.get("name")
        if task_name and name != task_name:
            continue
        if spec["type"] != "classification":
            continue
        if name in {"eicu_diagnosis", "severe_outcome", "adverse_event_next_visit"}:
            continue
        if name == "diagnosis" and (
            metadata.get("benchmark") == "genhpf" or spec.get("dataset") == "eicu"
        ):
            continue
        selected.append(task_id)
    if not selected:
        raise ValueError(f"No active task matches {task_name!r}" if task_name else "No active tasks")
    return selected


def select_task_records(
    records: dict | list[dict], task_ids: list[int], task_count: int
) -> dict | list[dict]:
    """Filter sample rows while preserving task metadata and label IDs."""
    if len(task_ids) == task_count:
        return records
    if isinstance(records, list):
        allowed = set(task_ids)
        return [record for record in records if record["task_id"] in allowed]
    columns = records["columns"]
    selected = np.isin(columns["task_id"], task_ids)
    return {
        **records,
        "columns": {name: np.asarray(values)[selected] for name, values in columns.items()},
    }


def event_thinning_indices(
    length: int,
    max_events: int,
    *,
    recent_fraction: float = 0.75,
    rng: random.Random | None = None,
) -> list[int]:
    """Retain recent events and sample older history without changing order."""
    if not 0 <= recent_fraction <= 1:
        raise ValueError("recent_fraction must be in [0, 1]")
    if length <= max_events:
        return list(range(length))
    recent_count = min(max_events, round(max_events * recent_fraction))
    recent = list(range(length - recent_count, length)) if recent_count else []
    old_end = length - recent_count
    old_count = max_events - recent_count
    generator = rng or random.Random()
    older = sorted(generator.sample(range(old_end), old_count)) if old_count else []
    return older + recent


class MTSDataset(Dataset):
    """Multi-task supervision over thinned longitudinal histories."""

    def __init__(
        self,
        records: list[dict],
        max_events: int,
        *,
        sequences=None,
        training: bool = True,
        prepare_lengths: bool = True,
        recent_fraction: float = 0.75,
        seed: int = 0,
        time_unit: str = "hours",
    ) -> None:
        if time_unit not in {"hours", "days"}:
            raise ValueError("time_unit must be hours or days")
        self.time_unit = time_unit
        self.records = records
        self.sequences = sequences
        self.sequence_start_ns = (
            [int(np.datetime64(sequence["start_time"], "ns").astype(np.int64)) for sequence in sequences]
            if sequences is not None and prepare_lengths
            else None
        )
        sequence_index = getattr(sequences, "index", None)
        self.sequence_lengths = (
            sequence_index["row_count"].to_numpy(dtype=np.int32)
            if sequence_index is not None
            and not callable(sequence_index)
            and "row_count" in sequence_index
            else None
        )
        self.max_events = int(max_events)
        self.training = bool(training)
        self.recent_fraction = float(recent_fraction)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if isinstance(self.records, dict) and "columns" in self.records:
            return len(self.records["columns"]["sequence_index"])
        return len(self.records)

    def _record(self, index: int) -> dict:
        if not isinstance(self.records, dict) or "columns" not in self.records:
            return self.records[index]
        columns = self.records["columns"]
        record = {name: values[index] for name, values in columns.items()}
        record["sequence_index"] = int(record["sequence_index"])
        record["task_id"] = int(record["task_id"])
        return record

    def _sequence(self, record: dict) -> dict:
        sequences = self.sequences
        if isinstance(sequences, dict):
            sequences = sequences[int(record.get("sequence_source", 0))]
        return (
            record["sequence"]
            if "sequence" in record
            else sequences[int(record["sequence_index"])]
        )

    def _cutoff(self, record: dict, sequence: dict) -> int:
        if "cutoff_time_ns" in record and int(record["cutoff_time_ns"]) >= 0:
            start_ns = int(np.datetime64(sequence["start_time"], "ns").astype(np.int64))
            cutoff = (int(record["cutoff_time_ns"]) - start_ns) / 3_600_000_000_000
            if "_cutoff_times_hours" in sequence:
                return bisect_right(sequence["_cutoff_times_hours"], cutoff)
            if self.time_unit == "days":
                cutoff /= 24.0
            return bisect_right(sequence["times"], float(sequence.get("time_origin_days", 0.0)) + cutoff)
        if "cutoff_hours" in record and float(record["cutoff_hours"]) >= 0:
            if "_cutoff_times_hours" in sequence:
                return bisect_right(sequence["_cutoff_times_hours"], float(record["cutoff_hours"]))
            cutoff = float(record["cutoff_hours"]) / (24.0 if self.time_unit == "days" else 1.0)
            return bisect_right(sequence["times"], float(sequence.get("time_origin_days", 0.0)) + cutoff)
        return int(record.get("cutoff", len(sequence["event_ids"])))

    def sample_length(self, index: int) -> int:
        if isinstance(self.records, dict) and "columns" in self.records:
            columns = self.records["columns"]
            if "sample_length" in columns:
                return min(self.max_events, int(columns["sample_length"][index]))
            sequence_index = int(columns["sequence_index"][index])
            if self.sequence_lengths is not None:
                return min(self.max_events, int(self.sequence_lengths[sequence_index]))
            sequence = self.sequences[sequence_index]
            cutoff_ns = int(columns["cutoff_time_ns"][index])
            start_ns = (
                self.sequence_start_ns[sequence_index]
                if self.sequence_start_ns is not None
                else int(np.datetime64(sequence["start_time"], "ns").astype(np.int64))
            )
            cutoff = (
                cutoff_ns - start_ns
            ) / 3_600_000_000_000
            if "_cutoff_times_hours" in sequence:
                return min(self.max_events, bisect_right(sequence["_cutoff_times_hours"], cutoff))
            if self.time_unit == "days":
                cutoff /= 24.0
            return min(self.max_events, bisect_right(sequence["times"], float(sequence.get("time_origin_days", 0.0)) + cutoff))
        record = self._record(index)
        return min(self.max_events, self._cutoff(record, self._sequence(record)))

    def __getitem__(self, index: int) -> dict:
        record = self._record(index)
        sequence = self._sequence(record)
        cutoff = (len(sequence["event_ids"]) if "event_ranges" in record
                  else self._cutoff(record, sequence))
        available = np.arange(cutoff)
        if "input_idx_ranges" in record:
            source = np.asarray(sequence["source_indices"][:cutoff], dtype=np.int64)
            selected = source == -1  # Keep the age anchor outside the source event ranges.
            for part in str(record["input_idx_ranges"]).split(";"):
                if part.strip():
                    bounds = part.strip().split("-", 1)
                    start, stop = int(bounds[0]), int(bounds[-1])
                    if start < 0 or stop < start:
                        raise ValueError(f"Invalid input_idx_ranges: {record['input_idx_ranges']!r}")
                    selected |= (source >= start) & (source <= stop)
            available = available[selected]
        if "event_ranges" in record:
            source = np.asarray(sequence["source_indices"][:cutoff], dtype=np.int64)
            selected = source == -1  # Synthetic birth anchor for age RoPE.
            for start, stop in json.loads(record["event_ranges"]):
                if start < 0 or stop < start:
                    raise ValueError(f"Invalid event_ranges: {record['event_ranges']!r}")
                selected |= (source >= start) & (source <= stop)
            available = available[selected]
            if "cutoff_time_ns" in record and int(record["cutoff_time_ns"]) >= 0:
                start_seconds = float(np.datetime64(sequence["start_time"], "s").astype(np.int64))
                event_seconds = start_seconds + np.asarray(sequence["times"])[available] * 86400.0
                available = available[event_seconds <= int(record["cutoff_time_ns"]) / 1e9 + 1]
        if not len(available):
            raise ValueError(f"Empty MTS context for record {index}")
        seed = f"{self.seed}:{self.epoch if self.training else 0}:{index}"
        retained = available[event_thinning_indices(
            len(available),
            self.max_events,
            recent_fraction=self.recent_fraction,
            rng=random.Random(seed),
        )]
        sample = {field: [sequence[field][row] for row in retained] for field in SEQUENCE_FIELDS}
        sample.update(
            task_id=int(record["task_id"]),
            label=float(record["label"]),
        )
        return sample


class TaskBalancedBatchSampler(Sampler[list[int]]):
    """Balance MTS tasks and pack each GPU batch under a real-token budget."""

    def __init__(
        self,
        dataset: MTSDataset,
        *,
        max_tokens: int,
        max_samples: int,
        sample_fraction: float,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
    ) -> None:
        columns = dataset.records.get("columns") if isinstance(dataset.records, dict) else None
        if columns is None or "task_id" not in columns:
            raise ValueError("Task-balanced MTS sampling requires columnar task_id records")
        task_ids = np.asarray(columns["task_id"])
        self.task_indices = tuple(
            np.flatnonzero(task_ids == task_id)
            for task_id in np.unique(task_ids)
        )
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.dataset = dataset
        self.max_tokens = int(max_tokens)
        self.max_samples = int(max_samples)
        self.sample_count = max(
            self.world_size,
            round(len(dataset) * float(sample_fraction)),
        )
        self.batches = self._build_batches()

    def __len__(self) -> int:
        return len(self.batches) // self.world_size

    def _balanced_indices(self) -> np.ndarray:
        generator = np.random.default_rng(self.seed)
        task_order = np.resize(
            np.arange(len(self.task_indices), dtype=np.int16),
            self.sample_count,
        )
        generator.shuffle(task_order)
        indices = np.empty(self.sample_count, dtype=np.int64)
        for task_id, available in enumerate(self.task_indices):
            positions = np.flatnonzero(task_order == task_id)
            indices[positions] = generator.choice(
                available,
                size=len(positions),
                replace=len(positions) > len(available),
            )
        return indices

    def _build_batches(self) -> list[list[int]]:
        batches: list[list[int]] = []
        current: list[int] = []
        tokens = 0
        for raw_index in self._balanced_indices():
            index = int(raw_index)
            length = self.dataset.sample_length(index)
            if current and (
                tokens + length > self.max_tokens
                or len(current) == self.max_samples
            ):
                batches.append(current)
                current, tokens = [], 0
            current.append(index)
            tokens += length
        if current:
            batches.append(current)
        while len(batches) % self.world_size:
            largest = max(
                (index for index, batch in enumerate(batches) if len(batch) > 1),
                key=lambda index: len(batches[index]),
            )
            batch = batches[largest]
            middle = len(batch) // 2
            batches[largest : largest + 1] = [batch[:middle], batch[middle:]]
        return batches

    def __iter__(self):
        return iter(self.batches[self.rank :: self.world_size])


def collate_mts(samples: list[dict]) -> dict[str, torch.Tensor]:
    batch = collate_sequences(samples)
    batch["task_ids"] = torch.tensor([sample["task_id"] for sample in samples])
    batch["labels"] = torch.tensor([sample["label"] for sample in samples], dtype=torch.float32)
    return batch


def collate_packed_mts(samples: list[dict]) -> dict[str, torch.Tensor]:
    """Flatten independent patient histories while preserving attention boundaries."""
    lengths = torch.tensor([len(sample["event_ids"]) for sample in samples], dtype=torch.long)
    batch: dict[str, torch.Tensor] = {}
    for field in ("event_ids", "item_ids", "unit_ids", "value_text_ids", "type_ids"):
        batch[field] = torch.cat(
            [torch.as_tensor(sample[field], dtype=torch.long) for sample in samples]
        ).unsqueeze(0)
    for field in ("times", "numeric_values", "numeric_mask"):
        batch[field] = torch.cat(
            [torch.as_tensor(sample[field], dtype=torch.float32) for sample in samples]
        ).unsqueeze(0)
    batch["seq_mask"] = torch.ones_like(batch["event_ids"], dtype=torch.bool)
    batch["sequence_lengths"] = lengths
    batch["cu_seqlens"] = torch.cat(
        (torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).to(torch.int32))
    )
    batch["packed_max_seqlen"] = lengths.max().to(torch.int32)
    batch["task_ids"] = torch.tensor([sample["task_id"] for sample in samples])
    batch["labels"] = torch.tensor(
        [sample["label"] for sample in samples], dtype=torch.float32
    )
    return batch


def build_prototype_bank(
    task_specs: list[dict],
    semantic_embeddings: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Build a padded frozen prototype bank from explicit task specifications."""
    semantic_dim = int(next(iter(semantic_embeddings.values())).numel())
    keys_by_task = [list(spec.get("prototype_keys", [])) for spec in task_specs]
    width = max(1, max(map(len, keys_by_task), default=0))
    prototypes = torch.zeros(len(task_specs), width, semantic_dim)
    mask = torch.zeros(len(task_specs), width, dtype=torch.bool)
    task_types = []
    output_counts = []
    for task_id, (spec, keys) in enumerate(zip(task_specs, keys_by_task, strict=True)):
        if spec["type"] != "classification":
            # Keep historical task IDs and buffer dimensions for checkpoint loading.
            task_types.append(-1)
            output_counts.append(1)
            continue
        if not keys:
            raise ValueError(f"MTS task {spec.get('name', task_id)} has no prototypes")
        task_types.append(TASK_CLASSIFICATION)
        output_counts.append(len(keys))
        for label_id, key in enumerate(keys):
            if key not in semantic_embeddings:
                raise KeyError(f"Missing semantic prototype: {key}")
            prototypes[task_id, label_id] = semantic_embeddings[key].float()
            mask[task_id, label_id] = True
    return prototypes, mask, task_types, output_counts


__all__ = [
    "MTSDataset",
    "TaskBalancedBatchSampler",
    "build_prototype_bank",
    "collate_mts",
    "collate_packed_mts",
    "event_thinning_indices",
]
