from __future__ import annotations

import bisect
import random

import torch
from torch.utils.data import Dataset

from ehr_state.training.ntp import SEQUENCE_FIELDS, collate_sequences


class ContinuousRankingDataset(Dataset):
    """Patient-balanced groups for the Value Ranking objective.

    A target is the next observation of the same ``(item, unit)`` within
    ``max_target_time`` after an anchor observation. Quantile edges are computed
    from one median target value per patient, preventing patients with many
    measurements from dominating the strata.
    """

    def __init__(
        self,
        sequences: list[dict],
        max_events: int,
        *,
        allowed_queries: set[tuple[int, int]] | None = None,
        max_target_hours: float = 48.0,
        time_unit: str = "hours",
        ranking_bins: int = 8,
        patients_per_group: int = 32,
        groups_per_query: int = 1,
        seed: int = 0,
    ) -> None:
        if patients_per_group != 32:
            raise ValueError("The validated VR objective uses exactly 32 patients per group")
        if ranking_bins < 2 or patients_per_group % ranking_bins:
            raise ValueError("ranking_bins must divide 32")
        self.sequences = sequences
        self.max_events = int(max_events)
        if time_unit not in {"hours", "days"}:
            raise ValueError("time_unit must be 'hours' or 'days'")
        self.max_target_time = float(max_target_hours) / (24.0 if time_unit == "days" else 1.0)
        self.ranking_bins = int(ranking_bins)
        self.patients_per_group = int(patients_per_group)
        self.groups_per_query = int(groups_per_query)
        self.seed = int(seed)
        self.epoch = 0

        observations: dict[tuple[int, int], dict[int, list[tuple[int, int, float]]]] = {}
        for sequence_index, sample in enumerate(sequences):
            per_query: dict[tuple[int, int], list[tuple[int, float]]] = {}
            for row, numeric in enumerate(sample["numeric_mask"]):
                if not numeric:
                    continue
                query = (int(sample["item_ids"][row]), int(sample["unit_ids"][row]))
                if allowed_queries is not None and query not in allowed_queries:
                    continue
                current = (row, float(sample["numeric_values"][row]))
                values = per_query.setdefault(query, [])
                if values and sample["times"][values[-1][0]] == sample["times"][row]:
                    values[-1] = current
                else:
                    values.append(current)
            for query, values in per_query.items():
                for (anchor, _), (target, target_value) in zip(values, values[1:], strict=False):
                    delay = float(sample["times"][target]) - float(sample["times"][anchor])
                    if 0 < delay <= self.max_target_time:
                        observations.setdefault(query, {}).setdefault(sequence_index, []).append(
                            (anchor, target, target_value)
                        )

        quantiles = torch.arange(1, ranking_bins, dtype=torch.float64) / ranking_bins
        self.queries: list[tuple[int, int]] = []
        self.edges: dict[tuple[int, int], tuple[float, ...]] = {}
        self.members: dict[tuple[int, int], dict[int, list[int]]] = {}
        per_bin = patients_per_group // ranking_bins
        for query, patients in observations.items():
            if len(patients) < patients_per_group:
                continue
            patient_ids = sorted(patients)
            patient_values = torch.tensor(
                [
                    float(torch.tensor([entry[2] for entry in patients[index]]).median())
                    for index in patient_ids
                ],
                dtype=torch.float64,
            )
            edges = tuple(float(value) for value in torch.quantile(patient_values, quantiles))
            if len(set(edges)) != len(edges):
                continue
            bins: dict[int, list[int]] = {index: [] for index in range(ranking_bins)}
            for sequence_index, value in zip(patient_ids, patient_values.tolist(), strict=True):
                bins[bisect.bisect_right(edges, value)].append(sequence_index)
            if any(len(members) < per_bin for members in bins.values()):
                continue
            self.queries.append(query)
            self.edges[query] = edges
            self.members[query] = bins
        self.queries.sort()
        self.observations = observations
        if not self.queries:
            raise ValueError("No item-unit query can form a patient-balanced VR group")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @classmethod
    def from_cache(cls, sequences, payload: dict, max_events: int, *, seed: int = 0):
        dataset = cls.__new__(cls)
        dataset.sequences = sequences
        dataset.max_events = int(max_events)
        dataset.seed = int(seed)
        dataset.epoch = 0
        dataset.prepared_groups = payload["groups"]
        dataset.groups_per_query = int(payload.get("groups_per_query", 1))
        dataset.queries = list(range(len(dataset.prepared_groups)))
        return dataset

    def __len__(self) -> int:
        return len(self.queries) * self.groups_per_query

    def __getitem__(self, index: int) -> dict:
        if hasattr(self, "prepared_groups"):
            rng = random.Random(f"{self.seed}:{self.epoch}:{index}")
            bins = self.prepared_groups[index // self.groups_per_query]
            samples = []
            per_bin = 32 // len(bins)
            for bin_id, members in enumerate(bins):
                for sequence_index, anchor, target_value in rng.sample(members, per_bin):
                    sequence = self.sequences[int(sequence_index)]
                    start = max(0, int(anchor) + 1 - self.max_events)
                    rows = list(range(start, int(anchor) + 1))
                    sample = {
                        field: [sequence[field][row] for row in rows]
                        for field in SEQUENCE_FIELDS
                    }
                    sample.update(
                        query_item_id=int(sequence["item_ids"][int(anchor)]),
                        query_unit_id=int(sequence["unit_ids"][int(anchor)]),
                        query_time=float(sequence["times"][int(anchor)]),
                        continuous_label=float(target_value),
                        bin_label=bin_id,
                    )
                    samples.append(sample)
            rng.shuffle(samples)
            return {"samples": samples}
        query = self.queries[index // self.groups_per_query]
        rng = random.Random(f"{self.seed}:{self.epoch}:{index}:{query}")
        per_bin = self.patients_per_group // self.ranking_bins
        samples = []
        for bin_id in range(self.ranking_bins):
            patients = rng.sample(self.members[query][bin_id], per_bin)
            for sequence_index in patients:
                anchor, _, target_value = rng.choice(self.observations[query][sequence_index])
                sequence = self.sequences[sequence_index]
                start = max(0, anchor + 1 - self.max_events)
                rows = list(range(start, anchor + 1))
                sample = {
                    field: [sequence[field][row] for row in rows] for field in SEQUENCE_FIELDS
                }
                sample.update(
                    query_item_id=query[0],
                    query_unit_id=query[1],
                    query_time=float(sequence["times"][anchor]),
                    continuous_label=float(target_value),
                    bin_label=bin_id,
                )
                samples.append(sample)
        rng.shuffle(samples)
        return {"samples": samples}


def collate_ranking(groups: list[dict]) -> dict[str, torch.Tensor | int]:
    samples = [sample for group in groups for sample in group["samples"]]
    batch: dict[str, torch.Tensor | int] = collate_sequences(samples)
    batch["query_item_ids"] = torch.tensor(
        [sample["query_item_id"] for sample in samples], dtype=torch.long
    )
    batch["query_unit_ids"] = torch.tensor(
        [sample["query_unit_id"] for sample in samples], dtype=torch.long
    )
    batch["query_times"] = torch.tensor(
        [sample["query_time"] for sample in samples], dtype=torch.float32
    )
    batch["continuous_labels"] = torch.tensor(
        [sample["continuous_label"] for sample in samples], dtype=torch.float32
    )
    batch["bin_labels"] = torch.tensor(
        [sample["bin_label"] for sample in samples], dtype=torch.long
    )
    batch["group_count"] = len(groups)
    return batch


def collate_packed_ranking(groups: list[dict]) -> dict[str, torch.Tensor | int]:
    """Pack patient histories and append each ranking query to its own sequence."""
    samples = [sample for group in groups for sample in group["samples"]]
    lengths = torch.tensor(
        [len(sample["event_ids"]) + 1 for sample in samples], dtype=torch.long
    )
    integer_fields = ("event_ids", "item_ids", "unit_ids", "value_text_ids", "type_ids")
    batch: dict[str, torch.Tensor | int] = {}
    for field in integer_fields:
        rows = []
        for sample in samples:
            query = 0
            if field == "item_ids":
                query = sample["query_item_id"]
            elif field == "unit_ids":
                query = sample["query_unit_id"]
            rows.append(
                torch.cat(
                    (
                        torch.as_tensor(sample[field], dtype=torch.long),
                        torch.tensor([query], dtype=torch.long),
                    )
                )
            )
        batch[field] = torch.cat(rows).unsqueeze(0)
    for field in ("times", "numeric_values", "numeric_mask"):
        rows = []
        for sample in samples:
            query = sample["query_time"] if field == "times" else 0.0
            rows.append(
                torch.cat(
                    (
                        torch.as_tensor(sample[field], dtype=torch.float32),
                        torch.tensor([query], dtype=torch.float32),
                    )
                )
            )
        batch[field] = torch.cat(rows).unsqueeze(0)
    batch["seq_mask"] = torch.ones_like(batch["item_ids"], dtype=torch.bool)
    batch["sequence_lengths"] = lengths
    batch["cu_seqlens"] = torch.cat(
        (torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).to(torch.int32))
    )
    batch["packed_max_seqlen"] = lengths.max().to(torch.int32)
    batch["packed_query_positions"] = lengths.cumsum(0).sub(1)
    batch["bin_labels"] = torch.tensor(
        [sample["bin_label"] for sample in samples], dtype=torch.long
    )
    batch["group_count"] = len(groups)
    return batch


__all__ = ["ContinuousRankingDataset", "collate_packed_ranking", "collate_ranking"]
