"""Read cached event sequences and assemble model-ready task samples."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

SEQUENCE_FIELDS = (
    "event_ids",
    "item_ids",
    "unit_ids",
    "value_text_ids",
    "times",
    "numeric_values",
    "numeric_mask",
    "type_ids",
)


def exact_history(
    sequence: Mapping,
    record: Mapping,
    max_events: int | None,
    *,
    time_unit: str = "days",
) -> dict[str, np.ndarray]:
    """Select the valid source rows through the task's prediction boundary."""
    times = np.asarray(sequence["times"], dtype=float)
    keep = np.isfinite(times) & (times >= 0)
    hours = None
    if "cutoff_time_ns" in record and int(record["cutoff_time_ns"]) >= 0:
        start = int(np.datetime64(sequence["start_time"], "ns").astype(np.int64))
        hours = (int(record["cutoff_time_ns"]) - start) / 3_600_000_000_000
    elif "cutoff" in record:
        keep &= np.arange(len(times)) < int(record["cutoff"])
    elif "cutoff_age" in record:
        keep &= times <= float(record["cutoff_age"])
    elif "cutoff_hours" in record and float(record["cutoff_hours"]) >= 0:
        hours = float(record["cutoff_hours"])
    else:
        raise ValueError("No explicit prediction boundary")
    if hours is not None:
        if "_cutoff_times_hours" in sequence:
            keep &= np.asarray(sequence["_cutoff_times_hours"]) <= hours
        else:
            cutoff = hours / 24.0 if time_unit == "days" else hours
            keep &= times <= float(sequence.get("time_origin_days", 0.0)) + cutoff
    if "input_idx_ranges" in record or "event_ranges" in record:
        if "source_indices" not in sequence:
            raise ValueError("Range-indexed inputs require the original source indices")
        source = np.asarray(sequence["source_indices"], dtype=np.int64)
        selected = source == -1
        if "event_ranges" in record:
            ranges = json.loads(str(record["event_ranges"]))
        else:
            ranges = []
            for part in str(record["input_idx_ranges"]).split(";"):
                if part.strip():
                    pair = part.strip().split("-", 1)
                    ranges.append((int(pair[0]), int(pair[-1])))
        for left, right in ranges:
            if left < 0 or right < left:
                raise ValueError("Invalid source row range")
            selected |= (source >= left) & (source <= right)
        keep &= selected
    positions = np.flatnonzero(keep)
    if not len(positions):
        raise ValueError("Empty history at the permitted prediction boundary")
    if max_events is not None:
        positions = positions[-max_events:]
    return {key: np.asarray(sequence[key])[positions] for key in SEQUENCE_FIELDS}


class EncodedTaskDataset(Dataset):
    """Return one unbatched, encoded sequence and its cached target fields."""

    def __init__(
        self,
        cache: Mapping | str | Path,
        *,
        split: str,
        sequences: Sequence | str | Path | None = None,
        max_events: int | None = None,
        component_mapping: np.ndarray | None = None,
    ) -> None:
        if split not in {"train", "val", "validation", "test"}:
            raise ValueError("Expected split train, val, validation, or test")
        if max_events is not None and max_events < 1:
            raise ValueError("max_events must be positive")
        if isinstance(cache, (str, Path)):
            cache = torch.load(cache, map_location="cpu", weights_only=False)
        self.split = "val" if split == "validation" else split
        cache_split = "validation" if self.split == "val" and "validation" in cache else self.split
        self.records = cache[cache_split]
        self.columns = self.records.get("columns") if isinstance(self.records, Mapping) else None
        metadata = cache.get("metadata", {})
        self.time_unit = metadata.get("time_unit", "hours")
        if self.time_unit not in {"hours", "days"}:
            raise ValueError("Expected history times in hours or days")
        if isinstance(sequences, (str, Path)):
            sequence_split = None if metadata.get("global_sequence_index") else self.split
            sequences = open_sharded_sequences(sequences, split=sequence_split)
        self.sequences = cache.get("sequences") if sequences is None else sequences
        self.max_events = max_events
        self.component_mapping = component_mapping

    def __len__(self) -> int:
        return len(self.records) if self.columns is None else len(self.columns["sequence_index"])

    def __getitem__(self, index: int) -> dict:
        if self.columns is None:
            record = self.records[index]
        else:
            record = {key: values[index] for key, values in self.columns.items()}
        if "sequence" in record:
            sequence = record["sequence"]
        else:
            sequence_id = int(record["sequence_index"])
            if sequence_id < 0:
                raise ValueError("No matching sequence in the fixed patient split")
            if self.sequences is None:
                raise ValueError("Supply sequences for a cache with a detached sequence index")
            sequence_index = getattr(self.sequences, "index", None)
            if sequence_index is not None and not callable(sequence_index):
                if str(sequence_index.iloc[sequence_id].split) != self.split:
                    raise ValueError("Evaluation history belongs to a different patient split")
            sequence = self.sequences[sequence_id]

        sample = exact_history(sequence, record, self.max_events, time_unit=self.time_unit)
        if self.component_mapping is not None:
            for key in ("item_ids", "unit_ids", "value_text_ids"):
                sample[key] = self.component_mapping[sample[key].astype(np.int64)]
        for key in (
            "task_id",
            "label",
            "event_observed",
            "raw_label",
            "multilabel_mask",
            "multilabel_targets",
            "candidate_ids",
            "candidate_labels",
        ):
            if key in record:
                sample[key] = record[key]
        return sample


class SourceDataset(Dataset):
    """Provide the encoded-cache entry point alongside source-specific ingestion."""

    from_cache = staticmethod(EncodedTaskDataset)


class ShardedTimelineSequences(Sequence):
    """Expose the existing encoded-sequence contract with a bounded worker-local LRU.

    Times are encounter-relative hours. Array fields are one-dimensional and
    retain the existing NTP semantics; only event_ids=0 denotes padding.
    Validation/test unknown tokens retain numeric values but cannot recover
    component identity that layer 2 encoded as UNK.
    """

    def __init__(self, directory: str | Path, *, split: str | None, cached_shards: int = 2) -> None:
        if split not in {None, "train", "val", "test"} or cached_shards < 1:
            raise ValueError("Expected train/val/test/None and cached_shards >= 1")
        self.directory = Path(directory)
        complete = json.loads((self.directory / "complete.json").read_text())
        self.cache_identity = dict(complete.get("sha256", {}))
        if complete["format"] != "ehr_state.sharded_ntp.v1":
            raise ValueError("Unsupported sharded NTP cache format")
        payload = torch.load(self.directory / "adapter.pt", map_location="cpu", weights_only=False)
        self.metadata = payload["metadata"]
        self._eicu_age_days = None
        if self.metadata.get("time_origin") == "per_dataset_demographic_age":
            anchors = pd.read_csv(
                self.directory / "age_anchors.csv",
                dtype={"stay_id": str},
            )
            self._eicu_age_days = dict(zip(anchors["stay_id"], anchors["age_days"], strict=True))
        self.components = np.asarray(payload["event_components"], dtype=np.int64)
        # The adapter and layer-2 cache are sibling directories. Deriving this
        # path keeps a copied training bundle independent of its build machine.
        self.layer2 = self.directory.parent / "layer2"
        self.shard_signatures = payload["shard_signatures"]
        frame = pd.read_csv(
            self.directory / "sequence_index.csv",
            dtype=dict.fromkeys(
                (
                    "sequence_id",
                    "dataset",
                    "subject_id",
                    "split",
                    "encounter_id",
                    "stay_id",
                    "file",
                ),
                str,
            ),
            keep_default_na=False,
        )
        self.index = (
            frame.reset_index(drop=True)
            if split is None
            else frame.loc[frame["split"] == split].reset_index(drop=True)
        )
        if self.index.empty:
            raise ValueError(f"No sequences for split={split}")
        self.cached_shards = cached_shards
        self._tables: OrderedDict[str, pa.Table] = OrderedDict()
        self._last_sequence: tuple[int, dict] | None = None

    def __len__(self) -> int:
        return len(self.index)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_tables"] = OrderedDict()
        state["_last_sequence"] = None
        return state

    def _read_rows(self, filename: str, start: int, count: int, sequence_id: str) -> pa.Table:
        if filename not in self._tables:
            stat = (self.layer2 / filename).stat()
            if [stat.st_size, stat.st_mtime_ns] != self.shard_signatures[filename]:
                raise ValueError("Layer-2 shard changed after adapter preparation")
            table = pq.read_table(
                self.layer2 / filename,
                columns=[
                    "token_id",
                    "time",
                    "time_offset_minutes",
                    "numeric_value",
                    "category",
                    "sequence_id",
                ],
            )
            self._tables[filename] = table
            if len(self._tables) > self.cached_shards:
                self._tables.popitem(last=False)
        self._tables.move_to_end(filename)
        table = self._tables[filename].slice(start, count)
        if len(table) != count or any(
            value != sequence_id for value in table["sequence_id"].to_pylist()
        ):
            raise ValueError("Sequence row range or identity mismatch")
        return table

    def __getitem__(self, index: int) -> dict:
        if self._last_sequence is not None and self._last_sequence[0] == index:
            return self._last_sequence[1]
        row = self.index.iloc[index]
        table = self._read_rows(
            row["file"], int(row["row_start"]), int(row["row_count"]), row["sequence_id"]
        )
        ids = table["token_id"].to_numpy().astype(np.int64)
        if np.any(ids < 1) or np.any(ids >= len(self.components)):
            raise ValueError("Event ID is outside the prepared dictionary")
        components = self.components[ids]
        numeric = table["numeric_value"].to_numpy().astype(np.float64)
        mask = np.isfinite(numeric)
        times = table["time_offset_minutes"].to_numpy().astype(np.float64)
        if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError("Sequence times must be finite and nondecreasing")
        start_time = table["time"][0].as_py()
        time_origin_days = None
        relative_hours = (times - times[0]) / 60.0
        origin = self.metadata.get("time_origin")
        if origin == "mimic_anchor_age" or (
            origin == "per_dataset_demographic_age" and row["dataset"] == "mimic_iv"
        ):
            age_item = self.metadata["component_vocab"]["LOINC/30525-0"]
            age_rows = np.flatnonzero((components[:, 0] == age_item) & mask & (times == times[0]))
            if start_time is None or len(age_rows) != 1:
                raise ValueError("Expected one MIMIC age event at patient history start")
            age = numeric[age_rows[0]]
            birth_year = start_time.year - int(age)
            time_origin_days = (start_time - datetime(birth_year, 1, 1)).total_seconds() / 86400.0
            times = time_origin_days + relative_hours / 24.0
        elif origin == "per_dataset_demographic_age" and row["dataset"] == "eicu":
            age_days = self._eicu_age_days[row["stay_id"]]
            time_origin_days = age_days + times[0] / 1440.0
            times = age_days + times / 1440.0
        else:
            times = relative_hours
        types = self.metadata["type_vocab"]
        sample = {
            "subject_id": row["sequence_id"],
            "start_time": start_time,
            "event_ids": ids,
            "item_ids": components[:, 0],
            "unit_ids": components[:, 1],
            "value_text_ids": components[:, 2],
            "times": times,
            "numeric_values": np.where(mask, numeric, 0.0),
            "numeric_mask": mask.astype(float),
            "type_ids": np.array([types.get(value, 0) for value in table["category"].to_pylist()]),
        }
        if time_origin_days is not None:
            sample["time_origin_days"] = time_origin_days
            sample["_cutoff_times_hours"] = relative_hours
        self._last_sequence = (index, sample)
        return sample


def open_sharded_sequences(directory: str | Path, *, split: str | None) -> ShardedTimelineSequences:
    """Select the reader that matches the prepared sequence layout."""
    complete = json.loads((Path(directory) / "complete.json").read_text())
    sequence_type = (
        LongitudinalTimelineSequences
        if complete.get("sequence_granularity") in {"patient", "mixed"}
        else ShardedTimelineSequences
    )
    return sequence_type(directory, split=split)


class LongitudinalTimelineSequences(ShardedTimelineSequences):
    """Merge indexed segments on an age clock using the adapter's boundaries.

    MIMIC sequences span a patient's admissions. New eICU sequences span only
    one hospital admission, aligning its ICU stays by hospital-relative offsets.
    Legacy patient adapters remain readable for reproducibility.
    """

    def __init__(self, directory, *, split, cached_shards=2):
        super().__init__(directory, split=split, cached_shards=cached_shards)
        if (
            self.metadata.get("sequence_granularity") not in {"patient", "mixed"}
            or self.metadata.get("time_unit") != "days"
        ):
            raise ValueError("Expected a segmented age-days adapter")
        self.segments = pd.read_csv(
            self.directory / "segments.csv",
            dtype={"file": str, "sequence_id": str, "source_sequence_id": str},
            keep_default_na=False,
        )

    def __getitem__(self, index):
        if self._last_sequence is not None and self._last_sequence[0] == index:
            return self._last_sequence[1]
        row = self.index.iloc[index]
        begin = int(row["segment_start"])
        count = int(row["segment_count"])
        segments = self.segments.iloc[begin : begin + count]
        if not count or len(segments) != count:
            raise ValueError("Missing patient segments")
        tokens, numeric, categories, times, orders, starts = [], [], [], [], [], []
        for rank, segment in enumerate(segments.itertuples(index=False)):
            table = self._read_rows(
                segment.file,
                int(segment.row_start),
                int(segment.row_count),
                segment.source_sequence_id,
            )
            event_ids = table["token_id"].to_numpy().astype(np.int64)
            if np.any(event_ids < 1) or np.any(event_ids >= len(self.components)):
                raise ValueError("Event ID is outside the prepared dictionary")
            offsets = table["time_offset_minutes"].to_numpy().astype(np.float64)
            if not np.isfinite(offsets).all() or np.any(np.diff(offsets) < 0):
                raise ValueError("Segment offsets must be finite and nondecreasing")
            tokens.append(event_ids)
            numeric.append(table["numeric_value"].to_numpy().astype(np.float64))
            categories.extend(table["category"].to_pylist())
            times.append(float(segment.base_days) + offsets / 1440.0)
            orders.append(np.full(len(table), rank, dtype=np.int32))
            starts.append(table["time"][0].as_py())
        event_ids = np.concatenate(tokens)
        numeric_values = np.concatenate(numeric)
        age_days = np.concatenate(times)
        segment_orders = np.concatenate(orders)
        order = np.lexsort((np.arange(len(event_ids)), segment_orders, age_days))
        age_days = age_days[order]
        if not np.isfinite(age_days).all():
            raise ValueError("Patient ages must be finite")
        event_ids = event_ids[order]
        numeric_values = numeric_values[order]
        components = self.components[event_ids]
        mask = np.isfinite(numeric_values)
        types = self.metadata["type_vocab"]
        type_ids = np.asarray([types.get(value, 0) for value in categories], dtype=np.int64)[order]
        sample = {
            "subject_id": row["sequence_id"],
            "start_time": min((value for value in starts if value is not None), default=None),
            "time_origin_days": float(age_days[0]),
            "event_ids": event_ids,
            "item_ids": components[:, 0],
            "unit_ids": components[:, 1],
            "value_text_ids": components[:, 2],
            "times": age_days,
            "numeric_values": np.where(mask, numeric_values, 0.0),
            "numeric_mask": mask.astype(float),
            "type_ids": type_ids,
        }
        if len(event_ids) != int(row["row_count"]):
            raise ValueError("Patient index event count mismatch")
        self._last_sequence = (index, sample)
        return sample


class IndexedTimelineWindows:
    """Derived cache only: patient order and event order match the source adapter."""

    DTYPES = dict(
        event_ids="int32",
        type_ids="uint8",
        times="float64",
        numeric_values="float64",
        numeric_mask="uint8",
    )

    def __init__(self, directory, *, source_directory, expected_identity):
        self.directory = Path(directory)
        metadata = json.loads((self.directory / "complete.json").read_text())
        if metadata["source_cache_identity"] != expected_identity:
            raise ValueError("Indexed windows belong to a different patient/split/vocabulary cache")
        for name, signature in metadata["signatures"].items():
            stat = (self.directory / name).stat()
            if [stat.st_size, stat.st_mtime_ns] != signature:
                raise ValueError(f"Indexed window file changed after verification: {name}")
        self.offsets = np.load(self.directory / "offsets.npy", mmap_mode="r")
        adapter = torch.load(
            Path(source_directory) / "adapter.pt", map_location="cpu", weights_only=False
        )
        self.components = np.asarray(adapter["event_components"], dtype=np.int64)
        self.arrays = {
            key: np.memmap(
                self.directory / f"{key}.bin", mode="r", dtype=dtype, shape=(metadata["events"],)
            )
            for key, dtype in self.DTYPES.items()
        }

    def __len__(self):
        return len(self.offsets) - 1

    def get_window(self, index, start, stop):
        length = int(self.offsets[index + 1] - self.offsets[index])
        if not 0 <= start < stop <= length:
            raise IndexError("Patient window exceeds the verified sequence")
        left = int(self.offsets[index]) + start
        right = int(self.offsets[index]) + stop
        # Copy just the requested window; callers may create writable Torch views.
        sample = {key: value[left:right].copy() for key, value in self.arrays.items()}
        components = self.components[sample["event_ids"]]
        sample.update(
            item_ids=components[:, 0], unit_ids=components[:, 1], value_text_ids=components[:, 2]
        )
        return sample

    def __getitem__(self, index):
        return self.get_window(index, 0, int(self.offsets[index + 1] - self.offsets[index]))
