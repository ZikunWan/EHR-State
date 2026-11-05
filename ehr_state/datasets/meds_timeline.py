"""Read exact MEDS patient rows for range-indexed downstream tasks."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch


def _text(value) -> str:
    return " ".join(str(value).split()) if value is not None else ""


class MedsTimelineSequences(Sequence):
    """Lazy, bounded-memory view of source MEDS positions and age-day events."""

    def __init__(self, directory: str | Path, *, split: str | None,
                 cached_shards: int = 2) -> None:
        self.directory = Path(directory)
        complete = json.loads((self.directory / "complete.json").read_text())
        if complete["format"] != "ehr_state.meds_range_age_days.v1":
            raise ValueError("Unsupported range-indexed MEDS cache")
        self.meds_root = Path(complete["meds_root"])
        payload = torch.load(self.directory / "adapter.pt", map_location="cpu",
                             weights_only=False)
        self.metadata = payload["metadata"]
        self.vocab = self.metadata["component_vocab"]
        self.types = self.metadata["type_vocab"]
        index = pd.read_csv(self.directory / "subject_index.csv",
                            dtype={"subject_id": str, "file": str, "birth_time": str})
        self.index = (index.reset_index(drop=True) if split is None else
                      index.loc[index["file"].str.startswith(split + "/")]
                           .reset_index(drop=True))
        self._tables: OrderedDict[str, object] = OrderedDict()
        self.cached_shards = cached_shards
        self._last_sequence = None

    def __len__(self) -> int:
        return len(self.index)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_tables"] = OrderedDict()
        state["_last_sequence"] = None
        return state

    def __getitem__(self, index: int) -> dict:
        if self._last_sequence is not None and self._last_sequence[0] == index:
            return self._last_sequence[1]
        row = self.index.iloc[index]
        filename = row["file"]
        if filename not in self._tables:
            self._tables[filename] = pq.read_table(
                self.meds_root / filename,
                columns=["subject_id", "time", "code", "description",
                         "numeric_value", "text_value", "unit", "omop_table"],
            )
            if len(self._tables) > self.cached_shards:
                self._tables.popitem(last=False)
        self._tables.move_to_end(filename)
        table = self._tables[filename].slice(int(row["row_start"]),
                                             int(row["row_count"]))
        ids = table["subject_id"].to_pylist()
        if len(ids) != int(row["row_count"]) or any(
            str(subject) != row["subject_id"] for subject in ids
        ):
            raise ValueError("MEDS patient row range changed")
        birth = datetime.fromisoformat(row["birth_time"])
        codes = table["code"].to_pylist()
        times = table["time"].to_pylist()
        if sum(code == "MEDS_BIRTH" for code in codes) != 1:
            raise ValueError("Expected exactly one source birth event")
        sample = {"start_time": birth, "source_indices": [], "event_ids": [],
                  "item_ids": [], "unit_ids": [], "value_text_ids": [], "times": [],
                  "numeric_values": [], "numeric_mask": [], "type_ids": []}
        for position, (time, code, description, numeric, value, unit, category) in enumerate(
            zip(times, codes, table["description"].to_pylist(),
                table["numeric_value"].to_pylist(), table["text_value"].to_pylist(),
                table["unit"].to_pylist(), table["omop_table"].to_pylist(), strict=True)
        ):
            if time is None:
                continue  # Age is unknown; keep source positions without inventing a time.
            age_days = (time - birth).total_seconds() / 86400.0
            if age_days < 0:
                continue  # Abnormal prebirth events cannot enter age-RoPE input.
            code = _text(code) or _text(description)
            unit = _text(unit)
            value = _text(value)
            number = float(numeric) if numeric is not None else math.nan
            if not math.isfinite(number) and value:
                try:
                    number = float(value)
                except ValueError:
                    pass
            is_numeric = math.isfinite(number)
            if code not in self.vocab or (unit and unit not in self.vocab) or (
                value and not is_numeric and value not in self.vocab
            ):
                raise ValueError(f"Unencoded MEDS component: {code!r}, {unit!r}, {value!r}")
            sample["source_indices"].append(-1 if code == "MEDS_BIRTH" else position)
            sample["event_ids"].append(1)
            sample["item_ids"].append(self.vocab[code])
            sample["unit_ids"].append(self.vocab[unit] if unit else 0)
            sample["value_text_ids"].append(0 if is_numeric or not value else self.vocab[value])
            sample["times"].append(age_days)
            sample["numeric_values"].append(number if is_numeric else 0.0)
            sample["numeric_mask"].append(float(is_numeric))
            sample["type_ids"].append(int(self.types.get(_text(category).lower(), 0)))
        if len(sample["times"]) == 0 or np.any(np.diff(sample["times"]) < 0):
            raise ValueError("MEDS patient event ages are not ordered")
        self._last_sequence = index, sample
        return sample


def open_downstream_sequences(directory: str | Path, *, split: str | None):
    """Open the prepared sequence format used by a downstream cache."""
    from ehr_state.datasets.sharded_timeline import ShardedTimelineSequences

    complete = json.loads((Path(directory) / "complete.json").read_text())
    if complete["format"] == "ehr_state.meds_range_age_days.v1":
        return MedsTimelineSequences(directory, split=split)
    return ShardedTimelineSequences(directory, split=split)
