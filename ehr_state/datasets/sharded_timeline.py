"""Read prepared Parquet timelines without materializing the event population."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from collections import OrderedDict
from collections.abc import Iterator, Sequence, Sized
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Sampler


def file_digest(path: Path) -> str:
    """Return a streaming SHA256 digest for cache identity checks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ShardedTimelineSequences(Sequence):
    """Expose the existing encoded-sequence contract with a bounded worker-local LRU.

    Times are encounter-relative hours. Array fields are one-dimensional and
    retain the existing NTP semantics; only event_ids=0 denotes padding.
    Validation/test unknown tokens retain numeric values but cannot recover
    component identity that layer 2 encoded as UNK.
    """

    def __init__(
        self, directory: str | Path, *, split: str | None, cached_shards: int = 2
    ) -> None:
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

    def __getitem__(self, index: int) -> dict:
        if self._last_sequence is not None and self._last_sequence[0] == index:
            return self._last_sequence[1]
        row = self.index.iloc[index]
        filename = row["file"]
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
        table = self._tables[filename].slice(int(row["row_start"]), int(row["row_count"]))
        if len(table) != int(row["row_count"]) or any(
            value != row["sequence_id"] for value in table["sequence_id"].to_pylist()
        ):
            raise ValueError("Sequence row range or identity mismatch")
        ids = table["token_id"].to_numpy().astype(np.int64)
        if np.any(ids < 1) or np.any(ids >= len(self.components)):
            raise ValueError("Event ID is outside the prepared dictionary")
        components = self.components[ids]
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
            age_rows = np.flatnonzero((components[:, 0] == age_item) & np.isfinite(
                table["numeric_value"].to_numpy().astype(np.float64)
            ) & (times == times[0]))
            if start_time is None or len(age_rows) != 1:
                raise ValueError("Expected one MIMIC age event at patient history start")
            age = float(table["numeric_value"][int(age_rows[0])].as_py())
            birth_year = start_time.year - int(age)
            time_origin_days = (start_time - datetime(birth_year, 1, 1)).total_seconds() / 86400.0
            times = time_origin_days + relative_hours / 24.0
        elif origin == "per_dataset_demographic_age" and row["dataset"] == "eicu":
            age_days = self._eicu_age_days[row["stay_id"]]
            time_origin_days = age_days + times[0] / 1440.0
            times = age_days + times / 1440.0
        else:
            times = relative_hours
        numeric = table["numeric_value"].to_numpy().astype(np.float64)
        mask = np.isfinite(numeric)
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
