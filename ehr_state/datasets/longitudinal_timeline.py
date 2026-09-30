"""Patient histories backed by the immutable encounter/stay event shards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ehr_state.datasets.sharded_timeline import ShardedTimelineSequences


class LongitudinalTimelineSequences(ShardedTimelineSequences):
    """Merge all indexed segments for one patient on a demographic age clock.

    MIMIC ages are derived from anchor age/year (year precision). eICU ages are
    integer or censored years; separate admissions with unresolved order are
    placed sequentially by the prepared index. Times are days since estimated
    birth and are never reset at an encounter or stay boundary.
    """

    def __init__(self, directory, *, split, cached_shards=2):
        super().__init__(directory, split=split, cached_shards=cached_shards)
        if self.metadata.get("sequence_granularity") != "patient" or self.metadata.get("time_unit") != "days":
            raise ValueError("Expected a patient-longitudinal age-days adapter")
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
            filename = segment.file
            if filename not in self._tables:
                stat = (self.layer2 / filename).stat()
                if [stat.st_size, stat.st_mtime_ns] != self.shard_signatures[filename]:
                    raise ValueError("Layer-2 shard changed after adapter preparation")
                self._tables[filename] = pq.read_table(
                    self.layer2 / filename,
                    columns=["token_id", "time", "time_offset_minutes", "numeric_value", "category", "sequence_id"],
                )
                if len(self._tables) > self.cached_shards:
                    self._tables.popitem(last=False)
            self._tables.move_to_end(filename)
            table = self._tables[filename].slice(int(segment.row_start), int(segment.row_count))
            if len(table) != int(segment.row_count) or any(
                value != segment.source_sequence_id for value in table["sequence_id"].to_pylist()
            ):
                raise ValueError("Patient segment row range or identity mismatch")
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
        if not np.isfinite(age_days).all() or np.any(np.diff(age_days) < 0):
            raise ValueError("Patient ages must be finite and nondecreasing")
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
