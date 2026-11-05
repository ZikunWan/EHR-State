"""Verify completed supervision shards and index shared multi-target histories."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ehr_state.preprocessing.build_posttraining_cache import write_json
from ehr_state.utils import file_signature, matches_signature, read_text


def prepare(directory: str):
    summary = json.loads(read_text(os.path.join(directory, "complete.json")))
    if not summary["full_build"] or summary["split"] != "train":
        raise ValueError("Expected a completed full training cache")
    files = json.loads(read_text(os.path.join(directory, "measurement_files.json")))
    clinical = json.loads(read_text(os.path.join(directory, "clinical_complete.json")))
    groups, labels = [], 0
    for file_id, report in enumerate(files):
        path = os.path.join(directory, report["file"])
        if not matches_signature(path, report.get("signature")):
            raise ValueError(f"Changed cache shard: {path}")
        frame = pq.read_table(path, columns=["sequence_index", "cutoff", "target_id",
            "target_time_ns", "anchor_time_ns"]).to_pandas()
        if not len(frame):
            continue
        if not (frame.target_time_ns > frame.anchor_time_ns).all():
            raise ValueError("Target is not strictly after medication")
        if frame.duplicated(["sequence_index", "cutoff", "target_id"]).any():
            raise ValueError("Duplicate target for a shared history")
        new = np.ones(len(frame), dtype=bool)
        new[1:] = (frame.sequence_index.to_numpy()[1:] != frame.sequence_index.to_numpy()[:-1]) | (frame.cutoff.to_numpy()[1:] != frame.cutoff.to_numpy()[:-1])
        starts = np.flatnonzero(new)
        counts = np.diff(np.r_[starts, len(frame)])
        if len(starts) != report["contexts"] or len(frame) != report["labels"]:
            raise ValueError("Context/label counts disagree with shard receipt")
        groups.append(pa.table({"file_id": np.full(len(starts), file_id, dtype=np.int16),
            "sequence_index": frame.sequence_index.to_numpy()[starts].astype(np.int32),
            "cutoff": frame.cutoff.to_numpy()[starts].astype(np.int32),
            "label_start": starts.astype(np.int32), "label_count": counts.astype(np.int16)}))
        labels += len(frame)
    if not groups:
        raise ValueError("No supervised histories")
    table = pa.concat_tables(groups)
    if len(table) != summary["measurement_contexts"] or labels != summary["measurement_labels"]:
        raise ValueError("Full-cache totals disagree")
    for report in clinical["files"]:
        path = os.path.join(directory, report["file"])
        if not matches_signature(path, report.get("signature")) or pq.ParquetFile(path).metadata.num_rows != report["rows"]:
            raise ValueError("Clinical shard identity/count mismatch")
    path = os.path.join(directory, "measurement_contexts.parquet")
    pq.write_table(table, path, compression="zstd")
    ready = dict(summary, context_index_signature=file_signature(path), verified_measurement_files=len(files),
        verified_clinical_files=len(clinical["files"]), multi_target_history_index=True)
    write_json(os.path.join(directory, "ready.json"), ready)
    print(json.dumps(ready, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    prepare(parser.parse_args().directory)


if __name__ == "__main__":
    main()
