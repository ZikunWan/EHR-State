"""Build PDS event-age shards using the Baseline's patient splits and age anchors."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime

import pyarrow as pa
import pyarrow.parquet as pq

from ehr_state.utils import file_signature, glob_paths, matches_signature, read_text, write_text

SCHEMA = pa.schema([
    ("trial_id", pa.string()), ("patient_id", pa.string()), ("split", pa.string()),
    ("source_index", pa.int32()), ("time", pa.timestamp("us")),
    ("age_days", pa.float64()), ("time_imputed", pa.bool_()),
    ("item", pa.string()), ("code", pa.string()), ("description", pa.string()),
    ("value", pa.string()), ("unit", pa.string()), ("category", pa.string()),
])


def rows_with_times(path: str):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty patient file: {path}")
    times = [datetime.fromisoformat(r["Time"].strip()) if r["Time"].strip() else None for r in rows]
    for i in range(1, len(times)):
        if times[i] is None:
            times[i] = times[i - 1]
    for i in range(len(times) - 2, -1, -1):
        if times[i] is None:
            times[i] = times[i + 1]
    if all(t is None for t in times):
        times = [datetime(2000, 1, 1)] * len(times)
    if any(t is None for t in times) or any(b < a for a, b in zip(times, times[1:])):
        raise ValueError(f"Invalid or unsorted event times: {path}")
    return rows, times


def range_indices(text: str):
    seen = set()
    for part in text.split(";"):
        if not part.strip():
            continue
        ends = part.strip().split("-", 1)
        start, stop = int(ends[0]), int(ends[-1])
        if start < 0 or stop < start:
            raise ValueError(f"Invalid PDS input_idx_ranges: {text!r}")
        for index in range(start, stop + 1):
            if index not in seen:
                seen.add(index)
                yield index


def build_samples(trial: str, output: str):
    index = {row["patient_id"]: row for row in csv.DictReader(open(os.path.join(output, "sequence_index.csv")))}
    records = []
    for label_path in sorted(glob_paths(os.path.join(trial, "labels"), "*.csv")):
        with open(label_path, newline="", encoding="utf-8-sig") as f:
            for row_idx, row in enumerate(csv.DictReader(f)):
                patient = row["patient_id"]
                anchor = index[patient]
                if row["split"] != anchor["split"]:
                    raise ValueError(f"Split mismatch for {os.path.basename(trial)}:{patient}")
                positions = list(range_indices(row["input_idx_ranges"]))
                if positions and max(positions) >= int(anchor["row_count"]) - 1:
                    raise ValueError(f"Out-of-range input for {os.path.basename(trial)}:{patient}")
                records.append({"trial_id": os.path.basename(trial), "patient_id": patient,
                                "split": row["split"], "task_name": os.path.splitext(os.path.basename(label_path))[0],
                                "row_idx": row_idx, "label": int(row["label"]),
                                "input_idx_ranges": row["input_idx_ranges"],
                                "input_event_count": len(positions),
                                "anchor_time": row.get("anchor_time", "")})
    path = os.path.join(output, "samples.parquet")
    if os.path.exists(path):
        current = pq.read_table(path).to_pylist()
        if current != records:
            raise ValueError(f"PDS sample index changed: {path}")
    else:
        pq.write_table(pa.Table.from_pylist(records), path, compression="zstd")
    return {"samples": len(records), "signature": file_signature(path),
            "empty_input_samples": sum(row["input_event_count"] == 0 for row in records)}


def build_trial(trial: str, anchors: list[dict], output: str):
    completed = os.path.join(output, "complete.json")
    if os.path.exists(completed):
        info = json.loads(read_text(completed))
        if not all(matches_signature(os.path.join(output, name), info.get("signature", {}).get(name))
                   for name in ("events.parquet", "sequence_index.csv")):
            raise ValueError(f"Completed PDS age shard changed: {output}")
        return info
    os.makedirs(output, exist_ok=True)
    patient_paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob_paths(os.path.join(trial, "patients"), "*.csv")}
    if set(patient_paths) != {str(a["source_subject_id"]) for a in anchors}:
        raise ValueError(f"Age-anchor/patient-file mismatch for trial {os.path.basename(trial)}")
    index, batch, stats = [], [], Counter()
    writer = pq.ParquetWriter(os.path.join(output, "events.parquet.partial"), SCHEMA, compression="zstd")
    offset = 0
    try:
        for anchor in anchors:
            patient = str(anchor["source_subject_id"])
            birth = anchor["inferred_birth_time"]
            if birth is None or anchor["split"] not in {"train", "val", "test"}:
                raise ValueError(f"Bad age anchor for {os.path.basename(trial)}:{patient}")
            rows, times = rows_with_times(patient_paths[patient])
            common = {"trial_id": os.path.basename(trial), "patient_id": patient, "split": anchor["split"]}
            batch.append({**common, "source_index": -1, "time": birth, "age_days": 0.0,
                          "time_imputed": False, "item": "Birth", "code": "MEDS_BIRTH",
                          "description": "Birth", "value": "", "unit": "", "category": "person"})
            for source_index, (row, time) in enumerate(zip(rows, times)):
                batch.append({**common, "source_index": source_index, "time": time,
                              "age_days": (time - birth).total_seconds() / 86400,
                              "time_imputed": not row["Time"].strip(),
                              "item": row["Item"], "code": row["Code"] or row["Item"],
                              "description": row["Description"] or row["Item"],
                              "value": row["Value"], "unit": row["Unit"], "category": row["Category"]})
            index.append({**common, "row_start": offset, "row_count": len(rows) + 1,
                          "age_years": float(anchor["age_years"]), "age_source": anchor["age_source"],
                          "inferred_birth_time": birth.isoformat()})
            offset += len(rows) + 1
            stats[anchor["age_source"]] += 1
            if len(batch) >= 50_000:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    finally:
        writer.close()
    os.replace(os.path.join(output, "events.parquet.partial"), os.path.join(output, "events.parquet"))
    with open(os.path.join(output, "sequence_index.csv"), "w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=list(index[0]))
        csv_writer.writeheader()
        csv_writer.writerows(index)
    label_counts = {}
    splits = {str(a["source_subject_id"]): a["split"] for a in anchors}
    for path in sorted(glob_paths(os.path.join(trial, "labels"), "*.csv")):
        with open(path, newline="", encoding="utf-8-sig") as f:
            labels = list(csv.DictReader(f))
        for label in labels:
            if splits.get(label["patient_id"]) != label["split"]:
                raise ValueError(f"PDS label/age-anchor split mismatch: {path} {label['patient_id']}")
        label_counts[os.path.splitext(os.path.basename(path))[0]] = dict(Counter(x["split"] for x in labels))
    info = {"format": "ehr_state.pds_age_days.v1", "trial_id": os.path.basename(trial),
            "patients": len(index), "events_including_birth": offset,
            "age_source_counts": dict(stats), "label_counts": label_counts,
            "age_anchor_provenance": "Baseline ETHOS PDS subjects.parquet; age range midpoint or site training median",
            "input_selection": "Select source_index from each label's inclusive input_idx_ranges; retain source_index=-1 birth event",
            "signature": {name: file_signature(os.path.join(output, name)) for name in ("events.parquet", "sequence_index.csv")}}
    write_text(completed, json.dumps(info, indent=2) + "\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--baseline-anchors", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    anchors = pq.read_table(args.baseline_anchors).to_pylist()
    by_trial = {}
    for row in anchors:
        by_trial.setdefault(str(row["site_id"]), []).append(row)
    manifest = {}
    for trial, rows in sorted(by_trial.items()):
        info = build_trial(os.path.join(args.input_root, trial), rows, os.path.join(args.output_root, trial))
        manifest[trial] = {**info, "sample_index": build_samples(os.path.join(args.input_root, trial), os.path.join(args.output_root, trial))}
    write_text(os.path.join(args.output_root, "complete.json"), json.dumps({
        "format": "ehr_state.pds_age_days.v1", "source_anchors": str(args.baseline_anchors),
        "source_anchor_signature": file_signature(args.baseline_anchors), "trials": manifest,
    }, indent=2) + "\n")
    print(json.dumps({"trials": len(manifest), "patients": sum(x["patients"] for x in manifest.values()),
                      "events": sum(x["events_including_birth"] for x in manifest.values())}))


if __name__ == "__main__":
    main()
