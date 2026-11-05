"""Build first-year, per-test-day Renji classification using strictly older history."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter

import numpy as np
import pandas as pd
import torch

from ehr_state.datasets.renji.task_info import RECORD_TARGETS
from ehr_state.preprocessing.embed_semantics import encode_texts
from ehr_state.utils import file_signature, glob_paths, read_text, write_text

DAY_NS = 86_400_000_000_000


def daily_targets(frame):
    """Collapse agreeing same-day labels; omit conflicts without inventing an order."""
    records, audit = [], Counter()
    dates = pd.to_datetime(frame["报告日期"], errors="coerce", format="mixed").dt.normalize()
    days = pd.to_numeric(frame["术后天数"], errors="coerce")
    in_year = dates.notna() & days.between(0, 365, inclusive="both")
    audit["raw_rows_in_year"] = int(in_year.sum())
    for task, (column, _) in enumerate(RECORD_TARGETS.values()):
        if column not in frame or column + "_label" not in frame:
            continue
        label = pd.to_numeric(frame[column + "_label"], errors="coerce")
        value = frame[column].astype("string").str.strip().str.lower()
        present = frame[column].notna() & ~value.isin(["", "/", "-", "--", "nan", "none", "未查", "缺失", "待报"])
        selected = in_year & present & label.isin([0, 1])
        candidates = pd.DataFrame({"target_time_ns": dates[selected].to_numpy(dtype="datetime64[ns]").astype("int64"),
                                   "postoperative_day": days[selected], "label": label[selected],
                                   "source_row": np.flatnonzero(selected)})
        grouped = candidates.groupby("target_time_ns", sort=True)
        unique = grouped[["label", "postoperative_day"]].nunique()
        consistent = unique.eq(1).all(axis=1)
        audit["conflicting_patient_day_metric"] += int((~consistent).sum())
        daily = grouped.first().loc[consistent]
        daily["source_row_count"] = grouped.size().loc[consistent]
        audit["same_day_duplicate_rows_collapsed"] += int((daily.source_row_count - 1).sum())
        records.extend(dict(task_id=task, target_time_ns=int(row.Index), label=int(row.label),
                            postoperative_day=float(row.postoperative_day), source_row=int(row.source_row),
                            source_row_count=int(row.source_row_count)) for row in daily.itertuples())
    return sorted(records, key=lambda x: (x["target_time_ns"], x["task_id"])), audit


def strict_prefix(sequence, target_time_ns):
    times = np.asarray(sequence["times"], dtype=np.float64)
    if not np.isfinite(times).all() or np.any(times < 0) or np.any(np.diff(times) < 0):
        raise ValueError("Patient ages must be finite, nonnegative, and ordered")
    birth = int(np.datetime64(sequence["start_time"], "ns").astype(np.int64))
    target_age = (target_time_ns - birth) / DAY_NS + float(sequence.get("time_origin_days", 0.))
    cutoff = int(np.searchsorted(times, target_age, side="left"))
    if cutoff and times[cutoff - 1] >= target_age:
        raise ValueError("Target-day information enters the history")
    if cutoff < len(times) and times[cutoff] < target_age:
        raise ValueError("A historical event was dropped at the date boundary")
    return cutoff


def load_splits(folder):
    result, seen = {}, set()
    for raw, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
        payload = json.loads(read_text(os.path.join(folder, f"{raw}_renji.json")))
        names = {os.path.splitext(os.path.basename(str(value)))[0] for value in payload}
        if seen & names:
            raise ValueError("Fixed patient splits overlap")
        result[name] = names
        seen |= names
    return result


def build(args):
    if os.path.exists(args.output):
        raise FileExistsError("Use a new output directory; old benchmarks remain reproducible")
    os.makedirs(args.output)
    payload = torch.load(os.path.join(args.source, "downstream.pt"), map_location="cpu", weights_only=False)
    if payload["metadata"].get("time_unit") != "days":
        raise ValueError("An age-in-days source cache is required")
    splits = load_splits(args.splits)
    membership = {name: split for split, names in splits.items() for name in names}
    sequences = payload["sequences"]
    records = {split: [] for split in splits}
    audit, raw_signatures = Counter(), {}
    for sequence_index, sequence in enumerate(sequences):
        name = os.path.splitext(os.path.basename(str(sequence["subject_id"])))[0]
        if name not in membership:
            raise ValueError("A cached patient is absent from the fixed split lists")
        path = os.path.join(args.raw, "follow_ups", name + ".csv")
        raw_signatures[os.path.basename(path)] = file_signature(path)
        frame = pd.read_csv(path, low_memory=False)
        targets, counts = daily_targets(frame)
        audit.update(counts)
        dates = {row["target_time_ns"] for row in targets}
        prefixes = {date: strict_prefix(sequence, date) for date in dates}
        for row in targets:
            cutoff = prefixes[row["target_time_ns"]]
            # A synthetic birth anchor alone is not an observed clinical history.
            if cutoff <= 1:
                audit["labels_without_prior_clinical_history"] += 1
                continue
            records[membership[name]].append(dict(sequence_index=sequence_index, cutoff=cutoff,
                sample_length=cutoff, event_observed=0., **row))
        if (sequence_index + 1) % 500 == 0:
            print(json.dumps(dict(stage="patient_records", patients=sequence_index + 1,
                                   labels=sum(map(len, records.values())))), flush=True)
    task_specs, texts = [], {}
    for key, (_, description) in RECORD_TARGETS.items():
        keys = [f"renji:record_year1:{key}:{label}" for label in [0, 1]]
        phrases = [f"The next {description} measurement is within the reference range.",
                   f"The next {description} measurement is outside the reference range."]
        task_specs.append(dict(name=key, type="classification", binary=True, prototype_keys=keys,
                               label_texts=phrases, label_values=[0, 1], prediction_unit="patient-test-date"))
        texts.update(zip(keys, phrases, strict=True))
    metadata = dict(payload["metadata"], task_specs=task_specs, candidate_vocab={},
                    task_protocol="record_year1_strict_before_target_date", postoperative_days=[0, 365],
                    label_meaning={"0": "within reference range", "1": "outside reference range"})
    if "tacrolimus_scope" in metadata:
        metadata["legacy_tacrolimus_scope"] = metadata.pop("tacrolimus_scope")
    metadata["tacrolimus_scope"] = {"task": "per_test_day_binary", "postoperative_days": [0, 365]}
    result = dict(metadata=metadata, sequences=sequences)
    summary = {}
    dtypes = dict(sequence_index="int32", cutoff="int32", sample_length="int32", task_id="int16",
                  label="int8", event_observed="float32", target_time_ns="int64", postoperative_day="float64",
                  source_row="int32", source_row_count="int16")
    for split, rows in records.items():
        columns = {key: np.asarray([row[key] for row in rows], dtype=dtype) for key, dtype in dtypes.items()}
        result[split] = dict(columns=columns, task_types=[0] * len(RECORD_TARGETS), task_output_counts=[2] * len(RECORD_TARGETS))
        unique = {(row["sequence_index"], row["target_time_ns"]) for row in rows}
        summary[split] = dict(labels=len(rows), unique_history_inputs=len(unique), patients=len({x[0] for x in unique}),
            tasks={key: dict(records=int((columns["task_id"] == i).sum()),
                            normal=int(((columns["task_id"] == i) & (columns["label"] == 0)).sum()),
                            abnormal=int(((columns["task_id"] == i) & (columns["label"] == 1)).sum()))
                   for i, key in enumerate(RECORD_TARGETS)})
    torch.save(result, os.path.join(args.output, "downstream.pt"))
    shutil.copyfile(os.path.join(args.source, "component_embeddings.pt"), os.path.join(args.output, "component_embeddings.pt"))
    vectors = encode_texts(list(texts.values()), str(args.text_model), device=torch.device(args.device), batch_size=32)
    torch.save(dict(model_name_or_path=str(args.text_model), embeddings=dict(zip(texts, vectors, strict=True))),
               os.path.join(args.output, "semantic_embeddings.pt"))
    write_text(os.path.join(args.output, "prototype_texts.json"), json.dumps(texts, indent=2) + "\n")
    manifest = dict(source=str(args.source), source_signature={name: file_signature(os.path.join(args.source, name)) for name in ["downstream.pt", "component_embeddings.pt"]},
                    fixed_split_signature={os.path.basename(p): file_signature(p) for p in glob_paths(args.splits, "*_renji.json")},
                    followup_signature=raw_signatures, builder_signature=file_signature(__file__))
    write_text(os.path.join(args.output, "manifest.json"), json.dumps(manifest, indent=2) + "\n")
    ready = dict(tasks=len(RECORD_TARGETS), postoperative_days=[0, 365], summary=summary, audit=dict(audit),
                 source_sequence_patients=len(sequences), patient_splits_unchanged=True,
                 inputs="All history strictly before target calendar date, with exact exclusive prefix indices",
                 labels="Existing per-record doctor-supplied 0/1 labels; do not recompute reference limits",
                 duplicate_policy="Collapse agreeing same-day labels; exclude conflicting same-day metric labels",
                 training_started=False, signature={os.path.basename(p): file_signature(p) for p in (os.path.join(args.output, name) for name in os.listdir(args.output)) if os.path.isfile(p)})
    write_text(os.path.join(args.output, "complete.json"), json.dumps(ready, indent=2) + "\n")
    print(json.dumps(ready), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "raw", "splits", "output", "text-model"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cpu")
    build(parser.parse_args())
