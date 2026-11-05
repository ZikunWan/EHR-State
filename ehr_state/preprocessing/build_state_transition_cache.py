"""Cache train-only six-hour observation anchors in the existing SFT format.

This creates a separate branch; it never modifies training inputs or launches
training. Prefix indices follow the canonical longitudinal adapter, including
whole timestamp groups, rather than reconstructing a cutoff from rounded ages.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ehr_state.preprocessing.build_posttraining_cache import classify, write_json
from ehr_state.utils import file_signature, matches_signature, read_text

HOUR = 3_600_000_000_000
KEY = np.dtype([("target", "<i2"), ("time", "<i8")])


def observation_anchors(times, categories, admit, discharge):
    within = (times >= admit) & (times < discharge)
    observations = np.unique(times[within & (categories == "measurement")])
    drugs = np.unique(times[within & (categories == "drug_exposure")])
    if len(observations) and len(drugs):
        positions = np.searchsorted(drugs, observations)
        concurrent = (positions < len(drugs)) & (
            drugs[np.minimum(positions, len(drugs) - 1)] == observations
        )
        observations = observations[~concurrent]
    if not len(observations):
        return observations
    windows = (observations - admit) // (6 * HOUR)
    return observations[np.r_[windows[1:] != windows[:-1], True]]


def next_targets(anchors, keys, labels):
    """Return input and test positions, plus within-branch target multiplicity."""
    if not len(anchors) or not len(keys):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.uint16)
    present = np.unique(keys["target"])
    query = np.empty(len(anchors) * len(present), dtype=KEY)
    query["target"] = np.tile(present, len(anchors))
    query["time"] = np.repeat(anchors, len(present))
    positions = np.searchsorted(keys, query, side="right")
    safe = np.minimum(positions, len(keys) - 1)
    good = (positions < len(keys)) & (keys["target"][safe] == query["target"])
    good &= labels[safe] >= 0
    selected = np.flatnonzero(good)
    positions = positions[selected]
    _, inverse, counts = np.unique(positions, return_inverse=True, return_counts=True)
    if len(counts) and counts.max() > np.iinfo(np.uint16).max:
        raise ValueError("Target multiplicity exceeds the cache dtype")
    return selected // len(present), positions, counts[inverse].astype(np.uint16)


def prefix_cutoffs(times, anchors):
    if np.any(np.diff(times) < 0):
        raise ValueError("Canonical chronology cannot represent a safe contiguous prefix")
    cutoffs = np.searchsorted(times, anchors, side="right")
    if np.any(cutoffs == 0) or np.any(times[cutoffs - 1] != anchors):
        raise ValueError("Observation anchor is absent from its canonical patient history")
    return cutoffs.astype(np.int32)


def initialize(args):
    global ROOT, SOURCE, SEGMENTS, PARENTS, TRAIN_MAP, INDEXED, OFFSETS
    global BOUNDS, LABS, LAB_HADM, TARGETS, ICU, LABEL_MAP, SPECS, SCRATCH
    pa.set_cpu_count(1)
    ROOT = args.root
    SOURCE = os.path.join(ROOT, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu")
    index = pd.read_csv(os.path.join(SOURCE, "sequence_index.csv"), dtype={"subject_id": str},
                        keep_default_na=False, low_memory=False)
    SEGMENTS = pd.read_csv(os.path.join(SOURCE, "segments.csv"), keep_default_na=False)
    PARENTS = {str(r.subject_id): (i, r) for i, r in index.iterrows()
               if r.dataset == "mimic_iv" and r.split == "train"}
    TRAIN_MAP = np.full(len(index), -1, dtype=np.int32)
    train = index.split.eq("train").to_numpy()
    TRAIN_MAP[train] = np.arange(int(train.sum()))
    identity = {name: file_signature(os.path.join(SOURCE, name)) for name in
                ("adapter.pt", "sequence_index.csv", "segments.csv")}
    metadata = json.loads(read_text(os.path.join(args.indexed, "complete.json")))
    recorded = metadata["source_cache_identity"]
    if recorded and all(isinstance(value, list) for value in recorded.values()) and recorded != identity:
        raise ValueError("Runtime index does not match the canonical adapter")
    for name, signature in metadata["signatures"].items():
        stat = os.stat(os.path.join(args.indexed, name))
        if [stat.st_size, stat.st_mtime_ns] != signature:
            raise ValueError(f"Changed indexed array: {name}")
    OFFSETS = np.load(os.path.join(args.indexed, "offsets.npy"), mmap_mode="r")
    if not np.array_equal(np.diff(OFFSETS), index.loc[train, "row_count"].to_numpy()):
        raise ValueError("Runtime train-index order differs from the source")
    INDEXED = {key: np.memmap(os.path.join(args.indexed, f"{key}.bin"), mode="r", dtype=dtype,
                              shape=(metadata["events"],))
               for key, dtype in [("times", "float64"), ("event_ids", "int32")]}
    bounds = np.load(args.bounds)
    BOUNDS = {str(int(h)): (int(a), int(d), bool(v)) for h, a, d, v in zip(
        bounds["hadm_id"], bounds["admit_ns"], bounds["discharge_ns"], bounds["valid"])}
    LABS = np.load(os.path.join(ROOT, "input/cache/posttraining/v1/hosp_labs.npy"), mmap_mode="r")
    LAB_HADM = np.ascontiguousarray(LABS["hadm"])
    TARGETS = json.loads(read_text(os.path.join(ROOT, "input/cache/posttraining/v1/measurement_targets.json")))
    ICU = {str(t["itemid"]): (i, t) for i, t in enumerate(TARGETS) if t["source"] == "icu"}
    SPECS = json.loads(read_text(os.path.join(args.semantics, "task_specs.json")))
    LABEL_MAP = np.full((len(TARGETS), 3), -1, dtype=np.int8)
    for i, target in enumerate(TARGETS):
        if SPECS[i + 29]["name"] != target["key"]:
            raise ValueError("Existing task IDs and target order disagree")
        LABEL_MAP[i, target["label_values"]] = np.arange(len(target["label_values"]))
    if len(TARGETS) != 154 or len(ICU) != 13 or len(SPECS) != 183:
        raise ValueError("Unexpected task panel")
    SCRATCH = args.scratch


def build_part(job):
    filename, rows = job
    path = os.path.join(SCRATCH, os.path.splitext(os.path.basename(filename))[0] + ".npz")
    receipt = (os.path.splitext(path)[0] + ".json")
    if os.path.exists(receipt):
        saved = json.loads(read_text(receipt))
        if not matches_signature(path, saved.get("signature")):
            raise ValueError("Changed intermediate cache fragment")
        return saved
    layer = os.path.join((os.path.dirname(SOURCE) or "."), "layer2")
    table = pq.read_table(os.path.join(layer, filename),
                          columns=["time", "time_offset_minutes", "token_id", "category"])
    times = table["time"].cast(pa.timestamp("ns")).cast(pa.int64()).to_numpy()
    categories = table["category"].to_numpy()
    offsets = table["time_offset_minutes"].to_numpy()
    tokens = table["token_id"].to_numpy()
    raw = pq.read_table(os.path.join(ROOT, "preprocessing/posttraining_20261030/inputs/events", os.path.basename(filename)),
                        columns=["encounter_id", "itemid", "time", "numeric_value", "unit", "source_order"],
                        filters=[("source_event_type", "==", "chartevents"),
                                 ("itemid", "in", list(ICU))]).to_pandas()
    icu = {}
    if len(raw):
        raw["target"] = raw.itemid.map({item: i for item, (i, t) in ICU.items()}).astype(np.int16)
        lower = raw.itemid.map({item: t["lower"] for item, (i, t) in ICU.items()})
        upper = raw.itemid.map({item: t["upper"] for item, (i, t) in ICU.items()})
        labels = classify(raw.numeric_value, lower, upper)
        units = raw.itemid.map({item: t["unit"] for item, (i, t) in ICU.items()})
        labels[raw.unit.to_numpy() != units.to_numpy()] = -1
        raw["label"] = labels
        raw = raw.sort_values(["encounter_id", "target", "time", "source_order"], kind="stable")
        raw = raw.drop_duplicates(["encounter_id", "target", "time"], keep="first")
        for hadm, group in raw.groupby("encounter_id", sort=False):
            keys = np.empty(len(group), dtype=KEY)
            keys["target"] = group.target.to_numpy()
            keys["time"] = group.time.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            icu[str(hadm)] = keys, group.label.to_numpy(), group.source_order.to_numpy()
    canonical = {}
    inputs, labs, audit = [], [], Counter()
    task_counts = np.zeros((154, 3), dtype=np.int64)
    covered = set()
    for row in rows:
        admit, discharge, valid = BOUNDS[row["encounter_id"]]
        if not valid:
            continue
        begin = int(row["row_start"])
        end = begin + int(row["row_count"])
        anchors = observation_anchors(times[begin:end], categories[begin:end], admit, discharge)
        audit["candidate_inputs"] += len(anchors)
        if not len(anchors):
            continue
        hadm = np.int32(row["encounter_id"])
        left = np.searchsorted(LAB_HADM, hadm, side="left")
        right = np.searchsorted(LAB_HADM, hadm, side="right")
        tests = LABS[left:right]
        tests = tests[(tests["time"] >= admit) & (tests["time"] <= discharge)]
        keys = np.empty(len(tests), dtype=KEY)
        keys["target"], keys["time"] = tests["target"], tests["time"]
        labels, record_ids = tests["label"], tests["row_id"]
        if row["encounter_id"] in icu:
            k, y, ids = icu[row["encounter_id"]]
            mask = (k["time"] >= admit) & (k["time"] <= discharge)
            keys, labels, record_ids = np.r_[keys, k[mask]], np.r_[labels, y[mask]], np.r_[record_ids, ids[mask]]
        chosen, target, multiplicity = next_targets(anchors, keys, labels)
        count = np.bincount(chosen, minlength=len(anchors))
        usable = count > 0
        audit["inputs_without_valid_future_target"] += int((~usable).sum())
        if not np.any(usable):
            continue
        anchors = anchors[usable]
        count = count[usable].astype(np.int16)
        subject = row["subject_id"]
        if subject not in canonical:
            parent, patient = PARENTS[subject]
            parts = SEGMENTS.iloc[int(patient.segment_start):int(patient.segment_start + patient.segment_count)]
            positions, ages, ranks = [], [], []
            for rank, part in enumerate(parts.itertuples()):
                if part.file != filename:
                    raise ValueError("A patient spans shards; cannot infer a partial prefix")
                pos = np.arange(int(part.row_start), int(part.row_start + part.row_count))
                positions.append(pos)
                ages.append(float(part.base_days) + offsets[pos] / 1440.0)
                ranks.append(np.full(len(pos), rank, dtype=np.int32))
            positions, ages, ranks = map(np.concatenate, (positions, ages, ranks))
            order = np.lexsort((np.arange(len(positions)), ranks, ages))
            physical = positions[order]
            train = int(TRAIN_MAP[parent])
            stored = slice(int(OFFSETS[train]), int(OFFSETS[train + 1]))
            np.testing.assert_array_equal(tokens[physical], INDEXED["event_ids"][stored])
            np.testing.assert_array_equal(ages[order], INDEXED["times"][stored])
            if np.any(np.diff(times[physical]) < 0):
                raise ValueError("A patient prefix is not chronologically safe")
            canonical[subject] = parent, times[physical]
            audit["canonical_patient_histories_verified"] += 1
        parent, physical_times = canonical[subject]
        cutoffs = prefix_cutoffs(physical_times, anchors)
        mapped = LABEL_MAP[keys["target"][target], labels[target]]
        if (mapped < 0).any() or np.any(keys["time"][target] > discharge):
            raise ValueError("Invalid target semantics or admission boundary")
        repeated_anchors = np.repeat(anchors, count)
        if np.any(keys["time"][target] <= repeated_anchors):
            raise ValueError("A target leaked into the observed history")
        inputs.append(dict(sequence_index=np.full(len(anchors), parent, dtype=np.int32),
            cutoff=cutoffs, label_count=count, hadm_id=np.full(len(anchors), hadm, dtype=np.int32),
            anchor_time_ns=anchors, admit_time_ns=np.full(len(anchors), admit, dtype=np.int64),
            discharge_time_ns=np.full(len(anchors), discharge, dtype=np.int64)))
        labs.append(dict(task_id=(29 + keys["target"][target]).astype(np.int16), label=mapped,
            target_time_ns=keys["time"][target], target_record_id=record_ids[target],
            target_repeat_count=multiplicity))
        task_counts += np.bincount(keys["target"][target].astype(np.int64) * 3 + labels[target],
                                   minlength=154 * 3).reshape(154, 3)
        audit["inputs"] += len(anchors)
        audit["labels"] += len(target)
        audit["covered_admissions"] += 1
        covered.add(subject)
    arrays = {}
    for pieces in (inputs, labs):
        if pieces:
            arrays.update({key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]})
    np.savez(path, **arrays)
    report = dict(file=os.path.basename(path), source_file=filename, audit=dict(audit),
                  covered_patients=sorted(covered), task_counts=task_counts.tolist(), signature=file_signature(path))
    write_json(receipt, report)
    return report


def consolidate(args, reports):
    audit, covered = Counter(), set()
    counts = np.zeros((154, 3), dtype=np.int64)
    for report in reports:
        audit.update(report["audit"])
        covered.update(report["covered_patients"])
        counts += report["task_counts"]
    expected = json.loads(read_text(args.expected))
    for old, new in [("usable_inputs", "inputs"), ("supervision_labels", "labels"),
                     ("covered_admissions", "covered_admissions"), ("candidate_inputs", "candidate_inputs")]:
        if expected["audit"][old] != audit[new]:
            raise ValueError(f"Full cache differs from audited counts: {old}")
    if len(covered) != expected["covered_patients"]:
        raise ValueError("Patient coverage differs from the audit")
    for i, row in enumerate(expected["task_counts"]):
        if counts[i].tolist() != [row["label_counts"][str(j)] for j in range(3)]:
            raise ValueError("Per-task class counts differ from the audit")
    n, m = audit["inputs"], audit["labels"]
    if m > np.iinfo(np.int32).max:
        raise ValueError("Label offsets exceed the SFT cache dtype")
    arrays = {key: np.lib.format.open_memmap(os.path.join(args.scratch, f"{key}.npy"), mode="w+", dtype=dtype, shape=(size,))
              for key, dtype, size in [("sequence_index", "int32", n), ("cutoff", "int32", n),
                   ("label_start", "int32", n), ("label_count", "int16", n),
                   ("task_id", "int16", m), ("label", "int8", m)]}
    input_writer = label_writer = None
    offset = label_offset = 0
    try:
        for report in reports:
            if not report["audit"].get("inputs"):
                continue
            path = os.path.join(args.scratch, report["file"])
            if not matches_signature(path, report.get("signature")):
                raise ValueError("Intermediate fragment hash changed")
            with np.load(path) as part:
                size, labels = len(part["cutoff"]), len(part["label"])
                for key in ("sequence_index", "cutoff", "label_count"):
                    arrays[key][offset:offset + size] = part[key]
                arrays["label_start"][offset:offset + size] = label_offset + np.r_[0, part["label_count"].astype(np.int64).cumsum()[:-1]]
                for key in ("task_id", "label"):
                    arrays[key][label_offset:label_offset + labels] = part[key]
                anchors = pa.table({key: part[key] for key in
                    ("hadm_id", "anchor_time_ns", "admit_time_ns", "discharge_time_ns")})
                targets = pa.table({key: part[key] for key in
                    ("target_time_ns", "target_record_id", "target_repeat_count")})
                if input_writer is None:
                    input_writer = pq.ParquetWriter(os.path.join(args.output, "input_metadata.parquet"), anchors.schema, compression="zstd")
                    label_writer = pq.ParquetWriter(os.path.join(args.output, "label_metadata.parquet"), targets.schema, compression="zstd")
                input_writer.write_table(anchors)
                label_writer.write_table(targets)
                offset += size
                label_offset += labels
    finally:
        if input_writer is not None:
            input_writer.close()
            label_writer.close()
    if offset != n or label_offset != m:
        raise ValueError("Consolidated cache is incomplete")
    for array in arrays.values():
        array.flush()
    ranges = np.zeros((n, 2), dtype=np.int32)
    ranges[:, 1] = arrays["cutoff"]
    np.savez(os.path.join(args.output, "inputs.npz"), sequence_source=np.zeros(n, dtype=np.uint8),
             input_idx_ranges=ranges, **{key: arrays[key] for key in
                ("sequence_index", "cutoff", "label_start", "label_count")})
    np.savez(os.path.join(args.output, "labels.npz"), task_id=arrays["task_id"], label=arrays["label"])
    specs = json.loads(read_text(os.path.join(args.semantics, "task_specs.json")))
    for spec in specs[29:]:
        spec["group"] = "future_lab_state"
    write_json(os.path.join(args.output, "task_specs.json"), specs)
    for name in ("prototype_texts.json", "semantic_embeddings.pt"):
        shutil.copyfile(os.path.join(args.semantics, name), os.path.join(args.output, name))
    files = ["inputs.npz", "labels.npz", "input_metadata.parquet", "label_metadata.parquet",
             "task_specs.json", "prototype_texts.json", "semantic_embeddings.pt", "manifest.json"]
    ready = dict(format="ehr_state.supervised_histories.v1", split="train", inputs=n, labels=m,
        tasks=len(specs), active_tasks=154, supervision_group="state_transition", sampling_hours=6,
        covered_admissions=audit["covered_admissions"], covered_patients=len(covered), audit=dict(audit),
        source_cache="input/cache/posttraining/v1", label_weighting="Raw entries; repeat counts retained as metadata, no loss weighting applied",
        training_started=False, signature={name: file_signature(os.path.join(args.output, name)) for name in files},
        task_counts=counts.tolist())
    write_json(os.path.join(args.output, "complete.json"), ready)
    return ready


def prepare(args):
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(args.scratch, exist_ok=True)
    if os.path.exists(os.path.join(args.output, "complete.json")):
        raise FileExistsError("A completed cache already exists")
    source = os.path.join(args.root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu")
    sources = [os.path.join(source, name) for name in ("adapter.pt", "sequence_index.csv", "segments.csv")]
    sources += [args.bounds, args.expected, os.path.join(args.semantics, "complete.json"), __file__]
    sources += [os.path.join(args.root, "input/cache/posttraining/v1", name) for name in
                ("measurement_targets.json", "hosp_labs.npy", "labs_complete.json")]
    sources += [os.path.join(args.root, "preprocessing/posttraining_20261030/inputs/transfer_complete.json")]
    manifest = dict(builder="state_transition_6h.v1", source_signature={str(p): file_signature(p) for p in sources},
        immutable_parent_cache=str(args.semantics), adapter=str(os.path.relpath(source, args.root)),
        input_ranges="Full canonical [0, cutoff) prefix including every same-clock event",
        target_policy="Strict first next within actual admission; invalid first target blocks later ones")
    for path in (os.path.join(args.output, "manifest.json"), os.path.join(args.scratch, "manifest.json")):
        if os.path.exists(path) and json.loads(read_text(path)) != manifest:
            raise ValueError("Inputs or builder changed; use a clean output and scratch directory")
        write_json(path, manifest)
    index = pd.read_csv(os.path.join((os.path.dirname(source) or "."), "layer2/sequence_index.csv"),
                        dtype={"subject_id": str, "encounter_id": str}, keep_default_na=False,
                        low_memory=False)
    index = index.loc[index.dataset.eq("mimic_iv") & index.split.eq("train")]
    if index.groupby("subject_id").file.nunique().max() != 1:
        raise ValueError("Patient histories span shards")
    jobs = [(name, group[["subject_id", "encounter_id", "row_start", "row_count"]].to_dict("records"))
            for name, group in index.groupby("file", sort=False)]
    if args.limit_shards:
        jobs = jobs[:args.limit_shards]
    started, reports = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args,)) as pool:
        for n, report in enumerate(pool.map(build_part, jobs, chunksize=1), 1):
            reports.append(report)
            if n % 250 == 0 or n == len(jobs):
                print(json.dumps(dict(stage="fragments", shards=n, total=len(jobs),
                    inputs=sum(r["audit"].get("inputs", 0) for r in reports),
                    labels=sum(r["audit"].get("labels", 0) for r in reports), seconds=time.time() - started)), flush=True)
    if args.limit_shards:
        write_json(os.path.join(args.output, "smoke.json"), dict(reports=reports))
        return
    ready = consolidate(args, reports)
    print(json.dumps(dict(stage="complete", inputs=ready["inputs"], labels=ready["labels"],
                          seconds=time.time() - started)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "scratch", "bounds", "expected", "semantics", "indexed"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit-shards", type=int, default=0)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
