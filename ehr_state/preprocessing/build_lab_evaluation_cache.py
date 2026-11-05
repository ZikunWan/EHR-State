"""Held-out versions of the existing medication and six-hour lab supervision."""
import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ehr_state.preprocessing.build_posttraining_cache import classify, pair_next, write_json
from ehr_state.preprocessing.build_state_transition_cache import (
    KEY,
    next_targets,
    observation_anchors,
    prefix_cutoffs,
)
from ehr_state.utils import file_signature, matches_signature, read_text


def initialize(root, output):
    global ROOT, OUTPUT, SOURCE, PARENTS, SEGMENTS, LABS, LAB_HADM, TARGETS, ICU, BOUNDS, EXCLUDED, DESCRIPTION
    global SIGNATURES, RAW_FILES
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    ROOT, OUTPUT = os.fspath(root), os.fspath(output)
    SOURCE = os.path.join(ROOT, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu")
    SIGNATURES = torch.load(os.path.join(SOURCE, "adapter.pt"), map_location="cpu", weights_only=False)["shard_signatures"]
    RAW_FILES = json.loads(read_text(os.path.join(ROOT, "preprocessing/lab_eval_20261101/inputs/transfer_manifest.json")))
    index = pd.read_csv(os.path.join(SOURCE, "sequence_index.csv"), dtype=str, keep_default_na=False)
    PARENTS = {s.subject_id: (i, s) for i, s in index.iterrows()
               if s.dataset == "mimic_iv" and s.split in ("val", "test")}
    SEGMENTS = pd.read_csv(os.path.join(SOURCE, "segments.csv"), dtype=str, keep_default_na=False)
    LABS = np.load(os.path.join((os.path.dirname(OUTPUT) or "."), "shared/hosp_labs.npy"), mmap_mode="r")
    LAB_HADM = np.ascontiguousarray(LABS["hadm"])
    TARGETS = json.loads(read_text(os.path.join(ROOT, "input/cache/posttraining/v1/measurement_targets.json")))
    ICU = {str(t["itemid"]): (i, t) for i, t in enumerate(TARGETS) if t["source"] == "icu"}
    frame = pd.read_csv(os.path.join(ROOT, "preprocessing/lab_eval_20261101/admissions.csv.gz"),
                        usecols=["subject_id", "hadm_id", "admittime", "dischtime"])
    admit = pd.to_datetime(frame.admittime, errors="coerce").to_numpy(dtype="datetime64[ns]").astype(np.int64)
    discharge = pd.to_datetime(frame.dischtime, errors="coerce").to_numpy(dtype="datetime64[ns]").astype(np.int64)
    BOUNDS = {str(int(h)): (int(a), int(d), a != np.iinfo(np.int64).min and d > a)
              for h, a, d in zip(frame.hadm_id, admit, discharge)}
    scope = json.loads(read_text(os.path.join(ROOT, "preprocessing/drug_combination_scope_20261029/proposed_action_scope.json")))
    EXCLUDED = {r["code"] for r in scope["excluded_codes"]}
    DESCRIPTION = re.compile(scope["excluded_description_pattern"])


def build_part(filename):
    path = os.path.join(OUTPUT, os.path.splitext(os.path.basename(filename))[0] + ".parquet")
    marker = (os.path.splitext(path)[0] + ".json")
    if os.path.exists(marker):
        report = json.loads(read_text(marker))
        if not matches_signature(path, report.get("signature")):
            raise ValueError("Changed held-out fragment")
        return report
    layer_path = os.path.join((os.path.dirname(SOURCE) or "."), "layer2", filename)
    if SIGNATURES is not None:
        stat = os.stat(layer_path)
        if [stat.st_size, stat.st_mtime_ns] != SIGNATURES[filename]:
            raise ValueError("Canonical event shard changed after adapter preparation")
    table = pq.read_table(layer_path,
        columns=["subject_id", "encounter_id", "source_order", "time", "time_offset_minutes",
                 "token_id", "sequence_id", "split", "category"]).to_pandas()
    # Prefixes retain all previous admissions belonging to this held-out patient.
    table = table.loc[table.split.isin(["val", "test"]) & table.subject_id.isin(PARENTS)].copy()
    raw_path = os.path.join(ROOT, "preprocessing/lab_eval_20261101/inputs/events", os.path.basename(filename))
    if os.stat(raw_path).st_size != RAW_FILES[filename]["bytes"]:
        raise ValueError("Transferred held-out raw fragment changed")
    raw = pq.read_table(raw_path).to_pandas()
    if not raw.split.isin(["val", "test"]).all():
        raise ValueError("Evaluation raw fragment contains training events")
    raw = raw.loc[raw.subject_id.isin(PARENTS)]
    records, audit = [], Counter()
    for subject, events in table.groupby("subject_id", sort=False):
        parent, patient = PARENTS[subject]
        if not events.split.eq(patient.split).all():
            raise ValueError("Patient split differs between parent and event cache")
        parts = SEGMENTS.iloc[int(patient.segment_start):int(patient.segment_start) + int(patient.segment_count)]
        if any(parts.file != filename):
            raise ValueError("Held-out patient spans source shards")
        bases = dict(zip(parts.source_sequence_id, parts.base_days.astype(float)))
        ranks = dict(zip(parts.source_sequence_id, range(len(parts))))
        events = events.assign(age=events.sequence_id.map(bases) + events.time_offset_minutes / 1440.,
                               rank=events.sequence_id.map(ranks)).sort_values(["age", "rank"], kind="stable")
        if len(events) != int(patient.row_count):
            raise ValueError("Incomplete canonical patient history")
        times = events.time.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        ages = events.age.to_numpy()
        if np.any(np.diff(times) < 0) or not np.isfinite(ages).all():
            audit["unsafe_patient_histories_excluded"] += 1
            continue
        valid_prefix = np.cumsum(ages >= 0)
        events = events.assign(position=np.arange(len(events), dtype=np.int32))
        source_rows = raw.loc[raw.subject_id.eq(subject)]
        drug_rows = source_rows.loc[source_rows.source_event_type.isin(["emar", "inputevents"])
            & ~source_rows.code.isin(EXCLUDED)
            & ~source_rows.description.str.contains(DESCRIPTION, na=False)]
        drugs = drug_rows.merge(events.loc[events.category.eq("drug_exposure"),
            ["encounter_id", "source_order", "position", "time"]],
            on=["encounter_id", "source_order"], suffixes=("", "_cache"), validate="one_to_one")
        if len(drugs) and not (drugs.time == drugs.time_cache).all():
            raise ValueError("Medication time differs from canonical input")
        for hadm, admission in events.groupby("encounter_id", sort=False):
            if not hadm or hadm not in BOUNDS:
                continue
            admit, discharge, valid_bounds = BOUNDS[hadm]
            left, right = np.searchsorted(LAB_HADM, np.int32(hadm), side="left"), np.searchsorted(LAB_HADM, np.int32(hadm), side="right")
            tests = pd.DataFrame.from_records(LABS[left:right])
            icu_rows = source_rows.loc[source_rows.encounter_id.eq(hadm)
                & source_rows.source_event_type.eq("chartevents") & source_rows.itemid.isin(ICU)]
            pieces = []
            for itemid, group in icu_rows.groupby("itemid", sort=False):
                target_id, target = ICU[itemid]
                labels = classify(group.numeric_value, np.full(len(group), target["lower"]),
                                  np.full(len(group), target["upper"]))
                labels[group.unit.to_numpy() != target["unit"]] = -1
                pieces.append(pd.DataFrame(dict(hadm=int(hadm), target=target_id,
                    time=group.time.to_numpy(dtype="datetime64[ns]").astype(np.int64),
                    row_id=group.source_order.to_numpy(), label=labels)))
            if pieces:
                icu = pd.concat(pieces).sort_values(["target", "time", "row_id"], kind="stable").drop_duplicates(["target", "time"], keep="first")
                tests = pd.concat([tests, icu], ignore_index=True)
            tests = tests.sort_values(["target", "time", "row_id"], kind="stable").reset_index(drop=True)
            if not len(tests):
                continue
            admission_drugs = drugs.loc[drugs.encounter_id.eq(hadm)].copy()
            admission_drugs["time"] = admission_drugs.time.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            admission_drugs = admission_drugs.sort_values(["time", "position"], kind="stable").drop_duplicates("time", keep="last").reset_index(drop=True)
            anchors, chosen = pair_next(admission_drugs, tests)
            if len(chosen):
                selected, targets = admission_drugs.iloc[anchors], tests.iloc[chosen]
                cutoffs = selected.position.to_numpy(dtype=np.int32) + 1
                good = valid_prefix[cutoffs - 1] > 0
                records.append(pd.DataFrame(dict(sequence_index=parent, cutoff=cutoffs[good],
                    target_id=targets.target.to_numpy()[good], raw_label=targets.label.to_numpy()[good],
                    anchor_time_ns=selected.time.to_numpy()[good], target_time_ns=targets.time.to_numpy()[good],
                    target_record_id=targets.row_id.to_numpy()[good], hadm_id=int(hadm),
                    branch=0, split=0 if patient.split == "val" else 1)))
            if not valid_bounds:
                audit["invalid_admission_bounds"] += 1
                continue
            clocks = observation_anchors(admission.time.to_numpy(dtype="datetime64[ns]").astype(np.int64),
                admission.category.to_numpy(), admit, discharge)
            bounded = tests.loc[tests.time.between(admit, discharge)]
            keys = np.empty(len(bounded), dtype=KEY)
            keys["target"], keys["time"] = bounded.target.to_numpy(), bounded.time.to_numpy()
            anchor_ids, target_ids, _ = next_targets(clocks, keys, bounded.label.to_numpy())
            if len(target_ids):
                chosen_clocks = clocks[anchor_ids]
                cutoffs = prefix_cutoffs(times, chosen_clocks)
                good = valid_prefix[cutoffs - 1] > 0
                targets = bounded.iloc[target_ids]
                records.append(pd.DataFrame(dict(sequence_index=parent, cutoff=cutoffs[good],
                    target_id=targets.target.to_numpy()[good], raw_label=targets.label.to_numpy()[good],
                    anchor_time_ns=chosen_clocks[good], target_time_ns=targets.time.to_numpy()[good],
                    target_record_id=targets.row_id.to_numpy()[good], hadm_id=int(hadm),
                    branch=1, split=0 if patient.split == "val" else 1)))
    columns = ["sequence_index", "cutoff", "target_id", "raw_label", "anchor_time_ns",
               "target_time_ns", "target_record_id", "hadm_id", "branch", "split"]
    frame = pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=columns)
    counts = np.zeros((2, 2, 154, 3), dtype=np.int64)
    if len(frame):
        frame = frame.sort_values(["split", "branch", "sequence_index", "cutoff", "target_id"], kind="stable")
        if not (frame.target_time_ns > frame.anchor_time_ns).all():
            raise ValueError("Future label leaked into the observed history")
        packed = (((frame.split.to_numpy() * 2 + frame.branch.to_numpy()) * 154
                   + frame.target_id.to_numpy()) * 3 + frame.raw_label.to_numpy()).astype(np.int64)
        counts = np.bincount(packed, minlength=2*2*154*3).reshape(2, 2, 154, 3)
    dtypes = dict(sequence_index="int32", cutoff="int32", target_id="int16", raw_label="int8",
                  anchor_time_ns="int64", target_time_ns="int64", target_record_id="int64",
                  hadm_id="int32", branch="int8", split="int8")
    frame = frame.astype(dtypes)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="zstd")
    report = dict(file=os.path.basename(path), rows=len(frame), counts=counts.tolist(), audit=dict(audit), signature=file_signature(path))
    write_json(marker, report)
    return report


def class_quotas(counts, cap):
    counts = np.asarray(counts, dtype=np.int64)
    if cap <= 0 or counts.sum() <= cap:
        return counts.copy()
    if cap < np.count_nonzero(counts):
        raise ValueError("Sample cap cannot retain every observed class")
    expected = counts * (cap / counts.sum())
    quotas = np.minimum(counts, np.maximum(counts > 0, np.floor(expected).astype(np.int64)))
    while quotas.sum() < cap:
        quotas[np.argmax(np.where(quotas < counts, expected-quotas, -np.inf))] += 1
    while quotas.sum() > cap:
        quotas[np.argmax(np.where(quotas > 1, quotas-expected, -np.inf))] -= 1
    return quotas


def sample_rows(frame, counts, cap, seed):
    """Uniform history priorities share computation across targets without seeing predictions."""
    quotas = np.stack([class_quotas(c, cap) for c in counts.reshape(-1, 3)]).reshape(counts.shape)
    if not len(frame):
        return frame.copy()
    groups = (((frame.split.to_numpy(dtype=np.int64) * 2 + frame.branch.to_numpy()) * 154
               + frame.target_id.to_numpy()) * 3 + frame.raw_label.to_numpy())
    np.testing.assert_array_equal(np.bincount(groups, minlength=counts.size), counts.ravel())
    if cap <= 0:
        return frame.copy()
    # SplitMix64: a fixed pseudorandom priority for each unique observed history.
    priority = (frame.sequence_index.to_numpy(dtype=np.uint64) << np.uint64(32)) | frame.cutoff.to_numpy(dtype=np.uint64)
    with np.errstate(over="ignore"):
        priority = priority + np.uint64(seed) + np.uint64(0x9e3779b97f4a7c15)
        priority = (priority ^ (priority >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        priority = (priority ^ (priority >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        priority ^= priority >> np.uint64(31)
    order = np.lexsort((frame.record_uid.to_numpy(), priority, groups))
    sorted_groups = groups[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_groups)) + 1]
    ranks = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    keep = order[ranks < quotas.ravel()[sorted_groups]]
    return frame.iloc[np.sort(keep)].copy()


def sample(args, reports, destination=None):
    destination = os.fspath(destination) if destination is not None else (os.path.dirname(args.output) or ".")
    os.makedirs(destination, exist_ok=True)
    counts = sum(np.asarray(r["counts"], dtype=np.int64) for r in reports)
    pieces = []
    for file_id, report in enumerate(reports):
        if not report["rows"]:
            continue
        path = os.path.join(args.output, report["file"])
        if not matches_signature(path, report.get("signature")):
            raise ValueError("Candidate fragment changed before sampling")
        frame = pq.read_table(path).to_pandas()
        frame["record_uid"] = (np.uint64(file_id) << np.uint64(32)) | frame.index.to_numpy(dtype=np.uint64)
        pieces.append(frame)
    rows = sample_rows(pd.concat(pieces, ignore_index=True), counts, args.cap, args.seed)
    selected = {(s, b): [rows.iloc[ids]] for (s, b), ids in rows.groupby(["split", "branch"], sort=False).indices.items()}
    specs = json.loads(read_text(os.path.join(args.semantics, "task_specs.json")))[29:]
    label_map = np.full((154, 3), -1, dtype=np.int8)
    task_specs = []
    for i, spec in enumerate(specs):
        label_map[i, spec["label_values"]] = np.arange(len(spec["label_values"]))
        task_specs.append(dict(spec, name="lab_"+spec["name"].replace(":", "_").replace("/", "_"),
                              task_id=i, source_task_id=29+i, source_task_name=spec["name"]))
    summary = {}
    for branch, name in enumerate(["medication", "observation"]):
        directory = os.path.join(destination, name)
        os.makedirs(directory, exist_ok=True)
        payload = dict(metadata=dict(time_unit="days", task_specs=task_specs,
            task_protocol="heldout_"+name+"_first_next_test", sequence_cache="v5_diagnoses",
            sample_cap_per_task=args.cap, seed=args.seed,
            sampling="all eligible records" if args.cap <= 0 else "class-proportional shared history priority"))
        for split, split_name in enumerate(["validation", "test"]):
            rows = pd.concat(selected[split, branch], ignore_index=True).sort_values(
                ["sequence_index", "cutoff", "target_id"], kind="stable")
            columns = {k: rows[k].to_numpy() for k in rows.columns if k not in ("branch", "split")}
            columns["task_id"] = columns.pop("target_id").astype(np.int16)
            columns["label"] = label_map[columns["task_id"], columns["raw_label"]]
            actual = np.bincount(columns["task_id"].astype(np.int64)*3 + columns["raw_label"],
                                 minlength=154*3).reshape(154, 3)
            expected = np.stack([class_quotas(c, args.cap) for c in counts[split, branch]])
            np.testing.assert_array_equal(actual, expected)
            payload[split_name] = dict(columns=columns)
            summary[name+"_"+split_name] = dict(labels=len(rows),
                inputs=len(rows.drop_duplicates(["sequence_index", "cutoff"])),
                admissions=rows.hadm_id.nunique(), patient_sequences=rows.sequence_index.nunique(),
                task_counts=np.bincount(columns["task_id"], minlength=154).tolist(),
                unsupported_source_class_labels=int((columns["label"] < 0).sum()))
        torch.save(payload, os.path.join(directory, "downstream.pt"))
        write_json(os.path.join(directory, "complete.json"), dict(summary=summary, signature=file_signature(os.path.join(directory, "downstream.pt"))))
    write_json(os.path.join(destination, "summary.json"), dict(full_class_counts=counts.tolist(), selected=summary,
        cap_per_task=args.cap, seed=args.seed, training_changed=False, tasks=154,
        sources=dict(hosp=141, icu=13)))
    print(json.dumps(dict(stage="sampled", **summary)), flush=True)


def prepare(args):
    os.makedirs(args.output, exist_ok=True)
    base = os.path.join(args.root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses")
    index = pd.read_csv(os.path.join(base, "layer2/sequence_index.csv"), dtype=str, keep_default_na=False)
    rows = index.loc[index.dataset.eq("mimic_iv") & index.split.isin(["val", "test"])]
    if rows.groupby("subject_id").file.nunique().max() != 1:
        raise ValueError("Held-out patient spans shards")
    while not os.path.exists(os.path.join((os.path.dirname(args.output) or "."), "shared/labs_complete.json")):
        print(json.dumps(dict(stage="waiting_for_heldout_lab_scan")), flush=True)
        time.sleep(15)
    while not os.path.exists(os.path.join(args.root, "preprocessing/lab_eval_20261101/inputs/transfer_complete.json")):
        print(json.dumps(dict(stage="waiting_for_heldout_event_transfer")), flush=True)
        time.sleep(15)
    source = os.path.join(base, "ntp_adapter_patient_mimic_hospital_eicu")
    tracked = [os.path.join(source, name) for name in ("adapter.pt", "sequence_index.csv", "segments.csv")]
    tracked += [os.path.join((os.path.dirname(args.output) or "."), "shared/labs_complete.json"),
                os.path.join(args.root, "preprocessing/lab_eval_20261101/inputs/transfer_manifest.json"),
                os.path.join(args.root, "preprocessing/lab_eval_20261101/admissions.csv.gz"),
                os.path.join(args.root, "input/cache/posttraining/v1/measurement_targets.json"),
                os.path.join(args.semantics, "task_specs.json"), __file__]
    manifest = dict(format="ehr_state.heldout_lab_candidates.v1", splits=["val", "test"],
        source_signature={str(p): file_signature(p) for p in tracked},
        rules=dict(medication="Mirror latest eligible medication to first next test; same hadm; invalid first blocks later tests",
                   observation="Mirror last non-drug measurement clock in each admission-relative 6h window; strictly future first test before discharge"))
    path = os.path.join((os.path.dirname(args.output) or "."), "manifest.json")
    if os.path.exists(path) and json.loads(read_text(path)) != manifest:
        raise ValueError("Held-out cache inputs changed; use a fresh output directory")
    write_json(path, manifest)
    lab_path = os.path.join((os.path.dirname(args.output) or "."), "shared/hosp_labs.npy")
    if not matches_signature(lab_path, json.loads(read_text(os.path.join(os.path.dirname(lab_path), "labs_complete.json"))).get("signature")):
        raise ValueError("Held-out raw lab array changed")
    files = sorted(rows.file.unique())
    started, reports = time.monotonic(), []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(str(args.root), str(args.output))) as pool:
        for n, report in enumerate(pool.map(build_part, files, chunksize=1), 1):
            reports.append(report)
            if n % 100 == 0 or n == len(files):
                progress = dict(stage="candidates", shards=n, total_shards=len(files),
                                labels=sum(x["rows"] for x in reports), seconds=time.monotonic()-started)
                write_json(os.path.join((os.path.dirname(args.output) or "."), "progress.json"), progress)
                print(json.dumps(progress), flush=True)
    write_json(os.path.join((os.path.dirname(args.output) or "."), "candidate_files.json"), reports)
    sample(args, reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--semantics", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
