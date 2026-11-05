"""Build train-only outcome and medication-to-next-observation supervision.

The cache references immutable v5 histories. Targets are separate from input
events; no future medications, measurement times, or values are supplied as
conditions. This module performs preprocessing only, never model training.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ehr_state.utils import file_signature, glob_paths, matches_signature, read_text, write_text

DAY_NS = 86_400_000_000_000
LAB_DTYPE = np.dtype([("hadm", "<i4"), ("target", "<i2"), ("time", "<i8"),
                      ("row_id", "<i8"), ("label", "i1")])


def write_json(path, data):
    write_text(os.fspath(path), json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def log(**data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def classify(values, lower, upper):
    values, lower, upper = map(lambda a: np.asarray(a, dtype=float), (values, lower, upper))
    valid = np.isfinite(values) & np.isfinite(lower) & np.isfinite(upper) & (lower < upper)
    return np.where(valid, np.where(values < lower, 0, np.where(values > upper, 2, 1)), -1).astype(np.int8)


def pair_next(drugs, tests):
    """One first-next test per latest-medication context and target, before validity.

    Inputs concern ONE admission. Same-clock test ties have already been
    resolved by original row identity. Drug times must be sorted; their indices
    are positions in the complete patient history, including diagnoses.
    """
    if not len(drugs) or not len(tests):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    positions = np.searchsorted(drugs["time"].to_numpy(), tests["time"].to_numpy(), side="left") - 1
    chosen = np.flatnonzero(positions >= 0)
    if not len(chosen):
        return chosen, chosen
    # Multiple tests with no intervening medication share an anchor. Only its
    # first test is next; an invalid first test blocks later tests as well.
    keys = pd.DataFrame({"anchor": positions[chosen], "target": tests["target"].to_numpy()[chosen]})
    chosen = chosen[~keys.duplicated().to_numpy()]
    chosen = chosen[tests["label"].to_numpy()[chosen] >= 0]
    return positions[chosen], chosen


def prepare_labs(inputs, output, targets, admission_ids):
    dest = os.path.join(output, "hosp_labs.npy")
    marker = os.path.join(output, "labs_complete.json")
    if os.path.exists(marker):
        if not matches_signature(dest, json.loads(read_text(marker)).get("signature")):
            raise ValueError("Previously prepared lab array changed")
        return
    catalog = json.loads(read_text(os.path.join(inputs, "input_catalog.json")))
    code_to_target = {t["code"]: i for i, t in enumerate(targets) if t["source"] == "hosp"}
    exact, fallback = defaultdict(set), defaultdict(set)
    for row in catalog["labevents_item_lookup"]:
        if row["code"] in code_to_target:
            target = code_to_target[row["code"]]
            exact[(int(row["itemid"]), str(row["unit"]).strip())].add(target)
            fallback[int(row["itemid"])].add(target)
    # Preserve unresolved units as invalid observations of every plausible
    # target for that item. They block skipping ahead to a more convenient test.
    pieces, scanned = [], 0
    columns = ["labevent_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom", "ref_range_lower", "ref_range_upper"]
    for chunk in pd.read_csv(os.path.join(inputs, "hosp/labevents.csv.gz"), usecols=columns, chunksize=1_000_000):
        scanned += len(chunk)
        chunk = chunk.loc[chunk.hadm_id.isin(admission_ids) & chunk.itemid.isin(fallback)].copy()
        if len(chunk):
            chunk["valueuom"] = chunk.valueuom.fillna("").str.strip()
            groups = chunk.groupby(["itemid", "valueuom"], sort=False)
            for (itemid, unit), group in groups:
                matched = exact.get((int(itemid), unit), set())
                candidates = matched if len(matched) == 1 else fallback[int(itemid)]
                labels = classify(group.valuenum, group.ref_range_lower, group.ref_range_upper)
                if len(matched) != 1:
                    labels[:] = -1
                times = pd.to_datetime(group.charttime, errors="coerce").to_numpy(dtype="datetime64[ns]").astype(np.int64)
                valid_time = times != np.iinfo(np.int64).min
                for target in candidates:
                    rows = np.empty(int(valid_time.sum()), dtype=LAB_DTYPE)
                    rows["hadm"] = group.hadm_id.to_numpy()[valid_time]
                    rows["target"] = target
                    rows["time"] = times[valid_time]
                    rows["row_id"] = group.labevent_id.to_numpy()[valid_time]
                    rows["label"] = labels[valid_time]
                    pieces.append(rows)
        if scanned % 10_000_000 == 0:
            log(stage="raw_labs", scanned=scanned)
    if not pieces:
        raise ValueError("No source training lab records")
    labs = np.concatenate(pieces)
    del pieces
    order = np.lexsort((labs["row_id"], labs["time"], labs["target"], labs["hadm"]))
    labs = labs[order]
    first = np.ones(len(labs), dtype=bool)
    first[1:] = (labs["hadm"][1:] != labs["hadm"][:-1]) | (labs["target"][1:] != labs["target"][:-1]) | (labs["time"][1:] != labs["time"][:-1])
    labs = labs[first]
    np.save(dest, labs, allow_pickle=False)
    write_json(marker, dict(raw_rows=scanned, observations=len(labs), valid=int((labs["label"] >= 0).sum()), signature=file_signature(dest)))
    log(stage="labs_complete", observations=len(labs))


def prepare_clinical(root, output, index, segments):
    tasks, reports = [], []
    mimic_map = {r.subject_id: i for i, r in index.iterrows() if r.dataset == "mimic_iv" and r.split == "train"}
    parent = dict(zip(index.sequence_id, index.index))
    stay_map = {}
    for r in segments.itertuples():
        if r.source_sequence_id.startswith("eicu:stay:") and index.iloc[parent[r.sequence_id]].split == "train":
            stay_map[r.source_sequence_id.split(":")[-1]] = (parent[r.sequence_id], float(r.base_days))
    for dataset, cache_name in [("mimic_iv", "ehr_bench"), ("eicu", "genhpf")]:
        cache_path = os.path.join(root, "input/cache", cache_name, "downstream_age_days.pt")
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        cols = payload["train"]["columns"]
        if "event_ranges" in cols or "input_idx_ranges" in cols:
            raise ValueError("Explicit source-index ranges require exact migration; refusing a time-only fallback")
        if dataset == "mimic_iv":
            native_index_path = os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days/sequence_index.csv")
        else:
            # The original stay index is shared by the old downstream adapter.
            candidates = [os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/legacy_eicu/sequence_index.csv"),
                os.path.join(root, "input/cache/genhpf/adapter_age_days/sequence_index.csv"),
                os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v2/ntp_adapter_age_days/sequence_index.csv"),
                os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v4_amount_preferred/ntp_adapter_age_days/sequence_index.csv"),
                os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v3_fixed_splits/ntp_adapter_age_days/sequence_index.csv")]
            native_index_path = next((p for p in candidates if os.path.exists(p)), None)
            if native_index_path is None:
                raise FileNotFoundError("Authoritative eICU native downstream sequence index is absent")
        native_index = pd.read_csv(native_index_path, dtype=str, keep_default_na=False)
        if int(cols["sequence_index"].max()) >= len(native_index):
            raise ValueError("Native task index is outside its original sequence table")
        if dataset == "mimic_iv":
            native_mapping = native_index.subject_id.map(mimic_map).fillna(-1).to_numpy(dtype=np.int32)
        else:
            native_stays = [stay_map.get(stay, (-1, np.nan)) for stay in native_index.stay_id]
            native_mapping = np.array([entry[0] for entry in native_stays], dtype=np.int32)
            native_bases = np.array([entry[1] for entry in native_stays])
        for old_id, spec in enumerate(payload["metadata"]["task_specs"]):
            if spec["type"] != "classification" or spec["name"].casefold() == "diagnosis":
                continue
            task_id = len(tasks)
            tasks.append(dict(spec, dataset=dataset, task_id=task_id, group="clinical_outcome"))
            selected = np.flatnonzero(cols["task_id"] == old_id)
            old_seq = cols["sequence_index"][selected]
            if dataset == "mimic_iv":
                mappings = native_mapping[old_seq]
                cutoff_age = np.full(len(selected), np.nan)
            else:
                mappings = native_mapping[old_seq]
                cutoff_age = native_bases[old_seq] + cols["cutoff_hours"][selected] / 24.0
            mappings = np.asarray(mappings, dtype=np.int32)
            keep = mappings >= 0
            # Native MIMIC outcome histories include emergency events absent
            # from the admission-only NTP adapter. Keep the authoritative
            # source history instead of giving ED tasks an empty/future prefix.
            output_indices = old_seq if dataset == "mimic_iv" else mappings
            frame = pd.DataFrame(dict(sequence_index=output_indices[keep], task_id=task_id,
                sequence_source=1 if dataset == "mimic_iv" else 0,
                label=cols["label"][selected][keep].astype(np.int16),
                cutoff_time_ns=cols["cutoff_time_ns"][selected][keep], cutoff_age_days=cutoff_age[keep],
                source_record_index=selected[keep]))
            if len(frame) and (frame.label.min() < 0 or frame.label.max() >= len(spec["prototype_keys"])):
                raise ValueError("Outcome label outside its declared classes")
            filename = f"clinical/{dataset}.{spec['name']}.parquet"
            os.makedirs(os.path.join(output, "clinical"), exist_ok=True)
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), os.path.join(output, filename), compression="zstd")
            reports.append(dict(file=filename, task_id=task_id, source_train_rows=len(selected),
                rows=len(frame), outside_current_train=int((~keep).sum()),
                history_adapter="input/cache/ehr_bench/patient/adapter_age_days" if dataset == "mimic_iv" else "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu",
                signature=file_signature(os.path.join(output, filename))))
            log(stage="clinical", dataset=dataset, task=spec["name"], rows=len(frame), excluded=int((~keep).sum()))
    if len(tasks) != 29:
        raise ValueError(f"Expected 18 MIMIC + 11 eICU tasks, got {len(tasks)}")
    write_json(os.path.join(output, "clinical_complete.json"), dict(tasks=tasks, files=reports,
        samples=sum(r["rows"] for r in reports), source_boundary="Native downstream caches, with their native time boundaries; MEDS row ranges are not indices in these histories"))
    return tasks


def initialize_worker(root, inputs, output, targets, index, segments, excluded_codes, description_pattern):
    global ROOT, INPUTS, OUTPUT, TARGETS, INDEX, SEGMENTS, LABS, LAB_HADM, EXCLUDED, DESCRIPTION, PARENT, PATIENT_SEGMENTS
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    ROOT, INPUTS, OUTPUT, TARGETS, INDEX, SEGMENTS = root, inputs, output, targets, index, segments
    LABS = np.load(os.path.join(output, "hosp_labs.npy"), mmap_mode="r", allow_pickle=False)
    # searchsorted copies a non-contiguous structured field on every call.
    # Materialize its compact key once, rather than repeatedly scanning 56M rows.
    LAB_HADM = np.ascontiguousarray(LABS["hadm"])
    EXCLUDED, DESCRIPTION = set(excluded_codes), re.compile(description_pattern)
    PARENT = {r.subject_id: i for i, r in index.iterrows() if r.dataset == "mimic_iv" and r.split == "train"}
    PATIENT_SEGMENTS = segments.groupby("sequence_id", sort=False)


def build_shard(filename):
    source = os.path.join(INPUTS, "events", filename)
    dest = os.path.join(OUTPUT, "measurements", filename)
    marker = (os.path.splitext(dest)[0] + ".json")
    if os.path.exists(marker):
        saved = json.loads(read_text(marker))
        if not matches_signature(dest, saved.get("signature")):
            raise ValueError("Cached output changed")
        return saved
    raw = pq.read_table(source).to_pandas()
    table = pq.read_table(os.path.join(ROOT, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/layer2/events", filename),
        columns=["subject_id", "encounter_id", "source_order", "time", "time_offset_minutes", "token_id", "sequence_id", "split", "category"]).to_pandas()
    table = table.loc[table.split.eq("train")].copy()
    records, audit = [], Counter()
    icu_targets = {str(t["itemid"]): (i, t) for i, t in enumerate(TARGETS) if t["source"] == "icu"}
    for subject, events in table.groupby("subject_id", sort=False):
        parent = PARENT.get(subject)
        if parent is None:
            continue
        seq_id = INDEX.iloc[parent].sequence_id
        parts = PATIENT_SEGMENTS.get_group(seq_id)
        rank = {r.source_sequence_id: i for i, r in enumerate(parts.itertuples())}
        base = {r.source_sequence_id: float(r.base_days) for r in parts.itertuples()}
        # Reconstruct exactly the native patient's age/segment/physical-row sort.
        events["age"] = events.sequence_id.map(base) + events.time_offset_minutes / 1440.0
        events["rank"] = events.sequence_id.map(rank)
        events = events.sort_values(["age", "rank"], kind="stable").copy()
        if len(events) != int(INDEX.iloc[parent].row_count):
            raise ValueError("Patient segments do not all reside in this source shard")
        events["position"] = np.arange(len(events), dtype=np.int32)
        source_rows = raw.loc[raw.subject_id.eq(subject)]
        raw_drugs = source_rows.loc[source_rows.source_event_type.isin(["emar", "inputevents"]) &
            ~source_rows.code.isin(EXCLUDED) & ~source_rows.description.str.contains(DESCRIPTION, na=False)]
        drug_events = events.loc[events.category.eq("drug_exposure")]
        drugs = raw_drugs.merge(drug_events[["encounter_id", "source_order", "position", "time"]],
            on=["encounter_id", "source_order"], suffixes=("", "_cache"), validate="one_to_one")
        if len(drugs) and not (drugs.time == drugs.time_cache).all():
            raise ValueError("Raw/cache medication time mismatch")
        audit["eligible_medication_tokens"] += len(drugs)
        for hadm, admission_drugs in drugs.groupby("encounter_id", sort=False):
            if not hadm:
                continue
            admission_drugs = admission_drugs.copy()
            admission_drugs["time"] = admission_drugs.time.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            admission_drugs = admission_drugs.sort_values(["time", "position"], kind="stable").drop_duplicates("time", keep="last").reset_index(drop=True)
            # Match key dtype: a Python int promotes the entire 56M-row int32
            # index to int64 for every scalar lookup in NumPy 2.x.
            admission_key = np.int32(hadm)
            first = np.searchsorted(LAB_HADM, admission_key, side="left")
            last = np.searchsorted(LAB_HADM, admission_key, side="right")
            tests = pd.DataFrame.from_records(LABS[first:last])
            icu = source_rows.loc[source_rows.encounter_id.eq(hadm) & source_rows.source_event_type.eq("chartevents") & source_rows.itemid.isin(icu_targets)].copy()
            icu_parts = []
            for itemid, group in icu.groupby("itemid", sort=False):
                target_id, target = icu_targets[itemid]
                labels = classify(group.numeric_value, np.full(len(group), target["lower"]), np.full(len(group), target["upper"]))
                labels[group.unit.to_numpy() != target["unit"]] = -1
                icu_parts.append(pd.DataFrame(dict(hadm=int(hadm), target=target_id,
                    time=group.time.to_numpy(dtype="datetime64[ns]").astype(np.int64),
                    row_id=group.source_order.to_numpy(), label=labels)))
            if icu_parts:
                icu_tests = pd.concat(icu_parts, ignore_index=True).sort_values(["target", "time", "row_id"], kind="stable").drop_duplicates(["target", "time"], keep="first")
                tests = pd.concat([tests, icu_tests], ignore_index=True)
            tests = tests.sort_values(["target", "time", "row_id"], kind="stable").reset_index(drop=True)
            anchors, chosen = pair_next(admission_drugs, tests)
            if not len(chosen):
                continue
            a = admission_drugs.iloc[anchors].reset_index(drop=True)
            t = tests.iloc[chosen].reset_index(drop=True)
            if not (t.time.to_numpy() > a.time.to_numpy()).all():
                raise ValueError("Target must be strictly after medication")
            result = pd.DataFrame(dict(sequence_index=parent, cutoff=a.position.to_numpy() + 1,
                anchor_time_ns=a.time.to_numpy(), anchor_code=a.code.to_numpy(),
                hadm_id=int(hadm), target_id=t.target.to_numpy(dtype=np.int16),
                target_time_ns=t.time.to_numpy(), target_row_id=t.row_id.to_numpy(),
                label=t.label.to_numpy(dtype=np.int8)))
            if result.duplicated(["sequence_index", "cutoff", "target_id"]).any():
                raise ValueError("Duplicate next-target context")
            records.append(result)
    columns = ["sequence_index", "cutoff", "anchor_time_ns", "anchor_code", "hadm_id", "target_id", "target_time_ns", "target_row_id", "label"]
    result = pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=columns)
    if len(result):
        result = result.sort_values(["sequence_index", "cutoff", "target_id"], kind="stable")
    pq.write_table(pa.Table.from_pandas(result, preserve_index=False), dest, compression="zstd")
    counts = {f"{int(t)}:{int(label)}": int(count) for (t, label), count in result.groupby(["target_id", "label"]).size().items()} if len(result) else {}
    report = dict(file="measurements/" + filename, labels=len(result),
        contexts=len(result.drop_duplicates(["sequence_index", "cutoff"])) if len(result) else 0,
        audit=dict(audit), counts=counts, signature=file_signature(dest))
    write_json(marker, report)
    return report


def prepare(args):
    root, output, inputs = args.root, args.output, args.inputs
    os.makedirs(output, exist_ok=True)
    if os.path.exists(os.path.join(output, "complete.json")):
        raise FileExistsError("Output is already complete")
    adapter = os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu")
    index = pd.read_csv(os.path.join(adapter, "sequence_index.csv"), dtype=str, keep_default_na=False)
    segments = pd.read_csv(os.path.join(adapter, "segments.csv"), dtype=str, keep_default_na=False)
    target_file = os.path.join(root, "preprocessing/lab_panel_selection_20261029/approved_prediction_targets.json")
    targets = json.loads(read_text(target_file))["targets"]
    if len(targets) != 154 or sum(t["source"] == "hosp" for t in targets) != 141:
        raise ValueError("Expected the confirmed 141 hosp + 13 ICU targets")
    scope_file = os.path.join(root, "preprocessing/drug_combination_scope_20261029/proposed_action_scope.json")
    scope = json.loads(read_text(scope_file))
    manifest = dict(format="ehr_state.posttraining.v1", split="train", history_adapter=str(os.path.relpath(adapter, root)),
        source_signature={str(os.path.relpath(p, root)): file_signature(p) for p in [os.path.join(adapter, "adapter.pt"), os.path.join(adapter, "sequence_index.csv"), os.path.join(adapter, "segments.csv"), target_file, scope_file]},
        code_signature=file_signature(__file__), labels_as_input=False, training_started=False,
        clinical_history_adapters={"0": "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu",
            "1": "input/cache/ehr_bench/patient/adapter_age_days"},
        drug_policy="All eligible drug Codes; full histories retained; latest eligible medication strictly before the first next test; no horizon cap",
        source_boundary_policy="Native clinical-cache boundaries, never reinterpret MEDS row ranges as v5 positions")
    manifest_path = os.path.join(output, "manifest.json")
    if os.path.exists(manifest_path) and json.loads(read_text(manifest_path)) != manifest:
        raise ValueError("Input or builder changed; use a clean output directory")
    write_json(manifest_path, manifest)
    if not os.path.exists(os.path.join(output, "clinical_complete.json")):
        prepare_clinical(root, output, index, segments)
    if args.clinical_only:
        return
    while not os.path.exists(os.path.join(inputs, "transfer_complete.json")):
        log(stage="waiting_for_verified_source_transfer")
        time.sleep(15)
    # Opening every projected shard and the gzip stream is performed in this
    # native environment, after sender/receiver per-file SHA verification.
    layer_index = pd.read_csv(os.path.join((os.path.dirname(adapter) or "."), "layer2/sequence_index.csv"), dtype=str, keep_default_na=False)
    admissions = set(layer_index.loc[layer_index.dataset.eq("mimic_iv") & layer_index.split.eq("train"), "encounter_id"].astype(int))
    prepare_labs(inputs, output, targets, admissions)
    os.makedirs(os.path.join(output, "measurements"), exist_ok=True)
    files = sorted(os.path.basename(p) for p in glob_paths(os.path.join(inputs, "events"), "*.parquet"))
    if args.limit_shards:
        files = files[:args.limit_shards]
    reports = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
        initargs=(root, inputs, output, targets, index, segments,
            [r["code"] for r in scope["excluded_codes"]], scope["excluded_description_pattern"])) as pool:
        for count, report in enumerate(pool.map(build_shard, files, chunksize=1), 1):
            reports.append(report)
            if count % 50 == 0 or count == len(files):
                write_json(os.path.join(output, "progress.json"), dict(stage="measurement_pairs", shards=count,
                    total_shards=len(files), labels=sum(r["labels"] for r in reports), contexts=sum(r["contexts"] for r in reports)))
                log(stage="measurement_pairs", shards=count, total_shards=len(files))
    counts, audits = Counter(), Counter()
    for report in reports:
        counts.update(report["counts"])
        audits.update(report["audit"])
    for i, target in enumerate(targets):
        target["label_counts"] = {str(label): counts[f"{i}:{label}"] for label in range(3)}
        target["label_values"] = [label for label in range(3) if counts[f"{i}:{label}"]]
        target["prototype_texts"] = [f"The next {target['name']} measurement is {['below', 'within', 'above'][label]} the reference range." for label in target["label_values"]]
    write_json(os.path.join(output, "measurement_targets.json"), targets)
    write_json(os.path.join(output, "measurement_files.json"), reports)
    clinical = json.loads(read_text(os.path.join(output, "clinical_complete.json")))
    summary = dict(verified=True, split="train", clinical_samples=clinical["samples"], clinical_tasks=len(clinical["tasks"]),
        measurement_labels=sum(r["labels"] for r in reports), measurement_contexts=sum(r["contexts"] for r in reports),
        targets_with_labels=sum(bool(t["label_values"]) for t in targets), target_candidates=len(targets), audit=dict(audits),
        full_build=not bool(args.limit_shards), history_adapter=manifest["history_adapter"], training_started=False)
    write_json(os.path.join(output, "smoke_complete.json" if args.limit_shards else "complete.json"), summary)
    log(stage="complete", **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-shards", type=int, default=0)
    parser.add_argument("--clinical-only", action="store_true")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
