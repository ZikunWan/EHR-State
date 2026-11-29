"""Build medication and six-hour observation Laboratory samples on fixed splits."""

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

from ehr_state.config import DATA_CONFIGS, TRAIN_CONFIG, load_paths
from ehr_state.preprocessing.mimic_iv.lab_cache_inputs import (
    KEY,
    classify,
    file_signature,
    matches_signature,
    next_targets,
    observation_anchors,
    pair_next,
    prefix_cutoffs,
    prepare_labs,
    read_json,
    write_json,
)


# Keep validation and test fragment IDs stable when adding train.
SPLITS = ("val", "test", "train")


def initialize(args: argparse.Namespace, raw_signatures: dict[str, list[int]]) -> None:
    global \
        OUTPUT, \
        SOURCE, \
        RAW_EVENTS, \
        PARENTS, \
        SEGMENTS, \
        LABS, \
        LAB_HADM, \
        ICU, \
        BOUNDS, \
        EXCLUDED, \
        DESCRIPTION
    global SIGNATURES, RAW_SIGNATURES, TOKENS
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    OUTPUT, SOURCE, RAW_EVENTS, TOKENS = args.output, args.adapter, args.events, args.tokens
    RAW_SIGNATURES = raw_signatures
    SIGNATURES = torch.load(
        os.path.join(SOURCE, "adapter.pt"), map_location="cpu", weights_only=False
    )["shard_signatures"]
    index = pd.read_csv(
        os.path.join(SOURCE, "sequence_index.csv"), dtype=str, keep_default_na=False
    )
    PARENTS = {
        s.subject_id: (i, s)
        for i, s in index.iterrows()
        if s.dataset == "mimic_iv" and s.split in SPLITS
    }
    SEGMENTS = pd.read_csv(os.path.join(SOURCE, "segments.csv"), dtype=str, keep_default_na=False)
    LABS = np.load(os.path.join(args.shared, "hosp_labs.npy"), mmap_mode="r", allow_pickle=False)
    LAB_HADM = np.ascontiguousarray(LABS["hadm"])
    targets = read_json(args.measurement_targets)
    ICU = {str(t["itemid"]): (i, t) for i, t in enumerate(targets) if t["source"] == "icu"}
    frame = pd.read_csv(
        args.admissions, usecols=["subject_id", "hadm_id", "admittime", "dischtime"]
    )
    admit = (
        pd.to_datetime(frame.admittime, errors="coerce")
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )
    discharge = (
        pd.to_datetime(frame.dischtime, errors="coerce")
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )
    BOUNDS = {
        str(int(h)): (int(a), int(d), a != np.iinfo(np.int64).min and d > a)
        for h, a, d in zip(frame.hadm_id, admit, discharge, strict=True)
    }
    scope = read_json(args.medication_scope)
    EXCLUDED = {r["code"] for r in scope["excluded_codes"]}
    DESCRIPTION = re.compile(scope["excluded_description_pattern"])


def build_part(filename):
    path = os.path.join(OUTPUT, os.path.splitext(os.path.basename(filename))[0] + ".parquet")
    marker = os.path.splitext(path)[0] + ".json"
    if os.path.exists(marker):
        report = read_json(marker)
        if not matches_signature(path, report.get("signature")):
            raise ValueError("Changed Laboratory fragment")
        return report
    layer_path = os.path.join(TOKENS, filename)
    if SIGNATURES is not None:
        stat = os.stat(layer_path)
        if [stat.st_size, stat.st_mtime_ns] != SIGNATURES[filename]:
            raise ValueError("Canonical event shard changed after adapter preparation")
    table = pq.read_table(
        layer_path,
        columns=[
            "subject_id",
            "encounter_id",
            "source_order",
            "time",
            "time_offset_minutes",
            "token_id",
            "sequence_id",
            "split",
            "category",
        ],
    ).to_pandas()
    # Prefixes retain earlier admissions belonging to the same patient.
    table = table.loc[table.split.isin(SPLITS) & table.subject_id.isin(PARENTS)].copy()
    raw_path = os.path.join(RAW_EVENTS, os.path.basename(filename))
    if not matches_signature(raw_path, RAW_SIGNATURES[filename]):
        raise ValueError("Layer-1 source fragment changed")
    raw = pq.read_table(
        raw_path,
        columns=[
            "subject_id",
            "encounter_id",
            "source_order",
            "source_event_type",
            "code",
            "description",
            "time",
            "itemid",
            "numeric_value",
            "unit",
        ],
        filters=[("split", "in", list(SPLITS))],
    ).to_pandas()
    raw = raw.loc[raw.subject_id.isin(PARENTS)]
    records, audit = [], Counter()
    for subject, events in table.groupby("subject_id", sort=False):
        parent, patient = PARENTS[subject]
        if not events.split.eq(patient.split).all():
            raise ValueError("Patient split differs between parent and event cache")
        parts = SEGMENTS.iloc[
            int(patient.segment_start) : int(patient.segment_start) + int(patient.segment_count)
        ]
        if any(parts.file != filename):
            raise ValueError("MIMIC-IV patient spans source shards")
        bases = dict(zip(parts.source_sequence_id, parts.base_days.astype(float), strict=True))
        ranks = dict(zip(parts.source_sequence_id, range(len(parts)), strict=True))
        events = events.assign(
            age=events.sequence_id.map(bases) + events.time_offset_minutes / 1440.0,
            rank=events.sequence_id.map(ranks),
        ).sort_values(["age", "rank"], kind="stable")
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
        drug_rows = source_rows.loc[
            source_rows.source_event_type.isin(["emar", "inputevents"])
            & ~source_rows.code.isin(EXCLUDED)
            & ~source_rows.description.str.contains(DESCRIPTION, na=False)
        ]
        drugs = drug_rows.merge(
            events.loc[
                events.category.eq("drug_exposure"),
                ["encounter_id", "source_order", "position", "time"],
            ],
            on=["encounter_id", "source_order"],
            suffixes=("", "_cache"),
            validate="one_to_one",
        )
        if len(drugs) and not (drugs.time == drugs.time_cache).all():
            raise ValueError("Medication time differs from canonical input")
        for hadm, admission in events.groupby("encounter_id", sort=False):
            if not hadm or hadm not in BOUNDS:
                continue
            admit, discharge, valid_bounds = BOUNDS[hadm]
            left, right = (
                np.searchsorted(LAB_HADM, np.int32(hadm), side="left"),
                np.searchsorted(LAB_HADM, np.int32(hadm), side="right"),
            )
            tests = pd.DataFrame.from_records(LABS[left:right])
            icu_rows = source_rows.loc[
                source_rows.encounter_id.eq(hadm)
                & source_rows.source_event_type.eq("chartevents")
                & source_rows.itemid.isin(ICU)
            ]
            pieces = []
            for itemid, group in icu_rows.groupby("itemid", sort=False):
                target_id, target = ICU[itemid]
                labels = classify(
                    group.numeric_value,
                    np.full(len(group), target["lower"]),
                    np.full(len(group), target["upper"]),
                )
                labels[group.unit.to_numpy() != target["unit"]] = -1
                pieces.append(
                    pd.DataFrame(
                        dict(
                            hadm=int(hadm),
                            target=target_id,
                            time=group.time.to_numpy(dtype="datetime64[ns]").astype(np.int64),
                            row_id=group.source_order.to_numpy(),
                            label=labels,
                        )
                    )
                )
            if pieces:
                icu = (
                    pd.concat(pieces)
                    .sort_values(["target", "time", "row_id"], kind="stable")
                    .drop_duplicates(["target", "time"], keep="first")
                )
                tests = pd.concat([tests, icu], ignore_index=True)
            tests = tests.sort_values(["target", "time", "row_id"], kind="stable").reset_index(
                drop=True
            )
            if not len(tests):
                continue
            admission_drugs = drugs.loc[drugs.encounter_id.eq(hadm)].copy()
            admission_drugs["time"] = admission_drugs.time.to_numpy(dtype="datetime64[ns]").astype(
                np.int64
            )
            admission_drugs = (
                admission_drugs.sort_values(["time", "position"], kind="stable")
                .drop_duplicates("time", keep="last")
                .reset_index(drop=True)
            )
            anchors, chosen = pair_next(admission_drugs, tests)
            if len(chosen):
                selected, targets = admission_drugs.iloc[anchors], tests.iloc[chosen]
                cutoffs = selected.position.to_numpy(dtype=np.int32) + 1
                good = valid_prefix[cutoffs - 1] > 0
                records.append(
                    pd.DataFrame(
                        dict(
                            sequence_index=parent,
                            cutoff=cutoffs[good],
                            target_id=targets.target.to_numpy()[good],
                            raw_label=targets.label.to_numpy()[good],
                            anchor_time_ns=selected.time.to_numpy()[good],
                            target_time_ns=targets.time.to_numpy()[good],
                            target_record_id=targets.row_id.to_numpy()[good],
                            hadm_id=int(hadm),
                            branch=0,
                            split=SPLITS.index(patient.split),
                        )
                    )
                )
            if not valid_bounds:
                audit["invalid_admission_bounds"] += 1
                continue
            clocks = observation_anchors(
                admission.time.to_numpy(dtype="datetime64[ns]").astype(np.int64),
                admission.category.to_numpy(),
                admit,
                discharge,
            )
            bounded = tests.loc[tests.time.between(admit, discharge)]
            keys = np.empty(len(bounded), dtype=KEY)
            keys["target"], keys["time"] = bounded.target.to_numpy(), bounded.time.to_numpy()
            anchor_ids, target_ids, _ = next_targets(clocks, keys, bounded.label.to_numpy())
            if len(target_ids):
                chosen_clocks = clocks[anchor_ids]
                cutoffs = prefix_cutoffs(times, chosen_clocks)
                good = valid_prefix[cutoffs - 1] > 0
                targets = bounded.iloc[target_ids]
                records.append(
                    pd.DataFrame(
                        dict(
                            sequence_index=parent,
                            cutoff=cutoffs[good],
                            target_id=targets.target.to_numpy()[good],
                            raw_label=targets.label.to_numpy()[good],
                            anchor_time_ns=chosen_clocks[good],
                            target_time_ns=targets.time.to_numpy()[good],
                            target_record_id=targets.row_id.to_numpy()[good],
                            hadm_id=int(hadm),
                            branch=1,
                            split=SPLITS.index(patient.split),
                        )
                    )
                )
    columns = [
        "sequence_index",
        "cutoff",
        "target_id",
        "raw_label",
        "anchor_time_ns",
        "target_time_ns",
        "target_record_id",
        "hadm_id",
        "branch",
        "split",
    ]
    frame = pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=columns)
    counts = np.zeros((len(SPLITS), 2, 154, 3), dtype=np.int64)
    if len(frame):
        frame = frame.sort_values(
            ["split", "branch", "sequence_index", "cutoff", "target_id"], kind="stable"
        )
        if not (frame.target_time_ns > frame.anchor_time_ns).all():
            raise ValueError("Future label leaked into the observed history")
        packed = (
            (
                (frame.split.to_numpy() * 2 + frame.branch.to_numpy()) * 154
                + frame.target_id.to_numpy()
            )
            * 3
            + frame.raw_label.to_numpy()
        ).astype(np.int64)
        counts = np.bincount(packed, minlength=counts.size).reshape(counts.shape)
    dtypes = dict(
        sequence_index="int32",
        cutoff="int32",
        target_id="int16",
        raw_label="int8",
        anchor_time_ns="int64",
        target_time_ns="int64",
        target_record_id="int64",
        hadm_id="int32",
        branch="int8",
        split="int8",
    )
    frame = frame.astype(dtypes)
    frame["fragment_row"] = np.arange(len(frame), dtype=np.uint32)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="zstd")
    report = dict(
        file=os.path.basename(path),
        rows=len(frame),
        counts=counts.tolist(),
        audit=dict(audit),
        signature=file_signature(path),
    )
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
        quotas[np.argmax(np.where(quotas < counts, expected - quotas, -np.inf))] += 1
    while quotas.sum() > cap:
        quotas[np.argmax(np.where(quotas > 1, quotas - expected, -np.inf))] -= 1
    return quotas


def sample_rows(frame, counts, cap, seed):
    """Uniform history priorities share computation across targets without seeing predictions."""
    quotas = np.stack([class_quotas(c, cap) for c in counts.reshape(-1, 3)]).reshape(counts.shape)
    if not len(frame):
        return frame.copy()
    groups = frame.target_id.to_numpy(dtype=np.int64) * 3 + frame.raw_label.to_numpy()
    np.testing.assert_array_equal(np.bincount(groups, minlength=counts.size), counts.ravel())
    if cap <= 0:
        return frame.copy()
    # SplitMix64: a fixed pseudorandom priority for each unique observed history.
    priority = (
        frame.sequence_index.to_numpy(dtype=np.uint64) << np.uint64(32)
    ) | frame.cutoff.to_numpy(dtype=np.uint64)
    with np.errstate(over="ignore"):
        priority = priority + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
        priority = (priority ^ (priority >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        priority = (priority ^ (priority >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        priority ^= priority >> np.uint64(31)
    order = np.lexsort((frame.record_uid.to_numpy(), priority, groups))
    sorted_groups = groups[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_groups)) + 1]
    ranks = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    keep = order[ranks < quotas.ravel()[sorted_groups]]
    return frame.iloc[np.sort(keep)].copy()


def read_candidates(output: str, reports: list[dict], split: int, branch: int) -> pd.DataFrame:
    """Load one split and branch, retaining each candidate's fragment row identity."""
    pieces = []
    for file_id, report in enumerate(reports):
        if not np.any(report["counts"][split][branch]):
            continue
        path = os.path.join(output, report["file"])
        if not matches_signature(path, report.get("signature")):
            raise ValueError(f"Candidate fragment changed before sampling: {path}")
        frame = pq.read_table(
            path, filters=[("split", "=", split), ("branch", "=", branch)]
        ).to_pandas()
        frame["record_uid"] = (np.uint64(file_id) << np.uint64(32)) | frame.pop(
            "fragment_row"
        ).to_numpy(dtype=np.uint64)
        pieces.append(frame)
    if not pieces:
        raise ValueError(f"No Laboratory candidates for {SPLITS[split]} branch {branch}")
    return pd.concat(pieces, ignore_index=True)


def sample(args, reports, destination=None):
    destination = (
        os.fspath(destination) if destination is not None else (os.path.dirname(args.output) or ".")
    )
    os.makedirs(destination, exist_ok=True)
    counts = sum(np.asarray(r["counts"], dtype=np.int64) for r in reports)
    adapter_metadata = torch.load(
        os.path.join(args.adapter, "adapter.pt"), map_location="cpu", weights_only=False
    )["metadata"]
    specs = read_json(args.task_specs)[29:]
    label_map = np.full((154, 3), -1, dtype=np.int8)
    task_specs = []
    for i, spec in enumerate(specs):
        label_map[i, spec["label_values"]] = np.arange(len(spec["label_values"]))
        task_specs.append(
            dict(
                spec,
                name="lab_" + spec["name"].replace(":", "_").replace("/", "_"),
                task_id=i,
                source_task_id=29 + i,
                source_task_name=spec["name"],
            )
        )
    summary = {}
    for branch, name in enumerate(["medication", "observation"]):
        directory = os.path.join(destination, name)
        os.makedirs(directory, exist_ok=True)
        payload = dict(
            metadata=dict(
                adapter_metadata,
                time_unit="days",
                task_specs=task_specs,
                task_protocol=name + "_first_next_test",
                global_sequence_index=True,
                sample_cap_per_task=args.cap,
                seed=args.seed,
                sampling="all eligible records"
                if args.cap <= 0
                else "class-proportional shared history priority",
            )
        )
        for split, split_name in enumerate(SPLITS):
            cache_split = "validation" if split_name == "val" else split_name
            split_counts = counts[split, branch]
            candidates = read_candidates(args.output, reports, split, branch)
            rows = sample_rows(candidates, split_counts, args.cap, args.seed).sort_values(
                ["sequence_index", "cutoff", "target_id"], kind="stable"
            )
            del candidates
            columns = {k: rows[k].to_numpy() for k in rows.columns if k not in ("branch", "split")}
            columns["task_id"] = columns.pop("target_id").astype(np.int16)
            columns["label"] = label_map[columns["task_id"], columns["raw_label"]]
            actual = np.bincount(
                columns["task_id"].astype(np.int64) * 3 + columns["raw_label"], minlength=154 * 3
            ).reshape(154, 3)
            expected = np.stack([class_quotas(c, args.cap) for c in split_counts])
            np.testing.assert_array_equal(actual, expected)
            # Some tasks retain only a subset of raw classes. Preserve sampling quotas
            # above and emit only labels defined by the task.
            usable = columns["label"] >= 0
            payload[cache_split] = dict(columns={key: value[usable] for key, value in columns.items()})
            retained = rows.loc[usable]
            summary[name + "_" + cache_split] = dict(
                labels=len(retained),
                inputs=len(retained.drop_duplicates(["sequence_index", "cutoff"])),
                admissions=retained.hadm_id.nunique(),
                patient_sequences=retained.sequence_index.nunique(),
                task_counts=np.bincount(columns["task_id"][usable], minlength=154).tolist(),
                unsupported_source_class_labels=int((~usable).sum()),
            )
        torch.save(payload, os.path.join(directory, "downstream.pt"))
        write_json(
            os.path.join(directory, "complete.json"),
            dict(
                summary=summary, signature=file_signature(os.path.join(directory, "downstream.pt"))
            ),
        )
    write_json(
        os.path.join(destination, "summary.json"),
        dict(
            full_class_counts=counts.tolist(),
            selected=summary,
            cap_per_task=args.cap,
            seed=args.seed,
            splits=["validation" if split == "val" else split for split in SPLITS],
            tasks=154,
            sources=dict(hosp=141, icu=13),
        ),
    )
    print(json.dumps(dict(stage="sampled", **summary)), flush=True)


def prepare(args: argparse.Namespace) -> None:
    index_path = os.path.join(args.tokens, "sequence_index.csv")
    index = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    rows = index.loc[index.dataset.eq("mimic_iv") & index.split.isin(SPLITS)]
    if rows.empty or rows.groupby("subject_id").file.nunique().max() != 1:
        raise ValueError("Expected MIMIC-IV patients in one shard each")
    files = sorted(rows.file.unique())
    targets = read_json(args.measurement_targets)
    if len(targets) != 154 or sum(t["source"] == "hosp" for t in targets) != 141:
        raise ValueError("Expected the confirmed 141 hospital and 13 ICU targets")
    tracked = [
        index_path,
        args.admissions,
        args.labevents,
        args.catalog,
        args.measurement_targets,
        args.medication_scope,
        args.task_specs,
        __file__,
        os.path.join(os.path.dirname(__file__), "lab_cache_inputs.py"),
    ]
    tracked += [
        os.path.join(args.adapter, name)
        for name in ("adapter.pt", "sequence_index.csv", "segments.csv")
    ]
    raw_signatures = {
        name: file_signature(os.path.join(args.events, os.path.basename(name))) for name in files
    }
    manifest = dict(
        format="ehr_state.lab_candidates.v3",
        splits=list(SPLITS),
        source_signature={path: file_signature(path) for path in tracked},
        raw_shard_signatures=raw_signatures,
        rules=dict(
            medication="Mirror latest eligible medication to first next test; same hadm; invalid first blocks later tests",
            observation="Mirror last non-drug measurement clock in each admission-relative 6h window; strictly future first test before discharge",
        ),
    )
    path = os.path.join(os.path.dirname(args.output), "manifest.json")
    if os.path.exists(path) and read_json(path) != manifest:
        raise ValueError("Laboratory cache inputs changed; use a fresh output directory")
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(args.shared, exist_ok=True)
    write_json(path, manifest)
    admission_ids = set(rows.loc[rows.encounter_id.ne(""), "encounter_id"].astype(int))
    prepare_labs(args.labevents, args.catalog, args.shared, targets, admission_ids)
    started, reports = time.monotonic(), []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize, initargs=(args, raw_signatures)
    ) as pool:
        for n, report in enumerate(pool.map(build_part, files, chunksize=1), 1):
            reports.append(report)
            if n % 100 == 0 or n == len(files):
                progress = dict(
                    stage="candidates",
                    shards=n,
                    total_shards=len(files),
                    labels=sum(x["rows"] for x in reports),
                    seconds=time.monotonic() - started,
                )
                write_json(
                    os.path.join((os.path.dirname(args.output) or "."), "progress.json"), progress
                )
                print(json.dumps(progress), flush=True)
    write_json(os.path.join((os.path.dirname(args.output) or "."), "candidate_files.json"), reports)
    sample(args, reports)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["mimic_iv"])
    parser.add_argument("--train-config", default=TRAIN_CONFIG)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    mimic = load_paths(args.config, "mimic_iv")
    joint = load_paths(args.train_config, "joint_timeline")
    lab = load_paths(args.config, "laboratory")
    args.adapter = mimic["ntp_adapter"]
    base = os.path.dirname(args.adapter)
    args.events = os.path.join(base, "events")
    args.tokens = os.path.join(base, "tokens")
    args.admissions = os.path.join(mimic["raw"], "hosp", "admissions.csv.gz")
    args.labevents = os.path.join(mimic["raw"], "hosp", "labevents.csv.gz")
    args.catalog = joint["catalog"]
    args.measurement_targets = lab["measurement_targets"]
    args.medication_scope = lab["medication_scope"]
    args.task_specs = lab["task_specs"]
    args.output = os.path.join(lab["output"], "candidates")
    args.shared = os.path.join(lab["output"], "shared")
    prepare(args)


if __name__ == "__main__":
    main()
