"""Index MIMIC patient histories and eICU hospital stays on an age-days clock.

The original event shards and train-only vocabulary remain immutable. Output is
an independent adapter, so old encounter/stay runs remain reproducible.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import pandas as pd
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, TRAIN_CONFIG, load_paths

AGE_CODE = "LOINC/30525-0"


def _read_json(path: str) -> dict | list:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _file_signature(path: str) -> list[int]:
    stat = os.stat(path)
    return [stat.st_size, stat.st_mtime_ns]


def atomic_json(path: str, value) -> None:
    temp = os.fspath(path) + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
    publish(temp, path)


def publish(temp: str, path: str) -> None:
    """Publish on local filesystems and SFS mounts that reject rename(2)."""
    try:
        os.replace(temp, path)
    except PermissionError:
        shutil.copyfile(temp, path)
        os.unlink(temp)


def inspect_shard(job):
    filename, rows, age_ids, part_path = job
    part_path = os.fspath(part_path)
    stat = os.stat(filename)
    signature = [stat.st_size, stat.st_mtime_ns]
    if os.path.exists(part_path):
        result = _read_json(part_path)
        if result["signature"] != signature:
            raise ValueError(f"Source shard changed: {filename}")
        return result["segments"]
    columns = ["time_offset_minutes"]
    if rows[0]["dataset"] == "mimic_iv":
        columns += ["time", "numeric_value", "token_id"]
    table = pq.read_table(filename, columns=columns)
    offsets = table["time_offset_minutes"].to_numpy()
    ages = table["numeric_value"].to_numpy() if "numeric_value" in table.column_names else None
    tokens = table["token_id"].to_numpy() if "token_id" in table.column_names else None
    timestamps = table["time"] if "time" in table.column_names else None
    result = []
    for row in rows:
        begin, count = int(row["row_start"]), int(row["row_count"])
        values = offsets[begin : begin + count]
        if (
            not count
            or len(values) != count
            or not math.isfinite(float(values[0]))
            or not math.isfinite(float(values[-1]))
        ):
            raise ValueError(f"Invalid event range: {row['sequence_id']}")
        segment = dict(row, first_offset=float(values[0]), last_offset=float(values[-1]))
        if row["dataset"] == "mimic_iv":
            first = timestamps[begin].as_py()
            if first is None:
                raise ValueError(f"Missing MIMIC timestamp: {row['sequence_id']}")
            same_time_end = begin + min(count, 32)
            age_rows = [
                i
                for i in range(begin, same_time_end)
                if int(tokens[i]) in age_ids and math.isfinite(float(ages[i]))
            ]
            if len(age_rows) != 1:
                raise ValueError(
                    f"Expected one age demographic at admission start: {row['sequence_id']}"
                )
            age = float(ages[age_rows[0]])
            birth_year = first.year - int(age)
            segment["base_days"] = (first - datetime(birth_year, 1, 1)).total_seconds() / 86400.0
            segment["birth_year"] = birth_year
            segment["first_timestamp"] = first.isoformat()
        result.append(segment)
    atomic_json(part_path, {"signature": signature, "segments": result})
    return result


def eicu_age(value):
    if value == "> 89":
        return 90.0
    try:
        age = float(value)
    except (TypeError, ValueError):
        return math.nan
    return age if 0 <= age <= 120 else math.nan


def eicu_hospital_groups(records, audit):
    """Keep hospital admissions independent and align their ICU stays in minutes."""
    groups = defaultdict(list)
    for row in records:
        groups[row["encounter_id"]].append(row)
    result = []
    for encounter_id, group in sorted(groups.items()):
        # One age anchor per hospital admission preserves relative ICU timings,
        # even if an integer age changes between stays during the same admission.
        ages = [r["age_years"] for r in group]
        if len(set(ages)) > 1:
            audit["eicu_hospital_admissions_with_differing_integer_ages"] += 1
        anchor = min(ages) * 365.25
        for row in group:
            row["base_days"] = anchor - row["hospital_offset"] / 1440.0
        group.sort(key=lambda r: (r["first_offset"] - r["hospital_offset"], int(r["stay_id"])))
        result.append((f"eicu:hospital:{encounter_id}", encounter_id, group))
    return result


def prepare(args):
    source = os.path.realpath(args.source_adapter)
    parent = os.path.dirname(source) or "."
    tokens = os.path.join(parent, "tokens")
    layer2 = tokens if os.path.isdir(tokens) else os.path.join(parent, "layer2")
    dictionary_file = args.token_dictionary or os.path.join(layer2, "token_dictionary.csv")
    output = os.path.realpath(args.output_dir)
    if output == source:
        raise ValueError("Longitudinal output must differ from source adapter")
    os.makedirs(output, exist_ok=True)
    with open(os.path.join(output, ".prepare.lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _prepare_locked(source, layer2, output, dictionary_file, args)


def _prepare_locked(source, layer2, output, dictionary_file, args):
    completion = _read_json(os.path.join(source, "complete.json"))
    if completion["format"] != "ehr_state.sharded_ntp.v1":
        raise ValueError("Expected original sharded NTP adapter")
    inputs = [
        os.path.join(source, "adapter.pt"),
        os.path.join(source, "sequence_index.csv"),
        os.path.join(layer2, "complete.json"),
        dictionary_file,
        os.path.realpath(args.eicu_patients),
        __file__,
    ]
    manifest = {
        "sources": {str(p): _file_signature(p) for p in inputs},
        "source_adapter": str(source),
        "time_policy": "MIMIC patient histories with anchor age/year; eICU independent hospital admissions with a shared admission-age anchor and hospital-relative offsets",
    }
    manifest_path = os.path.join(output, "manifest.json")
    if os.path.exists(manifest_path) and _read_json(manifest_path) != manifest:
        raise ValueError("Inputs changed; use a new output directory")
    atomic_json(manifest_path, manifest)
    original = pd.read_csv(
        os.path.join(source, "sequence_index.csv"), dtype=str, keep_default_na=False
    )
    if original.empty or (original["row_count"].astype(int) < 1).any():
        raise ValueError("Invalid source sequence index")
    dictionary = pd.read_csv(dictionary_file, dtype=str, keep_default_na=False)
    age_ids = set(dictionary.loc[dictionary.code.eq(AGE_CODE), "id"].astype(int))
    if not age_ids:
        raise ValueError("MIMIC age code missing from NTP vocabulary")
    parts = os.path.join(output, "parts")
    os.makedirs(parts, exist_ok=True)
    jobs = [
        (
            str(os.path.join(layer2, name)),
            records.to_dict("records"),
            age_ids,
            str(os.path.join(parts, os.path.basename(name) + ".json")),
        )
        for name, records in original.groupby("file", sort=True)
    ]
    segments = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in tqdm(pool.map(inspect_shard, jobs), total=len(jobs), desc="age/index shards"):
            segments.extend(result)
    if len(segments) != len(original):
        raise ValueError("Lost source segments")
    eicu = pd.read_csv(
        args.eicu_patients,
        usecols=[
            "patientunitstayid",
            "patienthealthsystemstayid",
            "uniquepid",
            "age",
            "hospitaladmitoffset",
            "hospitaldischargeyear",
        ],
        dtype=str,
    ).fillna("")
    stay_meta = {row.patientunitstayid: row for row in eicu.itertuples(index=False)}
    grouped = defaultdict(list)
    for row in segments:
        grouped[(row["dataset"], row["subject_id"])].append(row)
    index_rows, segment_rows = [], []
    audit = Counter()
    for (dataset, subject), records in tqdm(sorted(grouped.items()), desc="patients"):
        splits = {r["split"] for r in records}
        if len(splits) != 1:
            raise ValueError(f"Patient crosses train/val/test: {dataset}:{subject}")
        if dataset == "mimic_iv":
            birth_years = {r["birth_year"] for r in records}
            if len(birth_years) != 1:
                raise ValueError(f"Inconsistent MIMIC age anchors: {subject}")
            records.sort(key=lambda r: (r["first_timestamp"], r["encounter_id"]))
        else:
            known_ages = []
            for r in records:
                meta = stay_meta.get(r["stay_id"])
                if (
                    meta is None
                    or meta.uniquepid != subject
                    or meta.patienthealthsystemstayid != r["encounter_id"]
                ):
                    raise ValueError(f"eICU patient/stay mapping mismatch: {r['sequence_id']}")
                r["age_years"] = eicu_age(meta.age)
                if math.isfinite(r["age_years"]):
                    known_ages.append(r["age_years"])
                r["hospital_offset"] = float(meta.hospitaladmitoffset)
            if not known_ages:
                audit["excluded_eicu_patients_without_demographic_age"] += 1
                audit["excluded_eicu_events_without_demographic_age"] += sum(
                    int(r["row_count"]) for r in records
                )
                continue
            fallback_age = float(sorted(known_ages)[len(known_ages) // 2])
            for r in records:
                if not math.isfinite(r["age_years"]):
                    r["age_years"] = fallback_age
                    audit["eicu_stays_age_filled_from_same_patient"] += 1
                if r["age_years"] == 90:
                    audit["eicu_stays_age_censored_90"] += 1
            record_groups = eicu_hospital_groups(records, audit)
        if dataset == "mimic_iv":
            record_groups = [(f"mimic_iv:patient:{subject}", "", records)]
        audit[f"patients:{dataset}:{next(iter(splits))}"] += 1
        for sequence_id, encounter_id, group in record_groups:
            segment_start = len(segment_rows)
            for r in group:
                segment_rows.append(
                    {
                        "sequence_id": sequence_id,
                        "source_sequence_id": r["sequence_id"],
                        "file": r["file"],
                        "row_start": int(r["row_start"]),
                        "row_count": int(r["row_count"]),
                        "base_days": float(r["base_days"]),
                    }
                )
            total = sum(int(r["row_count"]) for r in group)
            index_rows.append(
                {
                    "sequence_id": sequence_id,
                    "dataset": dataset,
                    "subject_id": subject,
                    "split": next(iter(splits)),
                    "encounter_id": encounter_id,
                    "stay_id": "",
                    "file": "",
                    "row_start": 0,
                    "row_count": total,
                    "initial_count": 1,
                    "segment_start": segment_start,
                    "segment_count": len(group),
                }
            )
            audit[f"sequences:{dataset}:{next(iter(splits))}"] += 1
            audit[f"events:{dataset}:{next(iter(splits))}"] += total
            if len(group) > 1:
                audit[f"multi_segment_sequences:{dataset}"] += 1
    for name, rows in (("segments.csv", segment_rows), ("sequence_index.csv", index_rows)):
        target = os.path.join(output, name)
        temp = os.path.splitext(target)[0] + ".tmp"
        with open(temp, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        publish(temp, target)
    payload = torch.load(os.path.join(source, "adapter.pt"), map_location="cpu", weights_only=False)
    granularity = {"mimic_iv": "patient", "eicu": "hospital_admission"}
    payload["metadata"] = dict(
        payload["metadata"],
        time_unit="days",
        time_origin="demographic_birth_estimate",
        sequence_granularity="mixed",
        sequence_granularity_by_dataset=granularity,
    )
    target = os.path.join(output, "adapter.pt")
    torch.save(payload, (os.path.splitext(target)[0] + ".tmp"))
    publish((os.path.splitext(target)[0] + ".tmp"), target)
    atomic_json(
        os.path.join(output, "complete.json"),
        {
            "format": "ehr_state.sharded_ntp.v1",
            "sequence_granularity": "mixed",
            "sequence_granularity_by_dataset": granularity,
            "time_unit": "days",
            "signature": {
                name: _file_signature(os.path.join(output, name))
                for name in ("adapter.pt", "sequence_index.csv", "segments.csv")
            },
            "audit": dict(audit),
        },
    )
    print(json.dumps(dict(audit), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=TRAIN_CONFIG)
    parser.add_argument("--eicu-config", default=DATA_CONFIGS["eicu"])
    parser.add_argument("--source-adapter")
    parser.add_argument("--token-dictionary")
    parser.add_argument("--eicu-patients")
    parser.add_argument("--output-dir")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if None in (args.source_adapter, args.eicu_patients, args.output_dir):
        joint = load_paths(args.config, "joint_timeline")
        if args.source_adapter is None:
            args.source_adapter = joint["sharded_adapter"]
            args.token_dictionary = args.token_dictionary or joint["token_dictionary"]
        if args.eicu_patients is None:
            eicu = load_paths(args.eicu_config, "eicu")
            args.eicu_patients = os.path.join(eicu["raw"], "patient.csv.gz")
        args.output_dir = args.output_dir or joint["adapter"]
    if args.workers < 1:
        parser.error("--workers must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
