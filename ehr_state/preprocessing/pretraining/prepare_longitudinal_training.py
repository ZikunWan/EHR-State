"""Index patient histories and demographic age days over an existing NTP cache.

The original event shards and train-only vocabulary remain immutable. Output is
an independent adapter, so old encounter/stay runs remain reproducible.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from ehr_state.datasets.sharded_timeline import file_digest


AGE_CODE = "LOINC/30525-0"


def atomic_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    publish(temp, path)


def publish(temp: Path, path: Path) -> None:
    """Publish on local filesystems and SFS mounts that reject rename(2)."""
    try:
        temp.replace(path)
    except PermissionError:
        shutil.copyfile(temp, path)
        temp.unlink()


def inspect_shard(job):
    filename, rows, age_ids, part_path = job
    part_path = Path(part_path)
    stat = Path(filename).stat()
    signature = [stat.st_size, stat.st_mtime_ns]
    if part_path.exists():
        result = json.loads(part_path.read_text())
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
        if not count or len(values) != count or not math.isfinite(float(values[0])) or not math.isfinite(float(values[-1])):
            raise ValueError(f"Invalid event range: {row['sequence_id']}")
        segment = dict(row, first_offset=float(values[0]), last_offset=float(values[-1]))
        if row["dataset"] == "mimic_iv":
            first = timestamps[begin].as_py()
            if first is None:
                raise ValueError(f"Missing MIMIC timestamp: {row['sequence_id']}")
            same_time_end = begin + min(count, 32)
            age_rows = [
                i for i in range(begin, same_time_end)
                if int(tokens[i]) in age_ids and math.isfinite(float(ages[i]))
            ]
            if len(age_rows) != 1:
                raise ValueError(f"Expected one age demographic at admission start: {row['sequence_id']}")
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


def prepare(args):
    source = args.source_adapter.resolve()
    layer2 = source.parent / "layer2"
    output = args.output_dir.resolve()
    if output == source:
        raise ValueError("Longitudinal output must differ from source adapter")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _prepare_locked(source, layer2, output, args)


def _prepare_locked(source, layer2, output, args):
    completion = json.loads((source / "complete.json").read_text())
    if completion["format"] != "ehr_state.sharded_ntp.v1":
        raise ValueError("Expected original sharded NTP adapter")
    inputs = [source / "adapter.pt", source / "sequence_index.csv", layer2 / "complete.json", args.eicu_patients.resolve(), Path(__file__)]
    manifest = {
        "sources": {str(p): file_digest(p) for p in inputs},
        "source_adapter": str(source),
        "time_policy": "MIMIC anchor age/year, eICU integer age and hospital-relative offsets; unresolved separate eICU admissions sequentialized",
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Inputs changed; use a new output directory")
    atomic_json(manifest_path, manifest)
    original = pd.read_csv(source / "sequence_index.csv", dtype=str, keep_default_na=False)
    if original.empty or (original["row_count"].astype(int) < 1).any():
        raise ValueError("Invalid source sequence index")
    dictionary = pd.read_csv(layer2 / "token_dictionary.csv", dtype=str, keep_default_na=False)
    age_ids = set(dictionary.loc[dictionary.code.eq(AGE_CODE), "id"].astype(int))
    if not age_ids:
        raise ValueError("MIMIC age code missing from NTP vocabulary")
    parts = output / "parts"
    parts.mkdir(exist_ok=True)
    jobs = [
        (str(layer2 / name), records.to_dict("records"), age_ids, str(parts / (Path(name).name + ".json")))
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
        usecols=["patientunitstayid", "patienthealthsystemstayid", "uniquepid", "age", "hospitaladmitoffset", "hospitaldischargeyear"],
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
            by_encounter = defaultdict(list)
            known_ages = []
            for r in records:
                meta = stay_meta.get(r["stay_id"])
                if meta is None or meta.uniquepid != subject or meta.patienthealthsystemstayid != r["encounter_id"]:
                    raise ValueError(f"eICU patient/stay mapping mismatch: {r['sequence_id']}")
                r["age_years"] = eicu_age(meta.age)
                if math.isfinite(r["age_years"]):
                    known_ages.append(r["age_years"])
                r["hospital_offset"] = float(meta.hospitaladmitoffset)
                r["discharge_year"] = int(meta.hospitaldischargeyear)
                by_encounter[r["encounter_id"]].append(r)
            if not known_ages:
                audit["excluded_eicu_patients_without_demographic_age"] += 1
                audit["excluded_eicu_events_without_demographic_age"] += sum(int(r["row_count"]) for r in records)
                continue
            fallback_age = float(sorted(known_ages)[len(known_ages) // 2])
            for r in records:
                if not math.isfinite(r["age_years"]):
                    r["age_years"] = fallback_age
                    audit["eicu_stays_age_filled_from_same_patient"] += 1
                if r["age_years"] == 90:
                    audit["eicu_stays_age_censored_90"] += 1
                r["base_days"] = r["age_years"] * 365.25 - r["hospital_offset"] / 1440.0
            encounters = sorted(
                by_encounter.values(),
                key=lambda group: (min(r["age_years"] for r in group), min(r["discharge_year"] for r in group), min(int(r["encounter_id"]) for r in group)),
            )
            ordered, previous_end = [], -math.inf
            for group in encounters:
                group.sort(key=lambda r: (r["base_days"] + r["first_offset"] / 1440.0, int(r["stay_id"])))
                start = min(r["base_days"] + r["first_offset"] / 1440.0 for r in group)
                end = max(r["base_days"] + r["last_offset"] / 1440.0 for r in group)
                shift = max(0.0, previous_end + 1.0 / 1440.0 - start)
                if shift:
                    audit["eicu_encounters_sequence_adjusted"] += 1
                for r in group:
                    r["base_days"] += shift
                previous_end = end + shift
                ordered.extend(group)
            records = ordered
        sequence_id = f"{dataset}:patient:{subject}"
        segment_start = len(segment_rows)
        for r in records:
            segment_rows.append({
                "sequence_id": sequence_id,
                "source_sequence_id": r["sequence_id"],
                "file": r["file"],
                "row_start": int(r["row_start"]),
                "row_count": int(r["row_count"]),
                "base_days": float(r["base_days"]),
            })
        total = sum(int(r["row_count"]) for r in records)
        index_rows.append({
            "sequence_id": sequence_id,
            "dataset": dataset,
            "subject_id": subject,
            "split": next(iter(splits)),
            "encounter_id": "",
            "stay_id": "",
            "file": "",
            "row_start": 0,
            "row_count": total,
            "initial_count": 1,
            "segment_start": segment_start,
            "segment_count": len(records),
        })
        audit[f"patients:{dataset}:{next(iter(splits))}"] += 1
        audit[f"events:{dataset}:{next(iter(splits))}"] += total
        if len(records) > 1:
            audit[f"longitudinal_patients:{dataset}"] += 1
    for name, rows in (("segments.csv", segment_rows), ("sequence_index.csv", index_rows)):
        target = output / name
        temp = target.with_suffix(".tmp")
        with temp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        publish(temp, target)
    payload = torch.load(source / "adapter.pt", map_location="cpu", weights_only=False)
    payload["metadata"] = dict(payload["metadata"], time_unit="days", time_origin="demographic_birth_estimate", sequence_granularity="patient")
    target = output / "adapter.pt"
    torch.save(payload, target.with_suffix(".tmp"))
    publish(target.with_suffix(".tmp"), target)
    atomic_json(output / "complete.json", {
        "format": "ehr_state.sharded_ntp.v1",
        "sequence_granularity": "patient",
        "time_unit": "days",
        "sha256": {name: file_digest(output / name) for name in ("adapter.pt", "sequence_index.csv", "segments.csv")},
        "audit": dict(audit),
    })
    print(json.dumps(dict(audit), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-adapter", type=Path, required=True)
    parser.add_argument("--eicu-patients", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
