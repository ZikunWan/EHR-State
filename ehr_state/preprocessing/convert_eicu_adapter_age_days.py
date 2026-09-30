"""Create age-day copies of the joint MIMIC/eICU adapter and GenHPF cache."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ehr_state.datasets.sharded_timeline import file_digest


def parsed_age(value: str) -> float:
    if value == "> 89":
        return 90.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if 0 <= number <= 120 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-adapter", type=Path, required=True)
    parser.add_argument("--output-adapter", type=Path, required=True)
    parser.add_argument("--source-tasks", type=Path, required=True)
    parser.add_argument("--output-tasks", type=Path, required=True)
    parser.add_argument("--eicu-patients", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source_adapter.resolve(), args.output_adapter.resolve()
    if source == output or source.parent != output.parent:
        raise ValueError("Output must be a sibling of the source adapter")
    if (output / "complete.json").exists() or args.output_tasks.exists():
        raise FileExistsError("Age-day outputs already complete")
    payload = torch.load(source / "adapter.pt", map_location="cpu", weights_only=False)
    if payload["metadata"].get("time_unit") != "hours":
        raise ValueError("Expected hours adapter")
    patients = pd.read_csv(
        args.eicu_patients,
        usecols=["patientunitstayid", "uniquepid", "age"],
        dtype=str,
    ).fillna("")
    ages = {row.patientunitstayid: parsed_age(row.age) for row in patients.itertuples(index=False)}
    by_patient = defaultdict(list)
    for row in patients.itertuples(index=False):
        if np.isfinite(ages[row.patientunitstayid]):
            by_patient[row.uniquepid].append(ages[row.patientunitstayid])
    global_median = float(np.median([age for age in ages.values() if np.isfinite(age)]))
    anchor_rows, missing, same_patient = [], 0, 0
    with (source / "sequence_index.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["dataset"] != "eicu":
                if row["dataset"] != "mimic_iv":
                    raise ValueError("Unexpected dataset in source adapter")
                continue
            age = ages.get(row["stay_id"], float("nan"))
            if not np.isfinite(age):
                alternatives = by_patient.get(row["subject_id"], [])
                age = float(np.median(alternatives)) if alternatives else global_median
                missing += 1
                same_patient += bool(alternatives)
            anchor_rows.append((row["stay_id"], age * 365.25))
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "sequence_index.csv", output / "sequence_index.csv")
    with (output / "age_anchors.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stay_id", "age_days"])
        writer.writerows(anchor_rows)
    payload["metadata"] = dict(payload["metadata"], time_unit="days", time_origin="per_dataset_demographic_age")
    torch.save(payload, output / "adapter.pt")
    tasks = torch.load(args.source_tasks, map_location="cpu", weights_only=False)
    if tasks["metadata"].get("time_unit") != "hours":
        raise ValueError("Expected hours tasks")
    tasks["metadata"] = dict(tasks["metadata"], time_unit="days", time_origin="per_dataset_demographic_age")
    args.output_tasks.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tasks, args.output_tasks)
    (output / "complete.json").write_text(json.dumps({
        "format": "ehr_state.sharded_ntp.v1",
        "time_unit": "days",
        "time_origin": "per_dataset_demographic_age",
        "source": str(source),
        "missing_age_stays": missing,
        "filled_from_same_patient": same_patient,
        "global_median_age": global_median,
        "sha256": {name: file_digest(output / name) for name in ("adapter.pt", "sequence_index.csv", "age_anchors.csv")},
        "tasks_sha256": file_digest(args.output_tasks),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
