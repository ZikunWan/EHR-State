"""Create age-day copies of the joint MIMIC/eICU adapter and GenHPF cache."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from ehr_state.utils import file_signature, write_text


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
    parser.add_argument("--source-adapter", required=True)
    parser.add_argument("--output-adapter", required=True)
    parser.add_argument("--source-tasks", required=True)
    parser.add_argument("--output-tasks", required=True)
    parser.add_argument("--eicu-patients", required=True)
    args = parser.parse_args()
    source, output = os.path.realpath(args.source_adapter), os.path.realpath(args.output_adapter)
    if source == output or (os.path.dirname(source) or ".") != (os.path.dirname(output) or "."):
        raise ValueError("Output must be a sibling of the source adapter")
    if os.path.exists(os.path.join(output, "complete.json")) or os.path.exists(args.output_tasks):
        raise FileExistsError("Age-day outputs already complete")
    payload = torch.load(os.path.join(source, "adapter.pt"), map_location="cpu", weights_only=False)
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
    with open(os.path.join(source, "sequence_index.csv"), newline="") as handle:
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
    os.makedirs(output, exist_ok=True)
    shutil.copyfile(os.path.join(source, "sequence_index.csv"), os.path.join(output, "sequence_index.csv"))
    with open(os.path.join(output, "age_anchors.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stay_id", "age_days"])
        writer.writerows(anchor_rows)
    payload["metadata"] = dict(payload["metadata"], time_unit="days", time_origin="per_dataset_demographic_age")
    torch.save(payload, os.path.join(output, "adapter.pt"))
    tasks = torch.load(args.source_tasks, map_location="cpu", weights_only=False)
    if tasks["metadata"].get("time_unit") != "hours":
        raise ValueError("Expected hours tasks")
    tasks["metadata"] = dict(tasks["metadata"], time_unit="days", time_origin="per_dataset_demographic_age")
    os.makedirs((os.path.dirname(args.output_tasks) or "."), exist_ok=True)
    torch.save(tasks, args.output_tasks)
    write_text(os.path.join(output, "complete.json"), json.dumps({
        "format": "ehr_state.sharded_ntp.v1",
        "time_unit": "days",
        "time_origin": "per_dataset_demographic_age",
        "source": str(source),
        "missing_age_stays": missing,
        "filled_from_same_patient": same_patient,
        "global_median_age": global_median,
        "signature": {name: file_signature(os.path.join(output, name)) for name in ("adapter.pt", "sequence_index.csv", "age_anchors.csv")},
        "tasks_signature": file_signature(args.output_tasks),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
