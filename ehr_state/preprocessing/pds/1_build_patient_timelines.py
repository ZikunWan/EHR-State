"""Build PDS age-day timelines in source CSV order using fixed patient splits."""

import argparse
import csv
import math
import os
import re
from datetime import datetime, timedelta
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.pds.task_info import SPLITS, TRIALS
from ehr_state.preprocessing.pds.raw.convert import convert_trial

AGE_ITEMS = {"age", "age group", "age range"}
NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")
SCHEMA = pa.schema(
    [
        ("trial_id", pa.string()),
        ("patient_id", pa.string()),
        ("split", pa.string()),
        ("source_index", pa.int32()),
        ("time", pa.timestamp("us")),
        ("age_days", pa.float64()),
        ("time_imputed", pa.bool_()),
        ("item", pa.string()),
        ("code", pa.string()),
        ("description", pa.string()),
        ("value", pa.string()),
        ("unit", pa.string()),
        ("category", pa.string()),
    ]
)


def read_rows(path: str) -> list[dict[str, str]]:
    """Read original CSV values without changing patient IDs or source row order."""
    with open(path, newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def fixed_splits(root: str, trial: str) -> dict[str, str]:
    """Load the existing trial membership, with the input spelling 'val'."""
    membership = {}
    for split in SPLITS.values():
        for row in read_rows(os.path.join(root, trial, split + ".csv")):
            patient = row["patient_id"].strip()
            if patient in membership:
                raise ValueError(f"Repeated patient in the fixed split for trial {trial}")
            membership[patient] = split
    return membership


def rows_with_times(path: str) -> tuple[list[dict[str, str]], list[datetime]]:
    """Preserve time ordering and apply the original deterministic fill for undated events."""
    rows = read_rows(path)
    if not rows:
        raise ValueError("Empty PDS patient timeline")
    times = [datetime.fromisoformat(r["Time"].strip()) if r["Time"].strip() else None for r in rows]
    for i in range(1, len(times)):
        if times[i] is None:
            times[i] = times[i - 1]
    for i in range(len(times) - 2, -1, -1):
        if times[i] is None:
            times[i] = times[i + 1]
    if all(t is None for t in times):
        times = [datetime(2000, 1, 1)] * len(times)
    if any(t is None for t in times) or any(b < a for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("PDS patient events must have ordered times")
    return rows, times


def parse_age(value: str) -> tuple[float | None, str | None]:
    """Interpret the original numeric, range and bound age encodings."""
    value = str(value).strip()
    try:
        age = float(value)
        return (age, "exact") if math.isfinite(age) else (None, None)
    except ValueError:
        numbers = [float(item) for item in NUMBER_PATTERN.findall(value)]
        if len(numbers) >= 2:
            return (sum(numbers[:2]) / 2, "range")
        if len(numbers) == 1:
            return (numbers[0], "bound")
    return None, None


def inspect_age(path: str) -> tuple[datetime, float | None, str | None]:
    """Find the first usable age and its time in the patient's original events."""
    rows, times = rows_with_times(path)
    for row, time in zip(rows, times, strict=True):
        if row["Item"].strip().lower() in AGE_ITEMS:
            age, age_source = parse_age(row["Value"])
            if age is not None:
                return time, age, age_source
    return times[0], None, None


def build_trial(input_root: str, split_root: str, output_root: str, trial: str) -> None:
    membership = fixed_splits(split_root, trial)
    patient_root = os.path.join(input_root, trial, "patients")
    paths = {
        name[:-4]: os.path.join(patient_root, name)
        for name in os.listdir(patient_root)
        if name.endswith(".csv")
    }
    if paths.keys() != membership.keys():
        raise ValueError(f"Patient CSVs and fixed splits differ for PDS trial {trial}")
    ages = {patient: inspect_age(path) for patient, path in paths.items()}
    train_ages = [
        info[1] for p, info in ages.items() if membership[p] == "train" and info[1] is not None
    ]
    if not train_ages:
        raise ValueError(f"No observed training ages for PDS trial {trial}")
    median_age = median(train_ages)
    output = os.path.join(output_root, trial)
    os.makedirs(output)
    index, batch = [], []
    offset = 0
    with pq.ParquetWriter(
        os.path.join(output, "events.parquet"), SCHEMA, compression="zstd"
    ) as writer:
        for patient in sorted(paths):
            reference, age, age_source = ages[patient]
            if age is None:
                age, age_source = median_age, "site_train_median"
            birth = reference - timedelta(days=round(age * 365.25))
            rows, times = rows_with_times(paths[patient])
            common = {"trial_id": trial, "patient_id": patient, "split": membership[patient]}
            batch.append(
                {
                    **common,
                    "source_index": -1,
                    "time": birth,
                    "age_days": 0.0,
                    "time_imputed": False,
                    "item": "Birth",
                    "code": "MEDS_BIRTH",
                    "description": "Birth",
                    "value": "",
                    "unit": "",
                    "category": "person",
                }
            )
            for source_index, (row, time) in enumerate(zip(rows, times, strict=True)):
                batch.append(
                    {
                        **common,
                        "source_index": source_index,
                        "time": time,
                        "age_days": (time - birth).total_seconds() / 86400,
                        "time_imputed": not row["Time"].strip(),
                        "item": row["Item"],
                        "code": row["Code"] or row["Item"],
                        "description": row["Description"] or row["Item"],
                        "value": row["Value"],
                        "unit": row["Unit"],
                        "category": row["Category"],
                    }
                )
            index.append(
                {
                    **common,
                    "row_start": offset,
                    "row_count": len(rows) + 1,
                    "age_years": age,
                    "age_source": age_source,
                    "inferred_birth_time": birth.isoformat(),
                }
            )
            offset += len(rows) + 1
            if len(batch) >= 50_000:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    with open(
        os.path.join(output, "sequence_index.csv"), "x", newline="", encoding="utf-8"
    ) as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=list(index[0]))
        csv_writer.writeheader()
        csv_writer.writerows(index)
    print(f"PDS {trial}: {len(index)} patients and {offset} events", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["pds"])
    parser.add_argument("--trial", action="append", choices=TRIALS)
    parser.add_argument(
        "--from-sas", action="store_true", help="Convert source tables before building timelines."
    )
    args = parser.parse_args()
    paths = load_paths(args.config, "pds")
    trials = args.trial or TRIALS
    input_root = paths["normalized"] if args.from_sas else paths["raw"]
    for trial in trials:
        if args.from_sas:
            convert_trial(paths["raw"], trial, os.path.join(input_root, trial))
        build_trial(input_root, paths["splits"], paths["timelines"], trial)


if __name__ == "__main__":
    main()
