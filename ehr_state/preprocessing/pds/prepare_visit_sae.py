"""Build binary PDS labels for the onset of a recorded SAE in (current, next]."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from zipfile import ZipFile

import pandas as pd

from ehr_state.datasets.pds.task_info import SAE_TASK

# The date for raw study day 1 follows each trial's event preprocessing.
SOURCES = {
    "102": ("r_adver", "trials_d", ("DYSTRT",), "1995-06-21"),
    "103": ("r_aevbb", "SUBJ", ("AESDYTRT",), "2008-05-06"),
    "105": ("adverse", "trials_d", ("DY02",), "1995-09-22"),
    "118": ("ae", "RSUBJID", ("STRTDATE_DY", "ST_DY"), "2000-03-17"),
    "119": ("ae", "RSUBJID", ("AESTDY",), "2009-02-15"),
    "121": ("aae", "SUBJID", ("AESTDY",), "2006-01-10"),
    "122": ("aae", "SUBJID", ("AESTDY",), "2006-01-10"),
    "127": ("ae", "RSUBJID", ("I_AESTR_DY",), "1998-03-26"),
    "128": ("sae", "RSUBJID", ("ONSET_DY",), "1998-01-01"),
}
SPLITS = ("train", "val", "test")


from ehr_state.utils import file_signature, write_text


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows, fields):
    os.makedirs((os.path.dirname(path) or "."), exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def raw_evidence(archive, trial, patients):
    table, subject, day_fields, first_day = SOURCES[trial]
    member, = (
        name for name in archive.namelist()
        if f"AllProvidedFiles_{trial}/" in name and name.lower().endswith(f"/{table}.sas7bdat")
    )
    data = archive.read(member)
    events = pd.read_sas(io.BytesIO(data), format="sas7bdat", encoding="latin1")
    events["patient_id"] = events[subject].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    events = events.loc[events.patient_id.isin(patients)].copy()
    day = events[day_fields[0]].copy()
    for column in day_fields[1:]:
        day = day.fillna(events[column])
    ambiguous = pd.Series(False, index=events.index)
    if trial == "102":
        confirmed = events[["HOSP", "DISAB", "LTHREAT"]].eq("Y").any(axis=1) | events.OUTCOME.eq(3)
        ambiguous = events.INTERV.eq("Y") & ~confirmed
    elif trial == "105":
        confirmed = (
            events[["HOSPQ", "DISBLQ", "LTHRTQ", "INTERV"]].eq("Y").any(axis=1)
            | events.OUTCOM.eq(3)
        )
    elif trial == "128":
        confirmed = pd.Series(True, index=events.index)
    else:
        flag, yes, no = {
            "103": ("AESER", "1", "0"),
            "118": ("SERIOUS", "Yes", "No"),
            "127": ("AESER", "Yes", "No"),
        }.get(trial, ("AESER", "Y", "N"))
        confirmed = events[flag].eq(yes)
        # Undated blank forms alone are no evidence of an SAE.
        ambiguous = ~events[flag].isin([yes, no]) & day.notna()
    if not confirmed.any():
        raise ValueError(f"No confirmed SAE records found in {member}")
    first_day = date.fromisoformat(first_day)
    evidence = defaultdict(set)
    def study_date(raw_day):
        return None if pd.isna(raw_day) else first_day + timedelta(days=float(raw_day) - 1)

    week_fields = {"119": "AESTWK", "128": "ONSET_WK"}
    end_fields = {"121": "AEENDY", "122": "AEENDY"}
    for index, row in events.loc[confirmed | ambiguous].iterrows():
        earliest = latest = study_date(day.at[index])
        if earliest is None:
            if trial in week_fields and pd.notna(week := row[week_fields[trial]]):
                # These study weeks run from study day 7w-6 through 7w.
                earliest, latest = study_date(7 * week - 6), study_date(7 * week)
            elif trial in end_fields:
                latest = study_date(row[end_fields[trial]])
        evidence[row.patient_id].add((earliest, latest, bool(confirmed.at[index])))
    return evidence, {
        "member": member,
        "member_bytes": len(data),
        "confirmed_dated_records": int((confirmed & day.notna()).sum()),
        "confirmed_without_onset_day": int((confirmed & day.isna()).sum()),
        "ambiguous_dated_records": int((ambiguous & day.notna()).sum()),
    }


def interval_label(evidence, anchor, next_visit):
    """Return None when available SAE evidence cannot resolve the interval."""
    unknown = False
    for earliest, latest, confirmed in evidence:
        bounded = earliest is not None and latest is not None
        if bounded and confirmed and anchor < earliest <= latest <= next_visit:
            return 1
        if (earliest is None or earliest <= next_visit) and (latest is None or anchor < latest):
            unknown = True
    return None if unknown else 0


def input_indices(ranges):
    for part in ranges.split(";"):
        if part:
            start, *end = map(int, part.split("-"))
            stop = end[0] if end else start
            if len(end) > 1 or start < 0 or stop < start:
                raise ValueError(f"Invalid input_idx_ranges: {ranges!r}")
            yield from range(start, stop + 1)


def prepare_trial(archive, trial, patients_root, visitnum_root, output_root):
    original = os.path.join(patients_root, trial)
    windows = os.path.join(visitnum_root, trial) if trial in {"121", "122"} else os.path.join(original, "labels", "adverse_event_next_visit.csv")
    rows = read_rows(windows)
    fixed_splits = {
        row["patient_id"]: row["split"] for row in read_rows(os.path.join(original, "labels", "severe_outcome.csv"))
    }
    evidence, source = raw_evidence(archive, trial, fixed_splits)
    output = []
    counts = {split: Counter() for split in SPLITS}
    seen = set()
    patient_times = {}
    for index, row in enumerate(rows):
        patient, split = row["patient_id"], row["split"]
        anchor = datetime.fromisoformat(row["anchor_time"])
        next_visit = datetime.fromisoformat(row["next_time"])
        key = (patient, anchor)
        if key in seen or next_visit <= anchor or fixed_splits[patient] != split:
            raise ValueError(f"Invalid visit window or split: {trial}:{index}")
        seen.add(key)
        positions = set(input_indices(row["input_idx_ranges"]))
        if not positions:
            counts[split]["empty_history"] += 1
            continue
        if patient not in patient_times:
            patient_times[patient] = [
                datetime.fromisoformat(event["Time"]) if event["Time"] else None
                for event in read_rows(os.path.join(original, "patients", f"{patient}.csv"))
            ]
        times = patient_times[patient]
        if any(pos >= len(times) or times[pos] is None or times[pos] > anchor for pos in positions):
            raise ValueError(f"Invalid historical event selection: {trial}:{index}")
        label = interval_label(evidence[patient], anchor.date(), next_visit.date())
        if label is None:
            counts[split]["uncertain"] += 1
            continue
        counts[split]["positive" if label else "negative"] += 1
        output.append({**row, "label": label, "source_row_idx": index})
    filename = f"{SAE_TASK}.csv"
    fields = [*rows[0], "source_row_idx"]
    write_rows(os.path.join(output_root, trial, filename), output, fields)
    for split in SPLITS:
        write_rows(os.path.join(output_root, trial, split, filename),
                   (row for row in output if row["split"] == split), fields)
    return {
        **source,
        "windows_signature": file_signature(windows),
        "windows": len(rows),
        "by_split": {split: dict(counts[split]) for split in SPLITS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--patients-root", required=True)
    parser.add_argument("--visitnum-labels", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=False)
    with ZipFile(args.archive) as archive:
        report = {}
        for trial in SOURCES:
            report[trial] = prepare_trial(
                archive, trial, args.patients_root, args.visitnum_labels, args.output
            )
            print(trial, json.dumps(report[trial]["by_split"]), flush=True)
    write_text(os.path.join(args.output, "audit.json"), json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
