"""Create PDS next-visit SAE samples directly from recorded events and visit windows."""

import argparse
import csv
import os
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from importlib import import_module

import numpy as np
import pandas as pd

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.pds.task_info import TRIALS
from ehr_state.preprocessing.pds.raw.convert import sas_trial_directory

timelines = import_module("ehr_state.preprocessing.pds.1_build_patient_timelines")
ACTUAL_VISIT_TRIALS = {"121", "122"}
OUTPUT_FIELDS = (
    "patient_id",
    "split",
    "anchor_time",
    "next_time",
    "input_idx_ranges",
    "label",
    "source_row_idx",
)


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


def sas_table_path(trial_dir: str, table: str) -> str:
    """Find one original SAS table within its trial folder."""
    filename = f"{table}.sas7bdat".casefold()
    matches = [
        os.path.join(parent, name)
        for parent, _, files in os.walk(trial_dir)
        for name in files
        if name.casefold() == filename
    ]
    if not matches:
        raise FileNotFoundError(f"Missing SAS table {filename} in {trial_dir}")
    if len(matches) != 1:
        raise ValueError(f"Multiple SAS tables named {filename} in {trial_dir}")
    return matches[0]


def raw_evidence(trial_dir, trial, patients):
    table, subject, day_fields, first_day = SOURCES[trial]
    path = sas_table_path(trial_dir, table)
    events = pd.read_sas(path, format="sas7bdat", encoding="latin1")
    events["patient_id"] = (
        events[subject].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    )
    events = events.loc[events.patient_id.isin(patients)].copy()
    day = events[day_fields[0]].copy()
    for column in day_fields[1:]:
        day = day.fillna(events[column])
    ambiguous = pd.Series(False, index=events.index)
    if trial == "102":
        confirmed = events[["HOSP", "DISAB", "LTHREAT"]].eq("Y").any(axis=1) | events.OUTCOME.eq(3)
        ambiguous = events.INTERV.eq("Y") & ~confirmed
    elif trial == "105":
        confirmed = events[["HOSPQ", "DISBLQ", "LTHRTQ", "INTERV"]].eq("Y").any(
            axis=1
        ) | events.OUTCOM.eq(3)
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
        raise ValueError(f"No confirmed SAE records found in {path}")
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
        "source_file": path,
        "source_bytes": os.path.getsize(path),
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


def _ae_mask(patient_events):
    item = patient_events["Item"].fillna("").astype(str).str.strip().str.lower()
    value = patient_events["Value"].fillna("").astype(str).str.strip().str.lower()
    category = patient_events["Category"].fillna("").astype(str).str.strip().str.lower()

    keyword = (
        item.str.contains("adverse event", regex=False)
        | item.str.contains("serious adverse event", regex=False)
        | item.str.contains("non-serious adverse event", regex=False)
        | item.str.contains("toxicity", regex=False)
        | item.str.contains("neurotoxicity", regex=False)
        | item.str.contains("febrile neutropenia", regex=False)
        | item.str.contains("long term toxicity", regex=False)
    )
    ae_grade = category.eq("condition_occurrence") & value.isin(
        ["mild", "moderate", "severe", "grade 1", "grade 2", "grade 3", "grade 4", "grade 5"]
    )
    ae_start_end = (
        category.eq("condition_occurrence")
        & (item.str.endswith(" start") | item.str.endswith(" end") | item.str.endswith(" stop"))
        & ~item.isin(["death", "clinical progression"])
    )
    return (keyword | ae_grade | ae_start_end).to_numpy()


def _encode_ranges(end_idx, drop_mask=None):
    if end_idx < 0:
        return ""
    keep = np.ones(end_idx + 1, dtype=bool)
    if drop_mask is not None and len(drop_mask):
        keep &= ~drop_mask[: end_idx + 1]
    idxs = np.flatnonzero(keep)
    if len(idxs) == 0:
        return ""
    breaks = np.where(np.diff(idxs) != 1)[0]
    starts = np.r_[idxs[0], idxs[breaks + 1]]
    ends = np.r_[idxs[breaks], idxs[-1]]
    return ";".join(str(s) if s == e else f"{s}-{e}" for s, e in zip(starts, ends, strict=True))


def read_sas_table(trial_dir: str, table: str) -> pd.DataFrame:
    """Read the named SAS table from the trial folder."""
    return pd.read_sas(sas_table_path(trial_dir, table), format="sas7bdat", encoding="latin1")


def patient_history(root: str, patient: str) -> tuple[np.ndarray, np.ndarray]:
    """Return source-row times and the original adverse-event reporting mask."""
    rows, times = timelines.rows_with_times(os.path.join(root, patient + ".csv"))
    return np.asarray(times, dtype="datetime64[ns]"), _ae_mask(pd.DataFrame(rows))


def history_ranges(times: np.ndarray, mask: np.ndarray, anchor: datetime) -> str:
    at = np.datetime64(anchor)
    end = int(np.searchsorted(times, at, side="right")) - 1
    return _encode_ranges(end, mask) if end >= 0 else ""


def actual_visit_windows(
    trial_dir: str, trial: str, membership: dict[str, str], patients_root: str
) -> list[dict]:
    """Pair adjacent recorded VISITNUMs and omit pairs that touch conflicting visit dates."""
    visits = defaultdict(lambda: defaultdict(set))
    for table, field in (("avs", "VSDY"), ("aqsecog", "QSDY")):
        frame = read_sas_table(trial_dir, table)[["SUBJID", "VISITNUM", field]].dropna()
        for subject, visit, day in frame.itertuples(index=False, name=None):
            subject = str(subject).strip()
            if subject in membership:
                visits[subject][int(visit)].add(int(day))
    study = read_sas_table(trial_dir, "aslinfo")
    durations = {
        str(subject).strip(): int(duration)
        for subject, duration in zip(study["SUBJID"], study["STYDURD"], strict=True)
    }
    start = datetime.fromisoformat(SOURCES[trial][3])
    windows = []
    for subject in sorted(membership):
        ordered = sorted(visits[subject].items())
        if len(ordered) < 2:
            continue
        times, mask = patient_history(patients_root, subject)
        for (_, days), (_, next_days) in zip(ordered, ordered[1:], strict=False):
            if len(days) != 1 or len(next_days) != 1:
                continue
            (day,) = days
            (next_day,) = next_days
            if next_day <= day or next_day > durations[subject]:
                continue
            anchor, next_visit = (
                start + timedelta(days=day - 1),
                start + timedelta(days=next_day - 1),
            )
            ranges = history_ranges(times, mask, anchor)
            if ranges:
                windows.append(
                    {
                        "patient_id": subject,
                        "split": membership[subject],
                        "anchor_time": anchor.isoformat(),
                        "next_time": next_visit.isoformat(),
                        "input_idx_ranges": ranges,
                    }
                )
    return windows


def build_trial(
    trial_dir: str, input_root: str, split_root: str, output: str, trial: str, *, from_sas: bool
) -> None:
    """Write just the resolved SAE examples, preserving original window row IDs."""
    root = os.path.join(input_root, trial)
    patients = os.path.join(root, "patients")
    membership = timelines.fixed_splits(split_root, trial)
    if trial in ACTUAL_VISIT_TRIALS:
        windows = actual_visit_windows(trial_dir, trial, membership, patients)
    else:
        name = "visit_windows.csv" if from_sas else "adverse_event_next_visit.csv"
        windows = timelines.read_rows(os.path.join(root, "labels", name))
    evidence, _ = raw_evidence(trial_dir, trial, membership)
    history = {}
    counts = Counter()
    seen = set()
    result = []
    for source_row, row in enumerate(windows):
        patient = row["patient_id"]
        fold = membership[patient]
        anchor = datetime.fromisoformat(row["anchor_time"])
        next_visit = datetime.fromisoformat(row["next_time"])
        key = (patient, anchor)
        if fold != (row.get("split") or fold) or next_visit <= anchor or key in seen:
            raise ValueError(f"Invalid visit window or split for trial {trial}, row {source_row}")
        seen.add(key)
        if patient not in history:
            history[patient] = patient_history(patients, patient)
        times, mask = history[patient]
        if "input_idx_ranges" in row:
            ranges = row["input_idx_ranges"]
        else:
            ranges = history_ranges(times, mask, anchor)
        if not ranges:
            counts["empty_history"] += 1
            continue
        positions = np.fromiter(input_indices(ranges), dtype=np.int64)
        at = np.datetime64(anchor)
        if (
            positions.max() >= len(times)
            or np.isnat(times[positions]).any()
            or (times[positions] > at).any()
        ):
            raise ValueError(f"Invalid history range for trial {trial}, row {source_row}")
        label = interval_label(evidence[patient], anchor.date(), next_visit.date())
        if label is None:
            counts["uncertain"] += 1
            continue
        counts[fold] += 1
        result.append(
            {
                "patient_id": patient,
                "split": fold,
                "anchor_time": row["anchor_time"],
                "next_time": row["next_time"],
                "input_idx_ranges": ranges,
                "label": label,
                "source_row_idx": source_row,
            }
        )
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(result)
    print(f"PDS {trial}: {dict(counts)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["pds"])
    parser.add_argument("--trial", action="append", choices=TRIALS)
    parser.add_argument(
        "--from-sas", action="store_true", help="Read the normalized outputs of step 1."
    )
    args = parser.parse_args()
    paths = load_paths(args.config, "pds")
    root = paths["normalized"] if args.from_sas else paths["raw"]
    for trial in args.trial or TRIALS:
        build_trial(
            sas_trial_directory(paths["raw"], trial),
            root,
            paths["splits"],
            os.path.join(paths["sae_samples"], trial + ".csv"),
            trial,
            from_sas=args.from_sas,
        )


if __name__ == "__main__":
    main()
