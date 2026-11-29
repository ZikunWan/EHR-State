"""Conservative record/visit-day fallbacks; never infer a nominal visit day."""

import pandas as pd


def prefer_event_day(event_day, record_day):
    """Keep a known event day, otherwise use the supplied recorded day."""
    return event_day if pd.notna(event_day) else record_day


def unique_visit_days(frame, patient_col, day_col):
    """Map exact patient/visit-number/name keys to unambiguous recorded days.

    A group with ANY missing day is rejected: an undated repeated visit must
    not silently inherit the date of another occurrence. Multiple assessments
    with the same known day are allowed. All inputs must share a day origin.
    """
    keys = [patient_col, "VISITNUM", "VISIT"]
    lookup = {}
    for key, rows in frame.groupby(keys, dropna=False):
        if any(pd.isna(value) for value in key) or not str(key[2]).strip():
            continue
        days = rows[day_col]
        if days.notna().all() and days.nunique() == 1:
            lookup[key] = days.iloc[0]
    return lookup


def visit_day(row, lookup, patient_col):
    return lookup.get((row[patient_col], row["VISITNUM"], row["VISIT"]), float("nan"))
