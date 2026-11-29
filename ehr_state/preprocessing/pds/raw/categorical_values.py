"""Export audited PDS grades and categories as text without changing event identity."""

import csv
import os
from functools import lru_cache

FIELDS = ("Code", "Item", "Category", "Unit")


def _context(values):
    code, item, category, unit = values
    return str(code).strip(), str(item).strip(), str(category).strip(), " ".join(str(unit).split())


@lru_cache(maxsize=1)
def _rules_by_trial():
    rules = {}
    path = os.path.join(os.path.dirname(__file__), "categorical_values.csv")
    with open(path, encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            trial_rules = rules.setdefault(row["Trial"], {})
            key = (*_context(row[field] for field in FIELDS), int(row["GradeOrCategory"]))
            if key in trial_rules:
                raise ValueError(
                    f"Duplicate PDS categorical value rule in trial {row['Trial']}: {key}"
                )
            trial_rules[key] = row["TextValue"]
    return rules


def apply_categorical_values(events, trial):
    """Return events for CSV export, preserving order, columns and untouched values."""
    rules = _rules_by_trial().get(str(trial))
    if not rules:
        return events

    codes = {key[0] for key in rules}
    candidates = events["Code"].fillna("").astype(str).str.strip().isin(codes)
    context = events.loc[candidates, list(FIELDS)].fillna("")
    updates = {}
    for (index, *fields), value in zip(
        context.itertuples(), events.loc[candidates, "Value"], strict=True
    ):
        try:
            number = float(str(value).strip())
        except (TypeError, ValueError, OverflowError):
            continue
        if number.is_integer():
            replacement = rules.get((*_context(fields), int(number)))
            if replacement is not None:
                updates[index] = replacement
    if not updates:
        return events

    result = events.copy()
    result["Value"] = result["Value"].astype(object)
    result.loc[list(updates), "Value"] = list(updates.values())
    return result
