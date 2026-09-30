"""Occurrence time and admission identity for individual structured MIMIC events."""

from __future__ import annotations

import math
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

EVENT_TIME_FIELDS = {
    "admissions": "admittime",
    "transfers": "intime",
    "labevents": "charttime",
    "microbiologyevents": "charttime",
    "omr": "chartdate",
    "emar": "charttime",
    "procedures_icd": "chartdate",
    "edstays": "intime",
    "triage": "charttime",
    "medrecon": "charttime",
    "pyxis": "charttime",
    "vitalsign": "charttime",
    "diagnosis": "charttime",
    "icustays": "intime",
    "chartevents": "charttime",
    "inputevents": "starttime",
    "outputevents": "charttime",
    "procedureevents": "starttime",
}


def age_at_time(anchor_age: Any, anchor_year: Any, timestamp: datetime) -> float:
    """Year-resolution, de-identified age; not an exact birthday-derived age.

    MIMIC's over-89 anchor-age convention is retained, not reverse engineered.
    """
    age, year = float(anchor_age), float(anchor_year)
    if not math.isfinite(age) or not math.isfinite(year) or not year.is_integer():
        raise ValueError("Invalid age anchor")
    result = age + timestamp.year - int(year)
    if result < 0:
        raise ValueError("Sequence precedes the patient age anchor by an invalid interval")
    return result


def event_context(event_type: str, item: dict[str, Any]) -> tuple[datetime | None, str]:
    """Read item-level fields; never borrow time or admission from a grouped block.

    These are occurrence times, not result-availability times. Patient metadata
    and untimed diagnosis labels have no occurrence time. Missing item fields
    stay missing, so downstream eligibility can exclude and count them.
    """
    field = EVENT_TIME_FIELDS.get(event_type)
    if field is None and event_type not in {"patients", "diagnoses_icd"}:
        raise ValueError(f"No occurrence-time field registered for {event_type!r}")
    time_text = str(item.get(field) or "").strip() if field else ""
    timestamp = None
    if time_text.lower() not in {"", "none", "nan", "null", "nat"}:
        try:
            timestamp = datetime.fromisoformat(time_text)
        except ValueError as error:
            raise ValueError(f"Invalid {event_type}.{field} timestamp") from error
        if timestamp.tzinfo is not None:
            raise ValueError("MIMIC occurrence times must be timezone-naive")
    admission = str(item.get("hadm_id") or "").strip()
    if admission.lower() in {"", "none", "nan", "null"}:
        return timestamp, ""
    try:
        number = Decimal(admission)
    except InvalidOperation as error:
        raise ValueError("Invalid item-level admission identifier") from error
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError("Item-level admission identifier must be an integer")
    return timestamp, str(int(number))
