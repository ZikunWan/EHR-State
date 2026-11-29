from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any, Final

from joblib import Parallel, delayed
from tqdm.auto import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.mimic_iv.event_context import EVENT_TIME_FIELDS

logger = logging.getLogger(__name__)

type Event = dict[str, Any]
type EventSorter = Callable[[list[Event]], list[Event]]

# These fields represent the event occurrence or interval-start time used by the Timeline.

ED_EVENT_ORDER: Final = {
    "edstays": 0,
    "triage": 1,
    "medrecon": 2,
    "pyxis": 3,
    "vitalsign": 4,
    "diagnosis": 5,
}

DEFERRED_EVENT_TYPES: Final = frozenset({"diagnoses_icd"})


def _identifier(value: Any) -> str:
    """Return a sortable identifier while treating missing pandas values as empty."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value)
    if text.lower() in {"nan", "none"}:
        return ""
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        return text[:-2]
    return text


def _parse_time(value: Any, *, event_type: str, field_name: str) -> datetime | None:
    """Parse an event time without inventing a timestamp for missing values."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None

    time_text = str(value).strip()
    if not time_text or time_text.lower() in {"nan", "none"}:
        return None

    try:
        return datetime.fromisoformat(time_text)
    except ValueError as error:
        raise ValueError(
            f"Invalid {field_name!r} for event type {event_type!r}: {time_text!r}"
        ) from error


def event_time(event: Event) -> datetime | None:
    """Return the Timeline occurrence time defined for an event type."""
    event_type = str(event.get("file_name", ""))
    field_name = EVENT_TIME_FIELDS.get(event_type)
    if field_name is None:
        return None
    return _parse_time(event.get(field_name), event_type=event_type, field_name=field_name)


def sort_ed(events: list[Event]) -> list[Event]:
    """Sort ED events and assign their documented encounter-boundary times.

    MIMIC-IV does not timestamp ``triage`` or ``diagnosis`` rows. Triage becomes
    available immediately after ED arrival, while an ED diagnosis becomes available
    at discharge. Copies are modified so the source event list remains unchanged.
    """
    copied_events = [event.copy() for event in events]
    stays = {
        _identifier(event.get("stay_id")): event
        for event in copied_events
        if event.get("file_name") == "edstays"
    }

    for event in copied_events:
        event_type = str(event.get("file_name", ""))
        if event_type not in {"triage", "diagnosis"}:
            continue

        stay_id = _identifier(event.get("stay_id"))
        stay = stays.get(stay_id)
        if stay is None:
            raise ValueError(f"ED {event_type!r} event references unknown stay_id {stay_id!r}")

        boundary_field = "intime" if event_type == "triage" else "outtime"
        boundary_time = _parse_time(
            stay.get(boundary_field),
            event_type="edstays",
            field_name=boundary_field,
        )
        if boundary_time is None:
            raise ValueError(f"ED stay {stay_id!r} is missing {boundary_field!r}")

        if event_type == "triage":
            boundary_time += timedelta(seconds=1)
        event["charttime"] = boundary_time.isoformat(sep=" ")

    def sort_key(event: Event) -> tuple[str, datetime, int]:
        event_type = str(event.get("file_name", ""))
        if event_type in {"edstays", "triage"}:
            timestamp = datetime.min
        elif event_type == "diagnosis":
            timestamp = datetime.max
        else:
            timestamp = event_time(event)
            if timestamp is None:
                raise ValueError(f"ED event type {event_type!r} has no sortable timestamp")
        return (
            _identifier(event.get("stay_id")),
            timestamp,
            ED_EVENT_ORDER.get(event_type, len(ED_EVENT_ORDER)),
        )

    return sorted(copied_events, key=sort_key)


def sort_icu(events: list[Event]) -> list[Event]:
    """Sort ICU events by admission and stay, keeping each stay anchor first."""

    def sort_key(event: Event) -> tuple[str, str, int, datetime]:
        event_type = str(event.get("file_name", ""))
        is_stay_anchor = event_type == "icustays"
        timestamp = event_time(event)
        if timestamp is None and not is_stay_anchor:
            raise ValueError(f"ICU event type {event_type!r} has no sortable timestamp")
        return (
            _identifier(event.get("hadm_id")),
            _identifier(event.get("stay_id")),
            0 if is_stay_anchor else 1,
            timestamp or datetime.min,
        )

    return sorted(events, key=sort_key)


def _insert_deferred_events(timed_events: list[Event], deferred_events: list[Event]) -> list[Event]:
    """Place untimed labels after the last timed event from the same admission."""
    last_position_by_admission: dict[str, int] = {}
    for position, event in enumerate(timed_events):
        admission_id = _identifier(event.get("hadm_id"))
        if admission_id:
            last_position_by_admission[admission_id] = position

    deferred_by_position: dict[int, list[Event]] = {}
    trailing_events: list[Event] = []
    for event in deferred_events:
        admission_id = _identifier(event.get("hadm_id"))
        position = last_position_by_admission.get(admission_id)
        if position is None:
            trailing_events.append(event)
        else:
            deferred_by_position.setdefault(position, []).append(event)

    result: list[Event] = []
    for position, event in enumerate(timed_events):
        result.append(event)
        result.extend(deferred_by_position.get(position, []))
    result.extend(trailing_events)
    return result


def sort_timeline(events: list[Event]) -> list[Event]:
    """Sort merged patient events using their clinically defined Timeline times.

    Patient metadata remains first. Diagnosis labels and records without a reliable
    occurrence time are placed after the last timed event from the same admission.
    """
    patient_events: list[Event] = []
    timed_events: list[tuple[datetime, Event]] = []
    deferred_events: list[Event] = []

    for event in events:
        event_type = str(event.get("file_name", ""))
        if event_type == "patients":
            patient_events.append(event)
            continue

        timestamp = event_time(event)
        if event_type in DEFERRED_EVENT_TYPES or timestamp is None:
            deferred_events.append(event)
        else:
            timed_events.append((timestamp, event))

    # Python's stable sort preserves source order when two events share a timestamp.
    timed_events.sort(key=lambda item: item[0])
    sorted_events = [event for _, event in timed_events]
    return patient_events + _insert_deferred_events(sorted_events, deferred_events)


def sort_hosp(events: list[Event]) -> list[Event]:
    """Compatibility wrapper for callers using the former hospital sorter name."""
    return sort_timeline(events)


def sort_combined_data(events_by_source: dict[str, list[Event]]) -> list[Event]:
    """Combine the explicitly registered MIMIC-IV sources into one Timeline."""
    combined_events = [
        event for source_name in SOURCE_SORTERS for event in events_by_source.get(source_name, [])
    ]
    return sort_timeline(combined_events)


SOURCE_SORTERS: Final[dict[str, EventSorter]] = {
    "hosp.jsonl": sort_hosp,
    "ed.jsonl": sort_ed,
    "icu.jsonl": sort_icu,
}


def read_jsonl(path: str) -> list[Event]:
    """Read a patient JSONL file and report the location of malformed records."""
    events: list[Event] = []
    with open(path, encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            if not isinstance(event, dict):
                raise ValueError(f"Expected a JSON object in {path} at line {line_number}")
            events.append(event)
    return events


def write_jsonl(events: list[Event], path: str) -> None:
    """Write a complete JSONL file before atomically replacing the prior output."""
    os.makedirs((os.path.dirname(path) or "."), exist_ok=True)
    temporary_path = os.fspath(path) + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as output_file:
        for event in events:
            output_file.write(json.dumps(event, ensure_ascii=False))
            output_file.write("\n")
    os.replace(temporary_path, path)


def sort_patient(source_dir: str, output_root: str) -> bool:
    """Sort one patient's registered source files and return whether hospital data exists."""
    events_by_source: dict[str, list[Event]] = {}
    for source_name, sorter in SOURCE_SORTERS.items():
        source_path = os.path.join(source_dir, source_name)
        if os.path.isfile(source_path):
            events_by_source[source_name] = sorter(read_jsonl(source_path))

    combined_events = sort_combined_data(events_by_source)
    output_path = os.path.join(output_root, os.path.basename(source_dir), "combined.jsonl")
    write_jsonl(combined_events, output_path)
    return "hosp.jsonl" in events_by_source


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sort merged MIMIC-IV patient events.")
    parser.add_argument(
        "--root-dir", help="Directory containing the patients/ intermediate output."
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--config", default=DATA_CONFIGS["mimic_iv"])
    args = parser.parse_args(argv)
    if args.root_dir is None:
        paths = load_paths(args.config, "mimic_iv")
        args.root_dir = paths["work"]
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.num_workers < 1:
        raise ValueError("--num-workers must be at least 1")

    patient_root = os.path.join(args.root_dir, "patients")
    if not os.path.isdir(patient_root):
        raise FileNotFoundError(f"Patient directory not found: {patient_root}")

    subject_dirs = sorted(
        path
        for path in (os.path.join(patient_root, name) for name in os.listdir(patient_root))
        if os.path.isdir(path)
    )
    output_root = os.path.join(args.root_dir, "patients_sorted")
    os.makedirs(output_root, exist_ok=True)

    has_hospital_data = Parallel(n_jobs=args.num_workers)(
        delayed(sort_patient)(subject_dir, output_root)
        for subject_dir in tqdm(subject_dirs, desc="Sorting patient timelines")
    )
    missing_hospital_count = has_hospital_data.count(False)

    logger.info("Sorted %d patient timelines into %s", len(subject_dirs), output_root)
    logger.info("Patients without hosp.jsonl: %d", missing_hospital_count)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
