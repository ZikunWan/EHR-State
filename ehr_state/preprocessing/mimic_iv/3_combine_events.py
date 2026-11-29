from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections.abc import Sequence
from contextlib import suppress
from datetime import datetime
from decimal import Decimal, InvalidOperation
from importlib import import_module
from typing import Any, Final, TypedDict

import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.mimic_iv.event_context import EVENT_TIME_FIELDS

logger = logging.getLogger(__name__)
_sort_events = import_module("ehr_state.preprocessing.mimic_iv.2_sort_events")
Event = _sort_events.Event
read_jsonl = _sort_events.read_jsonl

TIME_FORMAT: Final = "%Y-%m-%d %H:%M:%S"
DATE_FORMAT: Final = "%Y-%m-%d"
UNTIMED_EVENT_TYPES: Final = frozenset({"patients", "diagnoses_icd"})


class TimelineBlock(TypedDict):
    """Consecutive raw events of one type represented as a Timeline block."""

    file_name: str
    starttime: str | None
    endtime: str | None
    hadm_id: str | None
    items: list[Event]


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().lower() in {"", "nan", "none"}


def normalize_time(value: Any) -> str | None:
    """Normalize a MIMIC-IV timestamp while preserving missing times as ``None``."""
    if _is_missing(value):
        return None

    time_text = str(value).strip()
    try:
        return datetime.strptime(time_text, TIME_FORMAT).strftime(TIME_FORMAT)
    except ValueError:
        try:
            parsed_date = datetime.strptime(time_text, DATE_FORMAT)
        except ValueError as error:
            raise ValueError(f"Unsupported MIMIC-IV timestamp: {time_text!r}") from error
        return parsed_date.strftime(TIME_FORMAT)


def normalize_admission_id(value: Any) -> str | None:
    """Normalize integer-like hospital admission identifiers without float rounding."""
    if _is_missing(value):
        return None

    identifier = str(value).strip()
    try:
        decimal_id = Decimal(identifier)
    except InvalidOperation as error:
        raise ValueError(f"Invalid hadm_id: {identifier!r}") from error
    if decimal_id != decimal_id.to_integral_value():
        raise ValueError(f"hadm_id must be integer-like: {identifier!r}")
    return str(int(decimal_id))


def _stringify_event(event: Event) -> Event:
    """Stringify present values while preserving missing values as ``None``."""
    return {key: None if _is_missing(value) else str(value) for key, value in event.items()}


def _event_time(event_type: str, event: Event) -> str | None:
    if event_type in UNTIMED_EVENT_TYPES:
        return None
    time_field = EVENT_TIME_FIELDS.get(event_type)
    if time_field is None:
        raise ValueError(f"No Timeline time field registered for event type {event_type!r}")
    return normalize_time(event.get(time_field))


def _new_block(event_type: str, event: Event) -> TimelineBlock:
    timestamp = _event_time(event_type, event)
    return {
        "file_name": event_type,
        "starttime": timestamp,
        "endtime": timestamp,
        "hadm_id": normalize_admission_id(event.get("hadm_id")),
        "items": [event],
    }


def combine_events(events: list[Event]) -> list[TimelineBlock]:
    """Combine consecutive events of the same type into Timeline blocks.

    The input must already be in patient Timeline order. A block spans from its first
    valid occurrence time through its latest occurrence time. Patient metadata and
    diagnosis labels remain untimed.
    """
    blocks: list[TimelineBlock] = []
    current_block: TimelineBlock | None = None

    for raw_event in events:
        raw_event_type = raw_event.get("file_name")
        if _is_missing(raw_event_type):
            raise ValueError("Timeline event is missing file_name")

        event = _stringify_event(raw_event)
        event_type = str(raw_event_type).strip()
        if event_type == "note":
            raise ValueError("Note events are not part of the structured Timeline")

        if (
            current_block is None
            or current_block["file_name"] != event_type
            or current_block["hadm_id"] != normalize_admission_id(event.get("hadm_id"))
        ):
            if current_block is not None:
                blocks.append(current_block)
            current_block = _new_block(event_type, event)
            continue

        current_block["items"].append(event)
        timestamp = _event_time(event_type, event)
        if timestamp is None:
            continue
        if current_block["starttime"] is None:
            current_block["starttime"] = timestamp
        if current_block["endtime"] is None or timestamp > current_block["endtime"]:
            current_block["endtime"] = timestamp

    if current_block is not None:
        blocks.append(current_block)
    return blocks


def write_parquet(blocks: list[TimelineBlock], path: str) -> None:
    """Write complete patient blocks before atomically replacing the Parquet output."""
    records = [
        {**block, "items": json.dumps(block["items"], ensure_ascii=False)} for block in blocks
    ]
    frame = pd.DataFrame.from_records(
        records,
        columns=["file_name", "starttime", "endtime", "hadm_id", "items"],
    )

    os.makedirs((os.path.dirname(path) or "."), exist_ok=True)
    temporary_path = os.path.splitext(path)[0] + ".tmp.parquet"
    try:
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, path)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary_path)


def combine_patient(input_path: str, output_root: str) -> str:
    """Convert one sorted patient JSONL file into grouped Parquet Timeline blocks."""
    events = read_jsonl(input_path)
    if not events:
        raise ValueError(f"Sorted patient Timeline is empty: {input_path}")

    output_path = os.path.join(
        output_root, f"{os.path.basename(os.path.dirname(input_path) or '.')}.parquet"
    )
    write_parquet(combine_events(events), output_path)
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine sorted MIMIC-IV events into patient Timeline blocks."
    )
    parser.add_argument(
        "--root-dir", help="Directory containing the patients_sorted/ intermediate output."
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--config", default=DATA_CONFIGS["mimic_iv"])
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.root_dir is None:
        paths = load_paths(args.config, "mimic_iv")
        output_root = paths["timeline"]
        args.root_dir = paths["work"]
    else:
        output_root = os.path.join(args.root_dir, "patients_ehr")
    if args.num_workers < 1:
        raise ValueError("--num-workers must be at least 1")

    input_root = os.path.join(args.root_dir, "patients_sorted")
    if not os.path.isdir(input_root):
        raise FileNotFoundError(f"Sorted patient directory not found: {input_root}")

    candidates = (
        os.path.join(input_root, subject, "combined.jsonl") for subject in os.listdir(input_root)
    )
    input_paths = sorted(path for path in candidates if os.path.lexists(path))
    if not input_paths:
        raise FileNotFoundError(f"No patient combined.jsonl files found in {input_root}")

    os.makedirs(output_root, exist_ok=True)
    Parallel(n_jobs=args.num_workers)(
        delayed(combine_patient)(input_path, output_root)
        for input_path in tqdm(input_paths, desc="Combining patient events", unit="patient")
    )

    logger.info("Combined %d patient Timelines into %s", len(input_paths), output_root)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
