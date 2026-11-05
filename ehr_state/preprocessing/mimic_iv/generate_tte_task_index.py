"""Generate MIMIC-IV time-to-event task indexes."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shutil
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from tqdm.auto import tqdm

from ehr_state.datasets.mimic_iv.dataset import read_patient_timeline
from ehr_state.datasets.mimic_iv.event_mapping import safe_read
from ehr_state.preprocessing.tte_utils import (
    add_duration_fields,
    group_records_by_key,
    parse_time,
    read_csv_records,
)

logger = logging.getLogger(__name__)

type TimelineBlock = dict[str, Any]
type SourceRecord = dict[str, str]
type SubjectRecords = tuple[str, list[tuple[str, SourceRecord]]]
type TteRow = dict[str, Any]

tte_task_specs = {
    "ED_Inpatient_Mortality": ("Time_to_Inpatient_Mortality_after_ED", None),
    "ED_ICU_Tranfer_12hour": ("Time_to_ICU_Transfer_after_ED", 0.5),
    "ED_Reattendance_3day": ("Time_to_ED_Reattendance", 3.0),
    "Readmission_60day": ("Time_to_Hospital_Readmission", 60.0),
    "Inpatient_Mortality": ("Time_to_Inpatient_Mortality", None),
    "LengthOfStay_7day": ("Time_to_Hospital_Discharge", None),
    "ICU_Mortality_14day": ("Time_to_ICU_Mortality", 14.0),
    "ICU_Stay_14day": ("Time_to_ICU_Discharge", None),
    "ICU_Readmission": ("Time_to_ICU_Readmission", None),
}
valid_splits = ("train", "val", "test")
worker_timeline_dir: str | None = None


@dataclass(frozen=True)
class GenerationConfig:
    """Resolved paths and execution settings for TTE index generation."""

    timeline_dir: str
    train_index_dir: str
    val_index_dir: str
    test_index_dir: str
    output_dir: str
    splits: tuple[str, ...]
    num_workers: int
    worker_chunksize: int
    batch_size: int
    overwrite: bool

    def index_dir(self, split: str) -> str:
        return {
            "train": self.train_index_dir,
            "val": self.val_index_dir,
            "test": self.test_index_dir,
        }[split]


from ehr_state.utils import file_signature, read_text, unlink_if_exists, write_text


def _identifier(value: Any) -> str:
    text = str(safe_read(value)).strip()
    if re.fullmatch(r"[+-]?\d+\.0+", text):
        return text.split(".", 1)[0]
    return text


def _event_start(event: TimelineBlock | None) -> datetime | None:
    return parse_time(event.get("starttime")) if event is not None else None


def _item_time(event: TimelineBlock | None, key: str) -> datetime | None:
    if event is None:
        return None
    items = event.get("items") or []
    if not items:
        return None
    return parse_time(items[0].get(key))


def _first_after(
    trajectory: list[TimelineBlock],
    start_index: int,
    event_type: str,
    admission_id: str | None = None,
) -> TimelineBlock | None:
    for event in trajectory[start_index + 1 :]:
        if event.get("file_name") != event_type:
            continue
        if admission_id is not None and _identifier(event.get("hadm_id")) != admission_id:
            continue
        return event
    return None


def _admission_times(
    trajectory: list[TimelineBlock],
    admission_id: str,
) -> tuple[datetime | None, datetime | None]:
    for event in trajectory:
        if event.get("file_name") != "admissions":
            continue
        if _identifier(event.get("hadm_id")) != admission_id:
            continue
        return _item_time(event, "admittime") or _event_start(event), _item_time(event, "dischtime")
    return None, None


def _days_between(start_time: datetime | None, end_time: datetime | None) -> float | None:
    if start_time is None or end_time is None:
        return None
    elapsed_days = (end_time - start_time).total_seconds() / 86400.0
    return min(max(elapsed_days, 1.0 / 1440.0), 365.0)


def _build_row(source: SourceRecord, trajectory: list[TimelineBlock]) -> TteRow | None:
    source_task = str(source["task"])
    task_spec = tte_task_specs.get(source_task)
    if task_spec is None:
        return None

    task_name, horizon_days = task_spec
    context_begin = int(float(source["context_begin"]))
    context_end = int(float(source["context_end"]))
    anchor_index = int(float(source.get("anchor_event_id", context_begin)))
    if anchor_index < 0 or anchor_index >= len(trajectory):
        return None

    anchor = trajectory[anchor_index]
    admission_id = _identifier(source.get("hadm_id") or anchor.get("hadm_id"))
    admission_time, hospital_discharge_time = _admission_times(trajectory, admission_id)
    patient_items = trajectory[0].get("items") or [{}]
    patient_death_time = parse_time(patient_items[0].get("dod"))
    prediction_time = None
    event_time = None
    censor_time = None
    event_observed = False

    if source_task.startswith("ED_"):
        prediction_time = _item_time(anchor, "outtime")
        icu_event = _first_after(trajectory, anchor_index, "icustays", admission_id)
        next_ed_event = _first_after(trajectory, anchor_index, "edstays")
        if source_task == "ED_Inpatient_Mortality":
            if hospital_discharge_time is None:
                return None
            event_time = patient_death_time
            censor_time = hospital_discharge_time
            event_observed = bool(event_time and event_time <= censor_time)
            horizon_days = _days_between(prediction_time, censor_time)
        elif source_task == "ED_ICU_Tranfer_12hour":
            event_time = _event_start(icu_event)
            event_observed = event_time is not None
            censor_time = (
                prediction_time + timedelta(days=horizon_days)
                if prediction_time is not None and horizon_days is not None
                else None
            )
        elif source_task == "ED_Reattendance_3day":
            event_time = _event_start(next_ed_event)
            event_observed = event_time is not None
            censor_time = (
                prediction_time + timedelta(days=horizon_days)
                if prediction_time is not None and horizon_days is not None
                else None
            )
    elif source_task.startswith("Readmission_"):
        prediction_time = parse_time(source.get("prediction_time")) or hospital_discharge_time
        next_admission = _first_after(trajectory, anchor_index, "admissions")
        event_time = _item_time(next_admission, "admittime") or _event_start(next_admission)
        event_observed = event_time is not None
        censor_time = (
            prediction_time + timedelta(days=horizon_days)
            if prediction_time is not None and horizon_days is not None
            else None
        )
    elif source_task in {"Inpatient_Mortality", "LengthOfStay_3day", "LengthOfStay_7day"}:
        prediction_time = _event_start(trajectory[context_end - 1])
        discharge_time = _item_time(anchor, "dischtime")
        if source_task == "Inpatient_Mortality":
            event_time = patient_death_time
            event_observed = bool(event_time and discharge_time and event_time <= discharge_time)
            censor_time = discharge_time
            horizon_days = _days_between(prediction_time, discharge_time)
        else:
            event_time = discharge_time
            event_observed = event_time is not None
            censor_time = discharge_time
            threshold_time = (
                admission_time + timedelta(days=7) if admission_time is not None else discharge_time
            )
            horizon_days = _days_between(prediction_time, threshold_time)
    elif source_task.startswith("ICU_"):
        prediction_time = _event_start(trajectory[context_end - 1])
        icu_outtime = _item_time(anchor, "outtime")
        next_icu_event = _first_after(trajectory, anchor_index, "icustays", admission_id)
        if source_task.startswith("ICU_Mortality_"):
            event_time = patient_death_time
            event_observed = bool(
                event_time and hospital_discharge_time and event_time <= hospital_discharge_time
            )
            censor_time = hospital_discharge_time
        elif source_task.startswith("ICU_Stay_"):
            event_time = icu_outtime
            event_observed = event_time is not None
            censor_time = icu_outtime
            icu_intime = _item_time(anchor, "intime") or _event_start(anchor)
            threshold_time = (
                icu_intime + timedelta(days=14) if icu_intime is not None else icu_outtime
            )
            horizon_days = _days_between(prediction_time, threshold_time)
        else:
            event_time = _event_start(next_icu_event)
            event_observed = event_time is not None
            censor_time = hospital_discharge_time
            horizon_days = _days_between(prediction_time, hospital_discharge_time)

    if prediction_time is None or horizon_days is None:
        return None
    row = dict(source)
    row["source_binary_task"] = source_task
    row["task"] = task_name
    row["target"] = "tte"
    return add_duration_fields(
        row,
        prediction_time,
        event_time,
        censor_time,
        event_observed,
        horizon_days,
    )


def _initialize_worker(timeline_dir: str) -> None:
    global worker_timeline_dir
    worker_timeline_dir = os.fspath(timeline_dir)


def _process_subject_group(payload: SubjectRecords) -> list[TteRow | None]:
    if worker_timeline_dir is None:
        raise RuntimeError("TTE worker was not initialized")
    subject_id, records = payload
    trajectory = read_patient_timeline(os.path.join(worker_timeline_dir, f"{subject_id}.parquet"))
    return [_build_row(source, trajectory) for _, source in records]


def _load_subject_records(
    config: GenerationConfig,
    split: str,
) -> tuple[list[SubjectRecords], list[str], int]:
    records: list[tuple[str, SourceRecord]] = []
    source_paths = []
    for source_task in tte_task_specs:
        path = os.path.join(config.index_dir(split), f"{source_task}.csv")
        source_paths.append(path)
        records.extend((source_task, source) for source in read_csv_records(str(path)))
    grouped = group_records_by_key(records, lambda record: record[1]["subject_id"])
    return grouped, source_paths, len(records)


def _input_signature(
    config: GenerationConfig,
    source_paths: Sequence[str],
    subject_records: Sequence[SubjectRecords],
) -> dict:
    paths = [*source_paths, *(os.path.join(config.timeline_dir, f"{subject}.parquet") for subject, _ in subject_records)]
    return {"inputs": {str(path): file_signature(path) for path in paths}, "builder": file_signature(__file__)}


def _atomic_write_json(payload: dict[str, Any], path: str) -> None:
    temporary_path = os.fspath(path) + ".tmp"
    try:
        write_text(temporary_path, json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        shutil.copyfile(temporary_path, path)
    finally:
        unlink_if_exists(temporary_path)


def _prepare_split(
    config: GenerationConfig,
    split: str,
    manifest: dict[str, Any],
) -> tuple[str, bool]:
    output_dir = os.path.join(config.output_dir, split)
    parts_dir = os.path.join(config.output_dir, ".tte_parts", split)
    completion_path = os.path.join(output_dir, "tte_complete.json")
    output_paths = [os.path.join(output_dir, f"{task_name}.csv") for task_name, _ in tte_task_specs.values()]

    if config.overwrite:
        shutil.rmtree(parts_dir, ignore_errors=True)
        unlink_if_exists(completion_path)
        for path in output_paths:
            unlink_if_exists(path)
    elif os.path.isfile(completion_path):
        completion = json.loads(read_text(completion_path, encoding="utf-8"))
        if completion.get("run") == manifest and all(os.path.isfile(path) for path in output_paths):
            logger.info("TTE indexes are already complete for %s", split)
            return parts_dir, True
        raise FileExistsError(
            f"Completed TTE outputs do not match the current run for {split}. Use --overwrite."
        )

    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(parts_dir, "manifest.json")
    if os.path.isfile(manifest_path):
        saved_manifest = json.loads(read_text(manifest_path, encoding="utf-8"))
        if saved_manifest != manifest:
            raise ValueError(f"TTE checkpoint settings do not match for {split}. Use --overwrite.")
        logger.info("Resuming %s TTE generation from %s", split, parts_dir)
    else:
        existing = [path for path in output_paths if os.path.exists(path)]
        if existing:
            raise FileExistsError(
                f"TTE outputs already exist for {split}. Use --overwrite to replace them."
            )
        os.makedirs(parts_dir, exist_ok=True)
        _atomic_write_json(manifest, manifest_path)
    return parts_dir, False


def _write_part(rows: Iterable[TteRow | None], path: str) -> None:
    temporary_path = (os.path.splitext(path)[0] + ".tmp")
    try:
        with open(temporary_path, "w", encoding="utf-8") as file:
            for row in rows:
                if row is not None:
                    file.write(json.dumps(row, ensure_ascii=False))
                    file.write("\n")
        shutil.copyfile(temporary_path, path)
    finally:
        unlink_if_exists(temporary_path)


def _generate_parts(
    config: GenerationConfig,
    split: str,
    subject_records: Sequence[SubjectRecords],
    parts_dir: str,
) -> list[str]:
    batches = [
        subject_records[start : start + config.batch_size]
        for start in range(0, len(subject_records), config.batch_size)
    ]
    part_paths = [os.path.join(parts_dir, f"part_{index:06d}.jsonl") for index in range(len(batches))]
    worker_count = min(config.num_workers, max(1, len(subject_records)))

    executor = None
    if worker_count > 1:
        executor = ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_initialize_worker,
            initargs=(str(config.timeline_dir),),
        )
    else:
        _initialize_worker(str(config.timeline_dir))

    try:
        with tqdm(
            total=len(subject_records),
            desc=f"Generating MIMIC-IV {split} TTE indexes",
            unit="patient",
        ) as progress:
            for batch, part_path in zip(batches, part_paths, strict=True):
                if not os.path.isfile(part_path):
                    iterator = (
                        executor.map(
                            _process_subject_group,
                            batch,
                            chunksize=config.worker_chunksize,
                        )
                        if executor is not None
                        else map(_process_subject_group, batch)
                    )
                    _write_part((row for rows in iterator for row in rows), part_path)
                progress.update(len(batch))
    finally:
        if executor is not None:
            executor.shutdown()
    return part_paths


def _read_part(path: str) -> Iterable[TteRow]:
    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path} at line {line_number}")
            yield row


def _output_columns(path: str) -> list[str]:
    with open(path, encoding="utf-8", newline="") as file:
        source_columns = csv.DictReader(file).fieldnames or []
    duration_columns = {
        "source_binary_task",
        "prediction_time",
        "event_time",
        "censor_time",
        "time_to_event",
        "event_observed",
        "horizon_days",
        "time_unit",
    }
    return sorted(set(source_columns) | duration_columns)


def _write_outputs(
    config: GenerationConfig,
    split: str,
    source_paths: Sequence[str],
    part_paths: Sequence[str],
) -> dict[str, int]:
    output_dir = os.path.join(config.output_dir, split)
    task_sources = {
        target_task: source_path
        for source_path, (target_task, _) in zip(source_paths, tte_task_specs.values(), strict=True)
    }
    temporary_paths = {
        task_name: os.path.join(output_dir, f".{task_name}.csv.tmp") for task_name in task_sources
    }
    final_paths = {task_name: os.path.join(output_dir, f"{task_name}.csv") for task_name in task_sources}
    files: dict[str, Any] = {}
    writers: dict[str, csv.DictWriter] = {}
    sample_counts = dict.fromkeys(task_sources, 0)
    emitted: set[tuple[Any, ...]] = set()

    try:
        for task_name, source_path in task_sources.items():
            file = open(temporary_paths[task_name], "w", encoding="utf-8", newline="")
            writer = csv.DictWriter(
                file,
                fieldnames=_output_columns(source_path),
                extrasaction="ignore",
            )
            writer.writeheader()
            files[task_name] = file
            writers[task_name] = writer

        for part_path in tqdm(
            part_paths, desc=f"Writing MIMIC-IV {split} TTE indexes", unit="part"
        ):
            for row in _read_part(part_path):
                task_name = str(row["task"])
                key = (
                    row.get("subject_id"),
                    row.get("hadm_id"),
                    task_name,
                    row.get("prediction_time"),
                    row.get("horizon_days"),
                )
                if key in emitted:
                    continue
                emitted.add(key)
                writers[task_name].writerow(row)
                sample_counts[task_name] += 1
    except Exception:
        for file in files.values():
            file.close()
        for path in temporary_paths.values():
            unlink_if_exists(path)
        raise
    else:
        for file in files.values():
            file.close()
        for task_name in task_sources:
            shutil.copyfile(temporary_paths[task_name], final_paths[task_name])
            os.unlink(temporary_paths[task_name])
    return sample_counts


def _build_split(config: GenerationConfig, split: str) -> dict[str, int]:
    subject_records, source_paths, source_record_count = _load_subject_records(config, split)
    signature = _input_signature(config, source_paths, subject_records)
    manifest = {
        "timeline_dir": os.path.realpath(config.timeline_dir),
        "index_dir": os.path.realpath(config.index_dir(split)),
        "output_dir": os.path.realpath(os.path.join(config.output_dir, split)),
        "split": split,
        "source_tasks": list(tte_task_specs),
        "subject_count": len(subject_records),
        "source_record_count": source_record_count,
        "batch_size": config.batch_size,
        "input_signature": signature,
    }
    parts_dir, already_complete = _prepare_split(config, split, manifest)
    completion_path = os.path.join(config.output_dir, split, "tte_complete.json")
    if already_complete:
        completion = json.loads(read_text(completion_path, encoding="utf-8"))
        return {name: int(count) for name, count in completion["sample_counts"].items()}

    part_paths = _generate_parts(config, split, subject_records, parts_dir)
    sample_counts = _write_outputs(config, split, source_paths, part_paths)
    _atomic_write_json(
        {"run": manifest, "sample_counts": sample_counts},
        completion_path,
    )
    shutil.rmtree(parts_dir)
    return sample_counts


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MIMIC-IV time-to-event indexes from binary-task samples."
    )
    parser.add_argument("--timeline-dir", required=True)
    parser.add_argument("--train-index-dir", required=True)
    parser.add_argument("--val-index-dir", required=True)
    parser.add_argument("--test-index-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--splits", nargs="+", choices=valid_splits, default=valid_splits)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--worker-chunksize", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _config_from_args(args: argparse.Namespace) -> GenerationConfig:
    if args.num_workers < 1:
        raise ValueError("--num-workers must be at least 1")
    if args.worker_chunksize < 1:
        raise ValueError("--worker-chunksize must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if not os.path.isdir(args.timeline_dir):
        raise FileNotFoundError(f"Timeline directory not found: {args.timeline_dir}")
    splits = tuple(dict.fromkeys(args.splits))
    return GenerationConfig(
        timeline_dir=args.timeline_dir,
        train_index_dir=args.train_index_dir,
        val_index_dir=args.val_index_dir,
        test_index_dir=args.test_index_dir,
        output_dir=args.output_dir,
        splits=splits,
        num_workers=args.num_workers,
        worker_chunksize=args.worker_chunksize,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = _config_from_args(parse_args(argv))
    for split in config.splits:
        sample_counts = _build_split(config, split)
        logger.info(
            "%s TTE indexes complete: %s",
            split,
            ", ".join(f"{task}={count}" for task, count in sample_counts.items()),
        )
    logger.info("TTE indexes written to %s", config.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
