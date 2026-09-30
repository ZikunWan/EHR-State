"""Generate task sample indexes from grouped MIMIC-IV patient Timelines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm.auto import tqdm

from ehr_state.datasets.mimic_iv.event_mapping import safe_read
from ehr_state.datasets.mimic_iv.task_info import get_task_info
from ehr_state.preprocessing.mimic_iv.merge_patient_events import TIMELINE_FILES

logger = logging.getLogger(__name__)

type TimelineBlock = dict[str, Any]
type SampleInfo = dict[str, Any]
type TaskMetadata = dict[str, dict[str, Any]]
type EventTasks = dict[str, list[str]]


@dataclass(frozen=True)
class GenerationConfig:
    """Resolved settings for one sample-index generation run."""

    timeline_dir: Path
    output_dir: Path
    patient_ids_path: Path | None
    task_names: tuple[str, ...]
    num_workers: int
    batch_size: int
    overwrite: bool


@dataclass(frozen=True)
class RuntimeContext:
    """Read-only task routing shared by workers."""

    event_tasks: EventTasks


@dataclass(frozen=True)
class PatientSource:
    subject_id: str
    path: Path


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    return None if not text or text.lower() in {"nan", "none"} else text


def _identifier(value: Any) -> str:
    text = _clean_text(value)
    if text is None:
        return ""
    if re.fullmatch(r"[+-]?\d+\.0+", text):
        return text.split(".", 1)[0]
    return text


def _parse_time(value: Any) -> datetime | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())

    text = _clean_text(value)
    if text is None:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError as error:
        raise ValueError(f"Unsupported Timeline timestamp: {text!r}") from error


def _hours_between(start_time: Any, end_time: Any) -> float:
    start = _parse_time(start_time)
    end = _parse_time(end_time)
    if start is None or end is None:
        return math.inf
    return (end - start).total_seconds() / 3600


def _is_before(first_time: Any, second_time: Any) -> bool:
    first = _parse_time(first_time)
    second = _parse_time(second_time)
    if first is None or second is None:
        raise ValueError("Cannot compare missing Timeline timestamps")
    return first < second


def _read_timeline(path: Path) -> list[TimelineBlock]:
    if not path.is_file():
        raise FileNotFoundError(f"Patient Timeline not found: {path}")

    frame = pd.read_parquet(path)
    required_columns = {"file_name", "starttime", "endtime", "hadm_id", "items"}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Patient Timeline is missing columns: {missing_columns}")

    timeline = frame.to_dict(orient="records")
    for block_index, block in enumerate(timeline):
        items = block["items"]
        if isinstance(items, str):
            try:
                items = json.loads(items)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid items JSON in {path} at block {block_index}") from error
        if not isinstance(items, list):
            raise ValueError(f"Timeline items must be a list in {path} at block {block_index}")
        block["items"] = items
        block["hadm_id"] = _identifier(block.get("hadm_id"))
    return timeline


def _subject_id(timeline: list[TimelineBlock], fallback: str) -> str:
    for block in timeline:
        if block.get("file_name") != "patients":
            continue
        for item in block["items"]:
            subject_id = _identifier(item.get("subject_id"))
            if subject_id:
                return subject_id
    return fallback


def _following_context_end(
    anchor_index: int,
    timeline: list[TimelineBlock],
    *,
    context_hours: int = 24,
) -> int | None:
    anchor = timeline[anchor_index]
    admission_id = _identifier(anchor.get("hadm_id"))
    anchor_time = anchor.get("starttime")
    context_end = None
    for event_index in range(anchor_index + 1, len(timeline)):
        event = timeline[event_index]
        if (
            _hours_between(anchor_time, event.get("starttime")) < context_hours
            and _identifier(event.get("hadm_id")) == admission_id
        ):
            context_end = event_index
    return context_end


def _base_sample(
    subject_id: str,
    timeline: list[TimelineBlock],
    anchor_index: int,
    task_name: str,
    context_begin: int,
    context_end: int,
    target: Any,
) -> SampleInfo:
    anchor = timeline[anchor_index]
    return {
        "subject_id": subject_id,
        "hadm_id": _identifier(anchor.get("hadm_id")),
        "task": task_name,
        "event": str(anchor["file_name"]),
        "context_begin": context_begin,
        "context_end": context_end,
        "target": target,
    }


def _ed_risk_samples(
    task_names: set[str],
    subject_id: str,
    anchor_index: int,
    timeline: list[TimelineBlock],
) -> list[SampleInfo]:
    anchor = timeline[anchor_index]
    admission_id = _identifier(anchor.get("hadm_id"))
    ed_outtime = anchor["items"][0].get("outtime")

    context_end = None
    admission_event = None
    icu_event = None
    next_ed_event = None
    same_admission_last_time = None
    for event_index in range(anchor_index + 1, len(timeline)):
        event = timeline[event_index]
        event_type = event.get("file_name")
        event_admission_id = _identifier(event.get("hadm_id"))
        if (
            event_type == "admissions"
            and event_admission_id == admission_id
            and admission_event is None
        ):
            admission_event = event
        if event_type == "icustays" and event_admission_id == admission_id and icu_event is None:
            icu_event = event
        if event_type == "edstays" and next_ed_event is None:
            next_ed_event = event

        event_time = event.get("starttime")
        if event_time is not None and _is_before(event_time, ed_outtime):
            context_end = event_index
        if event_admission_id == admission_id and event_time is not None:
            same_admission_last_time = event_time

    if context_end is None:
        return []

    patient_death_time = safe_read(timeline[0]["items"][0].get("dod"))
    targets = {
        "ED_Hospitalization": "yes" if admission_event is not None else "no",
        "ED_Inpatient_Mortality": (
            "yes"
            if patient_death_time
            and same_admission_last_time
            and not _is_before(same_admission_last_time, patient_death_time)
            else "no"
        ),
        "ED_ICU_Tranfer_12hour": (
            "yes"
            if icu_event is not None and _hours_between(ed_outtime, icu_event.get("starttime")) < 12
            else "no"
        ),
        "ED_Reattendance_3day": (
            "yes"
            if next_ed_event is not None
            and _hours_between(ed_outtime, next_ed_event.get("starttime")) < 72
            else "no"
        ),
    }
    targets["ED_Critical_Outcomes"] = (
        "yes"
        if targets["ED_ICU_Tranfer_12hour"] == "yes" or targets["ED_Inpatient_Mortality"] == "yes"
        else "no"
    )
    return [
        _base_sample(
            subject_id,
            timeline,
            anchor_index,
            task_name,
            anchor_index,
            context_end + 1,
            target,
        )
        for task_name, target in targets.items()
        if task_name in task_names
    ]


def _admission_risk_samples(
    task_names: set[str],
    subject_id: str,
    anchor_index: int,
    timeline: list[TimelineBlock],
) -> list[SampleInfo]:
    anchor = timeline[anchor_index]
    admission_time = anchor["items"][0].get("admittime")
    discharge_time = anchor["items"][0].get("dischtime")
    samples = _readmission_samples(
        task_names,
        subject_id,
        anchor_index,
        timeline,
        discharge_time,
    )

    admission_tasks = task_names & {
        "Inpatient_Mortality",
        "LengthOfStay_3day",
        "LengthOfStay_7day",
    }
    if not admission_tasks:
        return samples

    context_end = _following_context_end(anchor_index, timeline)
    if context_end is None:
        return samples

    targets: dict[str, str] = {}
    if _is_before(timeline[context_end].get("starttime"), discharge_time):
        targets["LengthOfStay_3day"] = (
            "yes" if _hours_between(admission_time, discharge_time) > 72 else "no"
        )
        targets["LengthOfStay_7day"] = (
            "yes" if _hours_between(admission_time, discharge_time) > 168 else "no"
        )

    patient_death_time = safe_read(timeline[0]["items"][0].get("dod"))
    targets["Inpatient_Mortality"] = (
        "yes" if patient_death_time and not _is_before(discharge_time, patient_death_time) else "no"
    )
    samples.extend(
        _base_sample(
            subject_id,
            timeline,
            anchor_index,
            task_name,
            anchor_index,
            context_end + 1,
            target,
        )
        for task_name, target in targets.items()
        if task_name in admission_tasks
    )
    return samples


def _readmission_samples(
    task_names: set[str],
    subject_id: str,
    admission_index: int,
    timeline: list[TimelineBlock],
    discharge_time: Any,
) -> list[SampleInfo]:
    selected_tasks = task_names & {"Readmission_30day", "Readmission_60day"}
    parsed_discharge_time = _parse_time(discharge_time)
    if not selected_tasks or parsed_discharge_time is None:
        return []

    admission_id = _identifier(timeline[admission_index].get("hadm_id"))
    context_end = admission_index
    for event_index in range(admission_index, len(timeline)):
        event_time = _parse_time(timeline[event_index].get("starttime"))
        if event_time is None:
            continue
        if event_time > parsed_discharge_time:
            break
        context_end = event_index

    context_begin = None
    for event_index in range(admission_index, context_end + 1):
        event = timeline[event_index]
        event_time = _parse_time(event.get("endtime") or event.get("starttime"))
        if event_time is None or _identifier(event.get("hadm_id")) != admission_id:
            continue
        hours_before_discharge = _hours_between(event_time, parsed_discharge_time)
        if 0 <= hours_before_discharge < 24:
            context_begin = event_index
            break
    if context_begin is None:
        return []

    next_admission = next(
        (
            event
            for event in timeline[admission_index + 1 :]
            if event.get("file_name") == "admissions"
            and _identifier(event.get("hadm_id")) != admission_id
            and _hours_between(parsed_discharge_time, event.get("starttime")) >= 0
        ),
        None,
    )
    readmission_gap = (
        _hours_between(parsed_discharge_time, next_admission.get("starttime"))
        if next_admission is not None
        else math.inf
    )

    samples = []
    for days in (30, 60):
        task_name = f"Readmission_{days}day"
        if task_name not in selected_tasks:
            continue
        sample = _base_sample(
            subject_id,
            timeline,
            admission_index,
            task_name,
            context_begin,
            context_end + 1,
            "yes" if readmission_gap < days * 24 else "no",
        )
        sample["prediction_time"] = str(discharge_time)
        sample["anchor_event_id"] = admission_index
        samples.append(sample)
    return samples


def _icu_risk_samples(
    task_names: set[str],
    subject_id: str,
    anchor_index: int,
    timeline: list[TimelineBlock],
) -> list[SampleInfo]:
    anchor = timeline[anchor_index]
    admission_id = _identifier(anchor.get("hadm_id"))
    icu_intime = anchor["items"][0].get("intime")
    icu_outtime = anchor["items"][0].get("outtime")

    context_end = None
    next_icu_event = None
    for event_index in range(anchor_index + 1, len(timeline)):
        event = timeline[event_index]
        if (
            event.get("file_name") == "icustays"
            and _identifier(event.get("hadm_id")) == admission_id
            and next_icu_event is None
        ):
            next_icu_event = event
        if (
            _hours_between(icu_intime, event.get("starttime")) < 24
            and _identifier(event.get("hadm_id")) == admission_id
        ):
            context_end = event_index

    if context_end is None:
        return []

    context_end_time = timeline[context_end].get("starttime")
    patient_death_time = safe_read(timeline[0]["items"][0].get("dod"))
    targets = {
        f"ICU_Mortality_{days}day": (
            "yes"
            if patient_death_time
            and _hours_between(context_end_time, patient_death_time) < days * 24
            else "no"
        )
        for days in (1, 2, 3, 7, 14)
    }
    targets.update(
        {
            "ICU_Stay_7day": "yes" if _hours_between(icu_intime, icu_outtime) >= 168 else "no",
            "ICU_Stay_14day": ("yes" if _hours_between(icu_intime, icu_outtime) >= 336 else "no"),
            "ICU_Readmission": "yes" if next_icu_event is not None else "no",
        }
    )
    return [
        _base_sample(
            subject_id,
            timeline,
            anchor_index,
            task_name,
            anchor_index,
            context_end + 1,
            target,
        )
        for task_name, target in targets.items()
        if task_name in task_names
    ]


def _risk_samples(
    task_names: list[str],
    subject_id: str,
    anchor_index: int,
    timeline: list[TimelineBlock],
) -> list[SampleInfo]:
    if not task_names:
        return []

    selected_tasks = set(task_names)
    event_type = timeline[anchor_index]["file_name"]
    if event_type == "edstays":
        return _ed_risk_samples(selected_tasks, subject_id, anchor_index, timeline)
    if event_type == "admissions":
        return _admission_risk_samples(selected_tasks, subject_id, anchor_index, timeline)
    if event_type == "icustays":
        return _icu_risk_samples(selected_tasks, subject_id, anchor_index, timeline)
    raise ValueError(f"Unsupported risk-prediction anchor event: {event_type!r}")


def _build_event_tasks(task_names: Sequence[str], task_metadata: TaskMetadata) -> EventTasks:
    unknown_tasks = sorted(set(task_names) - set(task_metadata))
    if unknown_tasks:
        raise ValueError(f"Unknown MIMIC-IV tasks: {unknown_tasks}")

    event_tasks: EventTasks = {}
    timeline_event_types = sorted(set().union(*TIMELINE_FILES.values()))
    for task_name in task_names:
        metadata = task_metadata[task_name]
        task_type = metadata["task_type"]
        if task_type != "binary_classification":
            raise ValueError(
                f"Task {task_name!r} has unsupported task_type={task_type!r}; "
                "this command only builds binary classification sample indexes"
            )
        event_type = metadata.get("event")
        if event_type is None:
            raise ValueError(f"Task {task_name!r} does not define an anchor event")
        if event_type not in timeline_event_types:
            logger.warning(
                "Task %s expects %s blocks, which are not in the current Timeline registry",
                task_name,
                event_type,
            )
        event_tasks.setdefault(event_type, []).append(task_name)
    return event_tasks


def _build_runtime(config: GenerationConfig) -> RuntimeContext:
    task_metadata = get_task_info()
    event_tasks = _build_event_tasks(config.task_names, task_metadata)
    return RuntimeContext(event_tasks=event_tasks)


def _patient_samples(source: PatientSource, context: RuntimeContext) -> list[SampleInfo]:
    try:
        timeline = _read_timeline(source.path)
        subject_id = _subject_id(timeline, source.subject_id)
        samples = []
        admission_indices: list[int] = []
        for anchor_index, block in enumerate(timeline):
            event_type = str(block["file_name"])
            if event_type == "admissions":
                admission_indices.append(anchor_index)

            task_names = context.event_tasks.get(event_type)
            if task_names is None:
                continue

            event_samples = _risk_samples(
                task_names,
                subject_id,
                anchor_index,
                timeline,
            )

            for sample in event_samples:
                if admission_indices and sample["hadm_id"] == _identifier(
                    timeline[admission_indices[-1]].get("hadm_id")
                ):
                    sample["admissions_id"] = admission_indices[-1]
                samples.append(sample)
        return samples
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"Failed to generate sample information from {source.path}") from error


def _load_patient_sources(config: GenerationConfig) -> list[PatientSource]:
    if not config.timeline_dir.is_dir():
        raise FileNotFoundError(f"Patient Timeline directory not found: {config.timeline_dir}")

    if config.patient_ids_path is None:
        paths = sorted(config.timeline_dir.glob("*.parquet"))
        sources = [PatientSource(path.stem, path) for path in paths]
    else:
        if not config.patient_ids_path.is_file():
            raise FileNotFoundError(f"Patient ID file not found: {config.patient_ids_path}")
        frame = pd.read_csv(config.patient_ids_path, dtype={"subject_id": str})
        if "subject_id" not in frame.columns:
            raise ValueError(
                f"Patient ID file is missing the subject_id column: {config.patient_ids_path}"
            )
        patient_ids = sorted(set(frame["subject_id"].dropna().astype(str)))
        sources = [
            PatientSource(subject_id, config.timeline_dir / f"{subject_id}.parquet")
            for subject_id in patient_ids
        ]
        missing_paths = [source.path for source in sources if not source.path.is_file()]
        if missing_paths:
            preview = ", ".join(str(path) for path in missing_paths[:5])
            raise FileNotFoundError(
                f"Missing {len(missing_paths)} requested patient Timelines; first paths: {preview}"
            )

    if not sources:
        raise FileNotFoundError(f"No patient Timeline Parquet files found in {config.timeline_dir}")
    return sources


def _update_file_signature(digest: Any, path: Path, root: Path) -> None:
    stat = path.stat()
    digest.update(str(path.relative_to(root)).encode())
    digest.update(f":{stat.st_size}:{stat.st_mtime_ns}\n".encode())


def _input_signature(config: GenerationConfig, sources: Sequence[PatientSource]) -> str:
    digest = hashlib.sha256()
    for source in sources:
        _update_file_signature(digest, source.path, config.timeline_dir)
    digest.update(Path(__file__).read_bytes())
    digest.update(json.dumps(config.task_names).encode())
    return digest.hexdigest()


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    try:
        temporary_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        shutil.copyfile(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON file: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _manifest(config: GenerationConfig, patient_count: int, signature: str) -> dict[str, Any]:
    return {
        "timeline_dir": str(config.timeline_dir.resolve()),
        "patient_ids_path": (
            str(config.patient_ids_path.resolve()) if config.patient_ids_path else None
        ),
        "task_names": list(config.task_names),
        "patient_count": patient_count,
        "batch_size": config.batch_size,
        "input_signature": signature,
    }


def _prepare_run(
    config: GenerationConfig,
    manifest: dict[str, Any],
) -> tuple[Path, bool]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = config.output_dir / ".sample_info_parts"
    parts_manifest_path = parts_dir / "manifest.json"
    completion_path = config.output_dir / "sample_info_complete.json"
    output_paths = [config.output_dir / f"{task_name}.csv" for task_name in config.task_names]

    if config.overwrite:
        shutil.rmtree(parts_dir, ignore_errors=True)
        completion_path.unlink(missing_ok=True)
        for path in output_paths:
            path.unlink(missing_ok=True)
    elif completion_path.is_file():
        completion = _read_json(completion_path)
        if completion.get("run") == manifest and all(path.is_file() for path in output_paths):
            logger.info("Sample information is already complete in %s", config.output_dir)
            return parts_dir, True
        raise FileExistsError(
            f"Output directory contains a different completed run: {config.output_dir}. "
            "Use --overwrite to replace it."
        )

    if parts_manifest_path.is_file():
        if _read_json(parts_manifest_path) != manifest:
            raise ValueError(
                f"Checkpoint settings do not match the current run: {parts_dir}. "
                "Use --overwrite to start again."
            )
        logger.info("Resuming sample generation from %s", parts_dir)
        return parts_dir, False

    if any(path.exists() for path in output_paths):
        raise FileExistsError(
            f"Sample-information outputs already exist in {config.output_dir}. "
            "Use --overwrite to replace them."
        )

    parts_dir.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(manifest, parts_manifest_path)
    return parts_dir, False


def _write_part(samples: Iterable[SampleInfo], path: Path) -> None:
    temporary_path = path.with_suffix(".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            for sample in samples:
                file.write(json.dumps(sample, ensure_ascii=False))
                file.write("\n")
        shutil.copyfile(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _generate_parts(
    config: GenerationConfig,
    sources: Sequence[PatientSource],
    context: RuntimeContext,
    parts_dir: Path,
) -> list[Path]:
    batches = [
        sources[start : start + config.batch_size]
        for start in range(0, len(sources), config.batch_size)
    ]
    part_paths = [
        parts_dir / f"part_{batch_index:06d}.jsonl" for batch_index in range(len(batches))
    ]

    with (
        ThreadPoolExecutor(max_workers=config.num_workers) as executor,
        tqdm(total=len(sources), desc="Generating sample information", unit="patient") as progress,
    ):
        for batch, part_path in zip(batches, part_paths, strict=True):
            if not part_path.is_file():
                batch_results = executor.map(
                    lambda source: _patient_samples(source, context),
                    batch,
                )
                _write_part(
                    (sample for patient_samples in batch_results for sample in patient_samples),
                    part_path,
                )
            progress.update(len(batch))
    return part_paths


def _read_part(path: Path) -> Iterable[SampleInfo]:
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            if not isinstance(sample, dict):
                raise ValueError(f"Expected a JSON object in {path} at line {line_number}")
            yield sample


def _target_values(target: Any) -> list[str]:
    values = target if isinstance(target, list) else [target]
    return [str(value) for value in values]


def _sample_weight(sample: SampleInfo, target_counts: dict[str, Counter[str]]) -> float:
    values = _target_values(sample["target"])
    average_frequency = sum(target_counts[str(sample["task"])][value] for value in values) / len(
        values
    )
    return 1.0 / average_frequency


def _serialized_target(target: Any) -> str | int:
    if isinstance(target, str):
        normalized = target.strip().strip('"').strip("'").lower()
        if normalized == "yes":
            return 1
        if normalized == "no":
            return 0
        return target
    if isinstance(target, list):
        return json.dumps(target, ensure_ascii=False)
    return str(target)


def _inspect_parts(
    part_paths: Sequence[Path],
) -> tuple[dict[str, Counter[str]], dict[str, set[str]], Counter[str]]:
    target_counts: dict[str, Counter[str]] = defaultdict(Counter)
    task_columns: dict[str, set[str]] = defaultdict(set)
    sample_counts: Counter[str] = Counter()
    for part_path in tqdm(part_paths, desc="Inspecting generated samples", unit="part"):
        for sample in _read_part(part_path):
            task_name = str(sample["task"])
            target_counts[task_name].update(_target_values(sample["target"]))
            task_columns[task_name].update(sample)
            sample_counts[task_name] += 1
    return target_counts, task_columns, sample_counts


def _ordered_columns(columns: set[str]) -> list[str]:
    preferred = [
        "subject_id",
        "hadm_id",
        "task",
        "event",
        "context_begin",
        "context_end",
        "target",
        "target_weight",
    ]
    return [*preferred, *sorted(columns - set(preferred))]


def _write_task_outputs(
    config: GenerationConfig,
    part_paths: Sequence[Path],
    target_counts: dict[str, Counter[str]],
    task_columns: dict[str, set[str]],
) -> None:
    temporary_paths = {
        task_name: config.output_dir / f".{task_name}.csv.tmp" for task_name in config.task_names
    }
    final_paths = {
        task_name: config.output_dir / f"{task_name}.csv" for task_name in config.task_names
    }
    files: dict[str, Any] = {}
    writers: dict[str, csv.DictWriter] = {}
    try:
        for task_name in config.task_names:
            columns = _ordered_columns(task_columns.get(task_name, set()))
            file = temporary_paths[task_name].open("w", encoding="utf-8", newline="")
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            files[task_name] = file
            writers[task_name] = writer

        for part_path in tqdm(part_paths, desc="Writing task indexes", unit="part"):
            for sample in _read_part(part_path):
                task_name = str(sample["task"])
                if task_name not in writers:
                    continue
                output = dict(sample)
                output["target_weight"] = _sample_weight(sample, target_counts)
                output["target"] = _serialized_target(sample["target"])
                writers[task_name].writerow(output)
    except Exception:
        for file in files.values():
            file.close()
        for path in temporary_paths.values():
            path.unlink(missing_ok=True)
        raise
    else:
        for file in files.values():
            file.close()
        for task_name in config.task_names:
            shutil.copyfile(temporary_paths[task_name], final_paths[task_name])
            temporary_paths[task_name].unlink()


def generate_sample_info(config: GenerationConfig) -> Counter[str]:
    """Generate resumable per-task CSV indexes from grouped Timeline block positions."""
    sources = _load_patient_sources(config)
    context = _build_runtime(config)
    signature = _input_signature(config, sources)
    manifest = _manifest(config, len(sources), signature)
    parts_dir, already_complete = _prepare_run(config, manifest)
    if already_complete:
        completion = _read_json(config.output_dir / "sample_info_complete.json")
        return Counter(completion.get("sample_counts", {}))

    part_paths = _generate_parts(config, sources, context, parts_dir)
    target_counts, task_columns, sample_counts = _inspect_parts(part_paths)
    _write_task_outputs(config, part_paths, target_counts, task_columns)

    completion = {"run": manifest, "sample_counts": dict(sample_counts)}
    _atomic_write_json(completion, config.output_dir / "sample_info_complete.json")
    shutil.rmtree(parts_dir)
    return sample_counts


def _parse_task_names(value: str) -> tuple[str, ...]:
    task_names = tuple(dict.fromkeys(name.strip() for name in value.split(",") if name.strip()))
    if not task_names:
        raise argparse.ArgumentTypeError("Provide at least one task name")
    return task_names


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MIMIC-IV task indexes from grouped patient Timelines."
    )
    parser.add_argument(
        "--timeline-dir",
        type=Path,
        required=True,
        help="Directory containing one grouped Timeline Parquet file per patient.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for per-task sample-information CSV files.",
    )
    parser.add_argument(
        "--patient-ids-path",
        type=Path,
        help="Optional CSV containing the subject_id patients to process.",
    )
    parser.add_argument("--tasks", type=_parse_task_names, required=True)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _config_from_args(args: argparse.Namespace) -> GenerationConfig:
    if args.num_workers < 1:
        raise ValueError("--num-workers must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    return GenerationConfig(
        timeline_dir=args.timeline_dir,
        output_dir=args.output_dir,
        patient_ids_path=args.patient_ids_path,
        task_names=args.tasks,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )


def main(argv: Sequence[str] | None = None) -> int:
    config = _config_from_args(parse_args(argv))
    sample_counts = generate_sample_info(config)
    for task_name in config.task_names:
        logger.info("%s: %d samples", task_name, sample_counts[task_name])
    logger.info("Sample-information files written to %s", config.output_dir)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
