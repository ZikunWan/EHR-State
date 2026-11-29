from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.mimic_iv.event_context import age_at_time, event_context
from ehr_state.datasets.mimic_iv.event_mapping import MIMICIVStringConvertor
from ehr_state.datasets.mimic_iv.task_info import get_task_info

type TimelineBlock = dict[str, Any]
type TimelineRow = dict[str, Any]
type SampleInfo = dict[str, Any]
type DatasetSample = dict[str, Any]


def read_patient_timeline(path: str | os.PathLike[str]) -> list[TimelineBlock]:
    """Read one patient Timeline and decode its grouped raw event items."""
    timeline_path = os.fspath(path)
    frame = pd.read_parquet(timeline_path)
    required_columns = {"file_name", "starttime", "endtime", "hadm_id", "items"}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Patient Timeline is missing columns: {missing_columns}")

    blocks = frame.to_dict(orient="records")
    for block_index, block in enumerate(blocks):
        items = block["items"]
        if isinstance(items, str):
            try:
                items = json.loads(items)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid items JSON in {timeline_path} at block {block_index}"
                ) from error
        if not isinstance(items, list):
            raise ValueError(
                f"Timeline items must be a list in {timeline_path} at block {block_index}"
            )
        block["items"] = items
    return blocks


def _nonempty_text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    return text


def timeline_block_ranges(value: str, block_count: int) -> list[tuple[int, int]]:
    """Read the sorted, half-open block ranges emitted by sample generation."""
    ranges = json.loads(value)
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("Expected at least one Timeline block range")
    previous_end = 0
    for left, right in ranges:
        if type(left) is not int or type(right) is not int:
            raise ValueError("Timeline block bounds must be integers")
        if not previous_end <= left < right <= block_count:
            raise ValueError("Timeline block ranges overlap or exceed the patient Timeline")
        previous_end = right
    return [(left, right) for left, right in ranges]


def event_available_time(occurrence: datetime, item: dict[str, Any]) -> datetime:
    """Use the later of occurrence and the recorded storage time when available."""
    stored = _nonempty_text(item.get("storetime"))
    if stored is None or stored.lower() in {"null", "nat"}:
        return occurrence
    return max(occurrence, datetime.fromisoformat(stored))


def _first_nonempty(item: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = _nonempty_text(item.get(key))
        if value is not None:
            return value
    return None


def _split_item_and_unit(item_name: str) -> tuple[str, str]:
    match = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", item_name.strip())
    if match is None:
        return item_name.strip(), ""
    return match.group(1).strip(), match.group(2).strip()


def _parse_blood_pressure(value: str) -> tuple[str, str] | None:
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", value.strip())
    if match is None:
        return None
    return match.group(1), match.group(2)


def _add_omr_rows(
    rows: list[TimelineRow],
    timestamp: Any,
    event_type: str,
    item: dict[str, Any],
) -> None:
    """Split OMR blood pressure while retaining posture and timed-standing context."""
    item_name = _first_nonempty(item, ("result_name",))
    value = _first_nonempty(item, ("result_value", "value"))
    if item_name is None or value is None:
        return

    description, unit = _split_item_and_unit(item_name)
    if description.lower() in {
        "blood pressure",
        "blood pressure lying",
        "blood pressure sitting",
        "blood pressure standing",
    }:
        blood_pressure = _parse_blood_pressure(value)
        if blood_pressure is not None:
            systolic, diastolic = blood_pressure
            # Parentheses may describe standing duration rather than a physical unit.
            pressure_name = item_name if unit and unit.lower() != "mmhg" else description
            rows.extend(
                [
                    {
                        "Time": timestamp,
                        "Item": f"Systolic {pressure_name}",
                        "Value": systolic,
                        "Unit": "mmHg",
                        "source_event_type": event_type,
                    },
                    {
                        "Time": timestamp,
                        "Item": f"Diastolic {pressure_name}",
                        "Value": diastolic,
                        "Unit": "mmHg",
                        "source_event_type": event_type,
                    },
                ]
            )
            return

    rows.append(
        {
            "Time": timestamp,
            "Item": description,
            "Value": value,
            "Unit": unit,
            "source_event_type": event_type,
        }
    )


def _is_emar_administration(value: Any) -> bool:
    """Apply the selected 28-status eMAR whitelist, excluding missing statuses."""
    status = _nonempty_text(value)
    if status is None:
        return False
    status = " ".join(status.casefold().split())
    return status in {
        "administered",
        "administered in other location",
        "delayed administered",
        "partial administered",
        "administered bolus from iv drip",
        "started",
        "started in other location",
        "delayed started",
        "restarted",
        "restarted in other location",
        "delayed restarted",
        "applied",
        "applied in other location",
        "delayed applied",
        "removed existing / applied new",
        "removed existing / applied new in other location",
        "flushed",
        "flushed in other location",
        "delayed flushed",
        "confirmed",
        "delayed confirmed",
        "confirmed in other location",
        "infusion reconciliation",
        "infusion reconciliation in other location",
        "in other location",
        "documented in o.r. holding",
        "tpn rate not changed",
        "partial",
    }


def build_timeline_rows(
    block: TimelineBlock,
    converter: MIMICIVStringConvertor,
    itemid_representation: str = "description",
) -> list[TimelineRow]:
    """Convert one grouped raw Timeline block into model-input rows."""
    event_type = str(block["file_name"])
    items = block.get("items")
    if not isinstance(items, list):
        raise ValueError(f"Timeline block {event_type!r} has non-list items")

    mapped_items = converter.map_event_items(event_type, items)
    rows: list[TimelineRow] = []

    def add_row(item_name: Any, value: Any = "", unit: Any = "") -> None:
        description = _nonempty_text(item_name)
        if description is None or value is None:
            return
        value_text = "" if value == "" else _nonempty_text(value)
        if value_text is None and value != "":
            return
        rows.append(
            {
                "Time": timestamp,
                "Item": description,
                "Value": value_text or "",
                "Unit": _nonempty_text(unit) or "",
                "source_event_type": event_type,
            }
        )

    for item in mapped_items:
        timestamp, _ = event_context(event_type, item)
        if event_type in {"labevents", "chartevents", "outputevents"}:
            add_row(
                _first_nonempty(item, ("item_name",)),
                _first_nonempty(item, ("valuenum", "value")),
                _first_nonempty(item, ("valueuom",)),
            )
        elif event_type == "inputevents":
            item_name = _first_nonempty(item, ("item_name",))
            amount = _first_nonempty(item, ("amount",))
            rate = _first_nonempty(item, ("rate",))
            if item_name and amount:
                add_row(f"{item_name}_Amount", amount, item.get("amountuom"))
            elif item_name and rate:
                add_row(f"{item_name}_Rate", rate, item.get("rateuom"))
            add_row("Patient Weight", _first_nonempty(item, ("patientweight",)), "kg")
        elif event_type == "microbiologyevents":
            description = " ".join(
                [
                    _first_nonempty(item, ("spec_type_desc",)) or "Unknown",
                    _first_nonempty(item, ("test_name",)) or "Unknown",
                    _first_nonempty(item, ("org_name",)) or "Unknown",
                    _first_nonempty(item, ("ab_name",)) or "Unknown",
                ]
            )
            add_row(
                description,
                _first_nonempty(item, ("dilution_value", "interpretation")),
            )
        elif event_type == "admissions":
            add_row("Race", _first_nonempty(item, ("race",)))
        elif event_type == "omr":
            _add_omr_rows(rows, timestamp, event_type, item)
        elif event_type == "emar":
            if _is_emar_administration(item.get("event_txt")):
                add_row(item.get("medication"))
        elif event_type in {"triage", "vitalsign"}:
            units = {
                "temperature": "F",
                "heartrate": "bpm",
                "resprate": "breaths/min",
                "o2sat": "%",
                "sbp": "mmHg",
                "dbp": "mmHg",
                "pain": "score",
                "acuity": "level",
                "rhythm": "",
            }
            for key, unit in units.items():
                add_row(key.capitalize(), _first_nonempty(item, (key,)), unit)
        elif event_type == "procedureevents":
            add_row("Patient Weight", _first_nonempty(item, ("patientweight",)), "kg")
            add_row(item.get("item_name"), item.get("value"), item.get("valueuom"))
        elif event_type == "transfers":
            add_row(
                _first_nonempty(item, ("careunit", "eventtype")),
                _first_nonempty(item, ("eventtype", "careunit")),
            )
        elif event_type == "medrecon":
            rxnorm_codes = item.get("rxnorm_codes", [])
            if itemid_representation == "code" and rxnorm_codes:
                for rxnorm_code in rxnorm_codes:
                    add_row(rxnorm_code)
            else:
                add_row(_first_nonempty(item, ("name", "gsn", "ndc")))
        elif event_type == "pyxis":
            add_row(_first_nonempty(item, ("name", "gsn", "ndc")))
        elif event_type == "patients":
            age = _first_nonempty(item, ("anchor_age",))
            gender = _first_nonempty(item, ("gender",))
            if gender is not None:
                gender = {"M": "Male", "F": "Female"}.get(gender.upper(), gender)
            add_row("Age", age, "years")
            add_row("Gender", gender)
        elif event_type == "procedures_icd":
            add_row(_first_nonempty(item, ("procedures", "CCS Type", "icd_code")))
        else:
            raise ValueError(f"Unsupported Timeline input event type: {event_type!r}")
    return rows


def read_mimic_iv_sequence(store: ParquetSequenceStore, row: pd.Series) -> dict:
    """Read a MIMIC-IV patient history, including across admissions."""
    if row["dataset"] != "mimic_iv":
        raise ValueError("Expected a MIMIC-IV sequence")
    if store.segments is not None:
        return store.read_segments(row)

    sample, _ = store.read_contiguous(row)
    if store.metadata.get("time_origin") in {"mimic_anchor_age", "per_dataset_demographic_age"}:
        relative_hours = sample["times"]
        age_item = store.metadata["component_vocab"]["LOINC/30525-0"]
        age_rows = np.flatnonzero(
            (sample["item_ids"] == age_item)
            & sample["numeric_mask"].astype(bool)
            & (relative_hours == 0)
        )
        start = sample["start_time"]
        if start is None or len(age_rows) != 1:
            raise ValueError("Expected one MIMIC age event at patient history start")
        birth_year = start.year - int(sample["numeric_values"][age_rows[0]])
        age_days = (start - datetime(birth_year, 1, 1)).total_seconds() / 86400.0
        sample["time_origin_days"] = age_days
        sample["_cutoff_times_hours"] = relative_hours
        sample["times"] = age_days + relative_hours / 24.0
    return sample


class MimicIVDataset(Dataset):
    """Build model samples from preprocessed per-patient MIMIC-IV Timelines."""

    @staticmethod
    def from_cache(
        cache: Mapping | str | os.PathLike[str] | None = None,
        *,
        split: str,
        sequences: Sequence | str | os.PathLike[str] | None = None,
        max_events: int | None = None,
        component_mapping: np.ndarray | None = None,
        paths: str = DATA_CONFIGS["mimic_iv"],
    ) -> EncodedTaskDataset:
        """Open the configured clinical cache or an explicitly supplied task cache."""
        if cache is None:
            directory = load_paths(paths, "mimic_iv")["downstream"]
            cache = os.path.join(directory, "task_samples.pt")
            if sequences is None:
                sequences = os.path.join(directory, "adapter")
        return EncodedTaskDataset(
            cache,
            split=split,
            sequences=sequences,
            max_events=max_events,
            component_mapping=component_mapping,
            sequence_reader=read_mimic_iv_sequence,
        )

    def __init__(
        self,
        root_dir: str | os.PathLike[str],
        sample_info_path: str | os.PathLike[str],
        *,
        mapping_dir: str | os.PathLike[str] | None = None,
        itemid_representation: str = "description",
        concept_map_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.root_dir = os.fspath(root_dir)
        self.patient_dir = os.path.join(self.root_dir, "patients_ehr")
        self.mapping_dir = (
            os.fspath(mapping_dir) if mapping_dir else os.path.join(self.root_dir, "index_mapping")
        )
        self.sample_info_path = os.fspath(sample_info_path)
        self.itemid_representation = itemid_representation
        if itemid_representation != "description":
            raise ValueError("Dataset Item must use descriptions; Code is separate metadata")

        if not os.path.isdir(self.patient_dir):
            raise FileNotFoundError(f"Patient Timeline directory not found: {self.patient_dir}")
        if not os.path.isfile(self.sample_info_path):
            raise FileNotFoundError(f"Sample information file not found: {self.sample_info_path}")

        self.converter = MIMICIVStringConvertor(
            origin_data_dir=self.mapping_dir,
            itemid_representation=itemid_representation,
            concept_map_dir=concept_map_dir,
        )
        self.task_info = get_task_info()
        self.sample_info = self._read_sample_info(self.sample_info_path)

    def _read_sample_info(self, path: str) -> list[SampleInfo]:
        frame = pd.read_csv(path, dtype={"subject_id": str, "hadm_id": str})
        required_columns = {"subject_id", "context_begin", "context_end", "task"}
        missing_columns = sorted(required_columns - set(frame.columns))
        if missing_columns:
            raise ValueError(f"Sample information is missing columns: {missing_columns}")

        frame = frame.loc[~frame["task"].str.startswith("Time_to_", na=False)]
        unknown_tasks = sorted(
            set(frame["task"].dropna().astype(str)) - set(self.task_info) - {"pretraining_context"}
        )
        if unknown_tasks:
            raise ValueError(f"Sample information contains unknown tasks: {unknown_tasks}")
        return frame.to_dict(orient="records")

    def __len__(self) -> int:
        return len(self.sample_info)

    def __getitem__(self, index: int) -> DatasetSample:
        return self._build_sample(index)

    def _build_sample(self, index: int) -> DatasetSample:
        sample_info = self.sample_info[index]
        subject_id = str(sample_info["subject_id"])
        patient_timeline = read_patient_timeline(
            os.path.join(self.patient_dir, f"{subject_id}.parquet")
        )

        context_begin = int(sample_info["context_begin"])
        context_end = int(sample_info["context_end"])
        if not 0 <= context_begin <= context_end <= len(patient_timeline):
            raise ValueError(
                f"Invalid context [{context_begin}, {context_end}) for patient Timeline "
                f"with {len(patient_timeline)} blocks"
            )

        task_name = str(sample_info["task"])
        pretraining = task_name == "pretraining_context"
        task_info = (
            {"task": task_name, "bid_event": [], "instruction": ""}
            if pretraining
            else self.task_info[task_name]
        )
        blocked_event_types = set(task_info["bid_event"])
        ranges = [(context_begin, context_end)]
        has_ranges = pd.notna(sample_info.get("context_ranges"))
        if has_ranges:
            ranges = timeline_block_ranges(sample_info["context_ranges"], len(patient_timeline))
        context_blocks = [
            patient_timeline[position]
            for left, right in ranges
            for position in range(left, right)
            if patient_timeline[position]["file_name"] not in blocked_event_types | {"patients"}
        ]
        if has_ranges:
            cutoff = datetime.fromisoformat(sample_info["prediction_time"])
            start = sample_info.get("input_start_time")
            lower = datetime.fromisoformat(start) if pd.notna(start) else None
            admission = (_nonempty_text(sample_info.get("hadm_id")) or "").removesuffix(".0")
            filtered = []
            for block in context_blocks:
                source = block["file_name"]
                items = []
                for item in block["items"]:
                    occurrence, hadm = event_context(source, item)
                    if occurrence is None:
                        continue
                    available = event_available_time(occurrence, item)
                    if lower is None:
                        keep = available <= cutoff
                    else:
                        keep = hadm == admission and lower <= occurrence and available < cutoff
                    if keep:
                        items.append(item)
                if items:
                    filtered.append({**block, "items": items})
            context_blocks = filtered
        if pretraining:
            admission_id = _nonempty_text(sample_info.get("hadm_id"))
            if admission_id is None:
                raise ValueError("MIMIC-IV pretraining samples require hadm_id")
            context_blocks = [
                block
                for block in context_blocks
                if (_nonempty_text(block.get("hadm_id")) or "").removesuffix(".0")
                == admission_id.removesuffix(".0")
            ]
            if not context_blocks:
                raise ValueError(
                    "Pretraining context contains no blocks for the requested admission"
                )
        measurement_table = self.build_measurement_table(context_blocks, patient_timeline)

        target = "" if pretraining else sample_info["target"]
        return {
            "idx": index,
            "input": "",
            "candidates": None,
            "task_info": task_info,
            "output": "\n".join(target) if isinstance(target, list) else str(target),
            "instruction": task_info["instruction"],
            "measurement_table": measurement_table,
            "table_length": len(measurement_table),
        }

    def build_measurement_table(
        self,
        context_blocks: list[TimelineBlock],
        patient_timeline: list[TimelineBlock],
    ) -> pd.DataFrame:
        """Convert retained raw blocks into the temporary catalog-building schema."""
        ignored_event_types = {"diagnosis", "diagnoses_icd", "edstays", "icustays"}
        rows: list[TimelineRow] = []

        for block in context_blocks:
            event_type = _nonempty_text(block.get("file_name"))
            if event_type is None:
                raise ValueError("Timeline block is missing file_name")
            if event_type in ignored_event_types:
                continue
            rows.extend(build_timeline_rows(block, self.converter, self.itemid_representation))

        patient_block = next(
            (block for block in patient_timeline if block.get("file_name") == "patients"),
            None,
        )
        if patient_block is not None:
            rows.extend(
                build_timeline_rows(patient_block, self.converter, self.itemid_representation)
            )

        columns = ["Time", "Item", "Code", "Value", "Unit", "Category"]
        if not rows:
            return pd.DataFrame(columns=columns)

        frame = pd.DataFrame.from_records(rows)
        raw_times = frame["Time"]
        parsed_times = pd.to_datetime(raw_times, format="mixed", errors="coerce")
        missing_times = raw_times.isna() | raw_times.astype(str).str.strip().str.lower().isin(
            {"", "nan", "none"}
        )
        invalid_times = ~missing_times & parsed_times.isna()
        if invalid_times.any():
            raise ValueError(f"Timeline contains {int(invalid_times.sum())} invalid timestamps")
        frame["Time"] = parsed_times

        first_event_time = frame.loc[frame["source_event_type"] != "patients", "Time"].min()
        if pd.notna(first_event_time):
            frame.loc[frame["source_event_type"] == "patients", "Time"] = first_event_time
            if patient_block is not None:
                anchor = patient_block["items"][0]
                age_mask = frame["source_event_type"].eq("patients") & frame["Item"].eq("Age")
                if age_mask.any():
                    frame.loc[age_mask, "Value"] = str(
                        age_at_time(anchor["anchor_age"], anchor["anchor_year"], first_event_time)
                    )

        # The user-maintained catalog will supply Code and Category after mapping is complete.
        frame["Code"] = ""
        frame["Category"] = ""
        frame = frame.sort_values("Time", kind="stable", na_position="last").reset_index(drop=True)
        return frame[columns]


SEQUENCE_FIELDS = (
    "event_ids",
    "item_ids",
    "unit_ids",
    "value_text_ids",
    "times",
    "numeric_values",
    "numeric_mask",
    "type_ids",
)


def exact_history(
    sequence: Mapping,
    record: Mapping,
    max_events: int | None,
    *,
    time_unit: str = "days",
) -> dict[str, np.ndarray]:
    """Select the valid source rows through the task's prediction boundary."""
    times = np.asarray(sequence["times"], dtype=float)
    keep = np.isfinite(times) & (times >= 0)
    hours = None
    if "cutoff_time_ns" in record and int(record["cutoff_time_ns"]) >= 0:
        if "_event_times_ns" in sequence:
            keep &= sequence["_event_times_ns"] <= int(record["cutoff_time_ns"])
        else:
            start = int(np.datetime64(sequence["start_time"], "ns").astype(np.int64))
            hours = (int(record["cutoff_time_ns"]) - start) / 3_600_000_000_000
    elif "cutoff" in record:
        keep &= np.arange(len(times)) < int(record["cutoff"])
    elif "cutoff_age" in record:
        keep &= times <= float(record["cutoff_age"])
    elif "cutoff_hours" in record and float(record["cutoff_hours"]) >= 0:
        hours = float(record["cutoff_hours"])
    else:
        raise ValueError("No explicit prediction boundary")
    if hours is not None:
        if "_cutoff_times_hours" in sequence:
            keep &= np.asarray(sequence["_cutoff_times_hours"]) <= hours
        else:
            cutoff = hours / 24.0 if time_unit == "days" else hours
            keep &= times <= float(sequence.get("time_origin_days", 0.0)) + cutoff
    if "input_idx_ranges" in record or "event_ranges" in record:
        if "source_indices" not in sequence:
            raise ValueError("Range-indexed inputs require the original source indices")
        source = np.asarray(sequence["source_indices"], dtype=np.int64)
        selected = source == -1
        if "event_ranges" in record:
            ranges = json.loads(str(record["event_ranges"]))
        else:
            ranges = []
            for part in str(record["input_idx_ranges"]).split(";"):
                if part.strip():
                    pair = part.strip().split("-", 1)
                    ranges.append((int(pair[0]), int(pair[-1])))
        for left, right in ranges:
            if left < 0 or right < left:
                raise ValueError("Invalid source row range")
            selected |= (source >= left) & (source <= right)
        keep &= selected
    positions = np.flatnonzero(keep)
    if not len(positions):
        raise ValueError("Empty history at the permitted prediction boundary")
    if max_events is not None:
        positions = positions[-max_events:]
    return {key: np.asarray(sequence[key])[positions] for key in SEQUENCE_FIELDS}


class EncodedTaskDataset(Dataset):
    """Return one unbatched, encoded sequence and its cached target fields."""

    def __init__(
        self,
        cache: Mapping | str | os.PathLike[str],
        *,
        split: str,
        sequences: Sequence | str | os.PathLike[str] | None = None,
        max_events: int | None = None,
        component_mapping: np.ndarray | None = None,
        sequence_reader: Callable[[ParquetSequenceStore, pd.Series], dict] | None = None,
    ) -> None:
        if split not in {"train", "val", "validation", "test"}:
            raise ValueError("Expected split train, val, validation, or test")
        if max_events is not None and max_events < 1:
            raise ValueError("max_events must be positive")
        cache_dir = None
        if isinstance(cache, (str, os.PathLike)):
            cache_dir = os.path.dirname(os.fspath(cache))
            cache = torch.load(cache, map_location="cpu", weights_only=False)
        self.split = "val" if split == "validation" else split
        cache_split = "validation" if self.split == "val" and "validation" in cache else self.split
        self.records = cache[cache_split]
        self.columns = self.records.get("columns") if isinstance(self.records, Mapping) else None
        metadata = self.metadata = cache.get("metadata", {})
        self.time_unit = metadata.get("time_unit", "hours")
        if self.time_unit not in {"hours", "days"}:
            raise ValueError("Expected history times in hours or days")
        if sequences is None and cache_dir is not None and metadata.get("sample_range_version"):
            sequences = os.path.join(cache_dir, metadata["sequence_cache"])
        if isinstance(sequences, (str, os.PathLike)):
            sequence_split = None if metadata.get("global_sequence_index") else self.split
            sequences = ParquetSequenceStore(
                sequences, split=sequence_split, reader=sequence_reader
            )
        self.sequences = cache.get("sequences") if sequences is None else sequences
        self.max_events = max_events
        self.component_mapping = component_mapping

    def __len__(self) -> int:
        return len(self.records) if self.columns is None else len(self.columns["sequence_index"])

    def task_indices(self, task_id: int) -> np.ndarray:
        """Select rows for a task without loading their patient histories."""
        if self.columns is not None:
            return np.flatnonzero(np.asarray(self.columns["task_id"]) == task_id)
        return np.fromiter(
            (index for index, record in enumerate(self.records) if record["task_id"] == task_id),
            dtype=np.int64,
        )

    def __getitem__(self, index: int) -> dict:
        if self.columns is None:
            record = self.records[index]
        else:
            record = {key: values[index] for key, values in self.columns.items()}
        if "sequence" in record:
            sequence = record["sequence"]
        else:
            sequence_id = int(record["sequence_index"])
            if sequence_id < 0:
                raise ValueError("No matching sequence in the fixed patient split")
            if self.sequences is None:
                raise ValueError("Supply sequences for a cache with a detached sequence index")
            sequence_index = getattr(self.sequences, "index", None)
            if sequence_index is not None and not callable(sequence_index):
                if str(sequence_index.iloc[sequence_id].split) != self.split:
                    raise ValueError("Evaluation history belongs to a different patient split")
            sequence = self.sequences[sequence_id]

        sample = exact_history(sequence, record, self.max_events, time_unit=self.time_unit)
        if self.component_mapping is not None:
            for key in ("item_ids", "unit_ids", "value_text_ids"):
                sample[key] = self.component_mapping[sample[key].astype(np.int64)]
        for key in (
            "task_id",
            "label",
            "event_observed",
            "raw_label",
            "multilabel_mask",
            "multilabel_targets",
            "candidate_ids",
            "candidate_labels",
        ):
            if key in record:
                sample[key] = record[key]
        return sample


class ParquetSequenceStore(Sequence):
    """Read a cached index without changing its sequence order."""

    def __init__(
        self,
        directory: str | os.PathLike[str],
        *,
        split: str | None,
        cached_shards: int = 2,
        reader: Callable[[ParquetSequenceStore, pd.Series], dict] | None = None,
    ) -> None:
        if split not in {None, "train", "val", "test"} or cached_shards < 1:
            raise ValueError("Expected train/val/test/None and cached_shards >= 1")
        self.directory = os.path.normpath(directory)
        with open(os.path.join(self.directory, "complete.json"), encoding="utf-8") as file:
            complete = json.load(file)
        if complete["format"] != "ehr_state.sharded_ntp.v1":
            raise ValueError("Unsupported sharded NTP cache format")
        self.cache_identity = {}
        for name in ("adapter.pt", "sequence_index.csv", "segments.csv"):
            path = os.path.join(self.directory, name)
            if os.path.isfile(path):
                info = os.stat(path)
                self.cache_identity[name] = [info.st_size, info.st_mtime_ns]
        payload = torch.load(
            os.path.join(self.directory, "adapter.pt"), map_location="cpu", weights_only=False
        )
        self.metadata = payload["metadata"]
        self.age_days_by_stay: dict[str, float] | None = None
        self.segments = None
        if complete.get("sequence_granularity") in {"patient", "mixed"}:
            if (
                self.metadata.get("sequence_granularity") not in {"patient", "mixed"}
                or self.metadata.get("time_unit") != "days"
            ):
                raise ValueError("Expected a segmented age-days adapter")
            self.segments = pd.read_csv(
                os.path.join(self.directory, "segments.csv"),
                dtype={"file": str, "sequence_id": str, "source_sequence_id": str},
                keep_default_na=False,
            )
        self.reader = reader
        self.components = np.asarray(payload["event_components"], dtype=np.int64)
        # The adapter and layer-2 cache are sibling directories. Deriving this
        # path keeps a copied training bundle independent of its build machine.
        parent = os.path.dirname(self.directory) or "."
        tokens = os.path.join(parent, "tokens")
        self.layer2 = tokens if os.path.isdir(tokens) else os.path.join(parent, "layer2")
        self.shard_signatures = payload["shard_signatures"]
        frame = pd.read_csv(
            os.path.join(self.directory, "sequence_index.csv"),
            dtype=dict.fromkeys(
                (
                    "sequence_id",
                    "dataset",
                    "subject_id",
                    "split",
                    "encounter_id",
                    "stay_id",
                    "file",
                ),
                str,
            ),
            keep_default_na=False,
        )
        self.index = (
            frame.reset_index(drop=True)
            if split is None
            else frame.loc[frame["split"] == split].reset_index(drop=True)
        )
        if self.index.empty:
            raise ValueError(f"No sequences for split={split}")
        self.cached_shards = cached_shards
        self._tables: OrderedDict[str, pa.Table] = OrderedDict()
        self._last_sequence: tuple[int, dict] | None = None

    def __len__(self) -> int:
        return len(self.index)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_tables"] = OrderedDict()
        state["_last_sequence"] = None
        return state

    def _read_rows(self, filename: str, start: int, count: int, sequence_id: str) -> pa.Table:
        if filename not in self._tables:
            stat = os.stat(os.path.join(self.layer2, filename))
            if [stat.st_size, stat.st_mtime_ns] != self.shard_signatures[filename]:
                raise ValueError("Layer-2 shard changed after adapter preparation")
            table = pq.read_table(
                os.path.join(self.layer2, filename),
                columns=[
                    "token_id",
                    "time",
                    "time_offset_minutes",
                    "numeric_value",
                    "category",
                    "sequence_id",
                ],
            )
            self._tables[filename] = table
            if len(self._tables) > self.cached_shards:
                self._tables.popitem(last=False)
        self._tables.move_to_end(filename)
        table = self._tables[filename].slice(start, count)
        if len(table) != count or any(
            value != sequence_id for value in table["sequence_id"].to_pylist()
        ):
            raise ValueError("Sequence row range or identity mismatch")
        return table

    def __getitem__(self, index: int) -> dict:
        if self._last_sequence is not None and self._last_sequence[0] == index:
            return self._last_sequence[1]
        row = self.index.iloc[index]
        reader = self.reader
        if reader is None:
            if row["dataset"] == "mimic_iv":
                reader = read_mimic_iv_sequence
            elif row["dataset"] == "eicu":
                from ehr_state.datasets.eicu.dataset import read_eicu_sequence

                reader = read_eicu_sequence
            else:
                raise ValueError(f"Unknown dataset: {row['dataset']}")
        sample = reader(self, row)
        self._last_sequence = (index, sample)
        return sample

    def read_contiguous(self, row: pd.Series) -> tuple[dict, np.ndarray]:
        table = self._read_rows(
            row["file"], int(row["row_start"]), int(row["row_count"]), row["sequence_id"]
        )
        ids = table["token_id"].to_numpy().astype(np.int64)
        if np.any(ids < 1) or np.any(ids >= len(self.components)):
            raise ValueError("Event ID is outside the prepared dictionary")
        components = self.components[ids]
        numeric = table["numeric_value"].to_numpy().astype(np.float64)
        mask = np.isfinite(numeric)
        times = table["time_offset_minutes"].to_numpy().astype(np.float64)
        if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError("Sequence times must be finite and nondecreasing")
        start_time = table["time"][0].as_py()
        relative_hours = (times - times[0]) / 60.0
        types = self.metadata["type_vocab"]
        sample = {
            "subject_id": row["sequence_id"],
            "start_time": start_time,
            "event_ids": ids,
            "item_ids": components[:, 0],
            "unit_ids": components[:, 1],
            "value_text_ids": components[:, 2],
            "times": relative_hours,
            "numeric_values": np.where(mask, numeric, 0.0),
            "numeric_mask": mask.astype(float),
            "type_ids": np.array([types.get(value, 0) for value in table["category"].to_pylist()]),
        }
        if self.metadata.get("source_index_kind") == "patient_sequence_row":
            sample["source_indices"] = np.arange(len(table), dtype=np.int64)
            sample["_event_times_ns"] = (
                table["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
            )
        return sample, times

    def read_segments(self, row: pd.Series) -> dict:
        begin = int(row["segment_start"])
        count = int(row["segment_count"])
        segments = self.segments.iloc[begin : begin + count]
        if not count or len(segments) != count:
            raise ValueError("Missing patient segments")
        tokens, numeric, categories, times, orders, starts = [], [], [], [], [], []
        for rank, segment in enumerate(segments.itertuples(index=False)):
            table = self._read_rows(
                segment.file,
                int(segment.row_start),
                int(segment.row_count),
                segment.source_sequence_id,
            )
            event_ids = table["token_id"].to_numpy().astype(np.int64)
            if np.any(event_ids < 1) or np.any(event_ids >= len(self.components)):
                raise ValueError("Event ID is outside the prepared dictionary")
            offsets = table["time_offset_minutes"].to_numpy().astype(np.float64)
            if not np.isfinite(offsets).all() or np.any(np.diff(offsets) < 0):
                raise ValueError("Segment offsets must be finite and nondecreasing")
            tokens.append(event_ids)
            numeric.append(table["numeric_value"].to_numpy().astype(np.float64))
            categories.extend(table["category"].to_pylist())
            times.append(float(segment.base_days) + offsets / 1440.0)
            orders.append(np.full(len(table), rank, dtype=np.int32))
            starts.append(table["time"][0].as_py())
        event_ids = np.concatenate(tokens)
        numeric_values = np.concatenate(numeric)
        age_days = np.concatenate(times)
        segment_orders = np.concatenate(orders)
        order = np.lexsort((np.arange(len(event_ids)), segment_orders, age_days))
        age_days = age_days[order]
        if not np.isfinite(age_days).all():
            raise ValueError("Patient ages must be finite")
        event_ids = event_ids[order]
        numeric_values = numeric_values[order]
        components = self.components[event_ids]
        mask = np.isfinite(numeric_values)
        types = self.metadata["type_vocab"]
        type_ids = np.asarray([types.get(value, 0) for value in categories], dtype=np.int64)[order]
        sample = {
            "subject_id": row["sequence_id"],
            "start_time": min((value for value in starts if value is not None), default=None),
            "time_origin_days": float(age_days[0]),
            "event_ids": event_ids,
            "item_ids": components[:, 0],
            "unit_ids": components[:, 1],
            "value_text_ids": components[:, 2],
            "times": age_days,
            "numeric_values": np.where(mask, numeric_values, 0.0),
            "numeric_mask": mask.astype(float),
            "type_ids": type_ids,
        }
        if len(event_ids) != int(row["row_count"]):
            raise ValueError("Patient index event count mismatch")
        return sample


class IndexedTimelineWindows:
    """Derived cache only: patient order and event order match the source adapter."""

    DTYPES = dict(
        event_ids="int32",
        type_ids="uint8",
        times="float64",
        numeric_values="float64",
        numeric_mask="uint8",
    )

    def __init__(self, directory, *, source_directory, expected_identity):
        self.directory = os.fspath(directory)
        with open(os.path.join(self.directory, "complete.json"), encoding="utf-8") as file:
            metadata = json.load(file)
        recorded = metadata["source_cache_identity"]
        if (
            recorded
            and all(isinstance(value, list) for value in recorded.values())
            and recorded != expected_identity
        ):
            raise ValueError("Indexed windows belong to a different patient/split/vocabulary cache")
        for name, signature in metadata["signatures"].items():
            stat = os.stat(os.path.join(self.directory, name))
            if [stat.st_size, stat.st_mtime_ns] != signature:
                raise ValueError(f"Indexed window file changed after verification: {name}")
        self.offsets = np.load(os.path.join(self.directory, "offsets.npy"), mmap_mode="r")
        adapter = torch.load(
            os.path.join(os.fspath(source_directory), "adapter.pt"),
            map_location="cpu",
            weights_only=False,
        )
        self.components = np.asarray(adapter["event_components"], dtype=np.int64)
        self.arrays = {
            key: np.memmap(
                os.path.join(self.directory, f"{key}.bin"),
                mode="r",
                dtype=dtype,
                shape=(metadata["events"],),
            )
            for key, dtype in self.DTYPES.items()
        }

    def __len__(self):
        return len(self.offsets) - 1

    def get_window(self, index, start, stop):
        length = int(self.offsets[index + 1] - self.offsets[index])
        if not 0 <= start < stop <= length:
            raise IndexError("Patient window exceeds the verified sequence")
        left = int(self.offsets[index]) + start
        right = int(self.offsets[index]) + stop
        # Copy just the requested window; callers may create writable Torch views.
        sample = {key: value[left:right].copy() for key, value in self.arrays.items()}
        components = self.components[sample["event_ids"]]
        sample.update(
            item_ids=components[:, 0], unit_ids=components[:, 1], value_text_ids=components[:, 2]
        )
        return sample

    def __getitem__(self, index):
        return self.get_window(index, 0, int(self.offsets[index + 1] - self.offsets[index]))
