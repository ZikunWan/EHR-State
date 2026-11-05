from __future__ import annotations

import json
import re
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from ehr_state.datasets.cache import EncodedTaskDataset, ParquetSequenceStore
from ehr_state.datasets.mimic_iv.event_context import age_at_time, event_context
from ehr_state.datasets.mimic_iv.event_mapping import MIMICIVStringConvertor
from ehr_state.datasets.mimic_iv.task_info import get_task_info

type TimelineBlock = dict[str, Any]
type TimelineRow = dict[str, Any]
type SampleInfo = dict[str, Any]
type DatasetSample = dict[str, Any]


def read_patient_timeline(path: str | Path) -> list[TimelineBlock]:
    """Read one patient Timeline and decode its grouped raw event items."""
    timeline_path = Path(path)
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
            (sample["item_ids"] == age_item) & sample["numeric_mask"].astype(bool)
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

    from_cache = staticmethod(partial(EncodedTaskDataset, sequence_reader=read_mimic_iv_sequence))

    def __init__(
        self,
        root_dir: str | Path,
        sample_info_path: str | Path,
        *,
        mapping_dir: str | Path | None = None,
        itemid_representation: str = "description",
        concept_map_dir: str | Path | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.patient_dir = self.root_dir / "patients_ehr"
        self.mapping_dir = Path(mapping_dir) if mapping_dir else self.root_dir / "index_mapping"
        self.sample_info_path = Path(sample_info_path)
        self.itemid_representation = itemid_representation
        if itemid_representation != "description":
            raise ValueError("Dataset Item must use descriptions; Code is separate metadata")

        if not self.patient_dir.is_dir():
            raise FileNotFoundError(f"Patient Timeline directory not found: {self.patient_dir}")
        if not self.sample_info_path.is_file():
            raise FileNotFoundError(f"Sample information file not found: {self.sample_info_path}")

        self.converter = MIMICIVStringConvertor(
            origin_data_dir=self.mapping_dir,
            itemid_representation=itemid_representation,
            concept_map_dir=concept_map_dir,
        )
        self.task_info = get_task_info()
        self.sample_info = self._read_sample_info(self.sample_info_path)

    def _read_sample_info(self, path: Path) -> list[SampleInfo]:
        frame = pd.read_csv(path, dtype={"subject_id": str, "hadm_id": str})
        required_columns = {"subject_id", "context_begin", "context_end", "task"}
        missing_columns = sorted(required_columns - set(frame.columns))
        if missing_columns:
            raise ValueError(f"Sample information is missing columns: {missing_columns}")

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
        patient_timeline = read_patient_timeline(self.patient_dir / f"{subject_id}.parquet")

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
        context_blocks = [
            block
            for block in patient_timeline[context_begin:context_end]
            if block["file_name"] not in blocked_event_types and block["file_name"] != "patients"
        ]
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
