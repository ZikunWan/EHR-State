"""Generate eICU laboratory prediction labels."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LabTaskSpec:
    """Raw names and display labels for one laboratory task."""

    raw_names: tuple[str, ...]
    category_labels: tuple[str, ...]


lab_task_specs = {
    "creatinine": LabTaskSpec(
        ("creatinine",),
        (
            "<1.2 mg/dL",
            "1.2 to <2.0 mg/dL",
            "2.0 to <3.5 mg/dL",
            "3.5 to <5.0 mg/dL",
            ">=5.0 mg/dL",
        ),
    ),
    "bilirubin": LabTaskSpec(
        ("total bilirubin",),
        (
            "<1.2 mg/dL",
            "1.2 to <2.0 mg/dL",
            "2.0 to <6.0 mg/dL",
            "6.0 to <12.0 mg/dL",
            ">=12.0 mg/dL",
        ),
    ),
    "platelets": LabTaskSpec(
        ("platelets x 1000",),
        (
            ">=150 x10^3/uL",
            "100 to <150 x10^3/uL",
            "50 to <100 x10^3/uL",
            "20 to <50 x10^3/uL",
            "<20 x10^3/uL",
        ),
    ),
    "wbc": LabTaskSpec(
        ("WBC x 1000",),
        ("<4 x10^3/uL", "4 to 12 x10^3/uL", ">12 x10^3/uL"),
    ),
}


def _raw_table_path(raw_dir: str, table_name: str) -> str:
    compressed_path = os.path.join(raw_dir, f"{table_name}.csv.gz")
    plain_path = os.path.join(raw_dir, f"{table_name}.csv")
    if os.path.isfile(compressed_path):
        return compressed_path
    if os.path.isfile(plain_path):
        return plain_path
    raise FileNotFoundError(f"Required eICU table not found: {compressed_path} or {plain_path}")


def _validate_columns(frame: pd.DataFrame, required_columns: set[str], path: str) -> None:
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {missing_columns}")


def identify_dialysis_patients(
    raw_dir: str,
    cohorts: pd.DataFrame,
    *,
    observation_hours: int,
    prediction_hours: int,
    chunk_size: int,
) -> set[str]:
    """Find multi-admission patients dialyzed before the task window ends."""
    input_path = _raw_table_path(raw_dir, "intakeOutput")
    latest_offset = (observation_hours + prediction_hours) * 60
    eligible_stays = set(cohorts["patientunitstayid"])
    stay_to_patient = cohorts.set_index("patientunitstayid")["uniquepid"].astype(str).to_dict()
    admission_counts = cohorts.groupby("uniquepid")["patienthealthsystemstayid"].nunique()
    multi_admission_patients = {
        str(value) for value in admission_counts[admission_counts > 1].index
    }

    dialysis_patients: set[str] = set()
    for chunk in tqdm(
        pd.read_csv(input_path, chunksize=chunk_size, low_memory=False),
        desc="Scanning dialysis events",
        unit="chunk",
    ):
        _validate_columns(
            chunk,
            {"patientunitstayid", "intakeoutputoffset", "dialysistotal"},
            input_path,
        )
        dialysis_total = pd.to_numeric(chunk["dialysistotal"], errors="coerce").fillna(0)
        offsets = pd.to_numeric(chunk["intakeoutputoffset"], errors="coerce")
        selected = chunk[
            chunk["patientunitstayid"].isin(eligible_stays)
            & dialysis_total.ne(0)
            & offsets.le(latest_offset)
        ]
        patient_ids = selected["patientunitstayid"].map(stay_to_patient).dropna().astype(str)
        dialysis_patients.update(patient_ids[patient_ids.isin(multi_admission_patients)])

    logger.info("Identified %d multi-admission dialysis patients", len(dialysis_patients))
    return dialysis_patients


def mean_lab_values(
    raw_dir: str,
    cohorts: pd.DataFrame,
    task_name: str,
    *,
    observation_hours: int,
    gap_hours: int,
    prediction_hours: int,
    chunk_size: int,
) -> pd.DataFrame:
    """Compute each stay's mean result during the benchmark prediction window."""
    if task_name not in lab_task_specs:
        raise ValueError(f"Unsupported laboratory task: {task_name}")
    input_path = _raw_table_path(raw_dir, "lab")
    eligible_stays = set(cohorts["patientunitstayid"])
    accepted_names = set(lab_task_specs[task_name].raw_names)

    # This preserves the existing GenHPF-derived window: [observation + gap,
    # observation + prediction], measured in minutes from ICU admission.
    first_offset = (observation_hours + gap_hours) * 60
    last_offset = (observation_hours + prediction_hours) * 60
    if last_offset < first_offset:
        raise ValueError("prediction_hours must be at least gap_hours")

    selected_chunks: list[pd.DataFrame] = []
    for chunk in tqdm(
        pd.read_csv(input_path, chunksize=chunk_size, low_memory=False),
        desc=f"Scanning {task_name} labels",
        unit="chunk",
    ):
        _validate_columns(
            chunk,
            {"patientunitstayid", "labresultoffset", "labname", "labresult"},
            input_path,
        )
        offsets = pd.to_numeric(chunk["labresultoffset"], errors="coerce")
        names = chunk["labname"].astype("string")
        selected = chunk[
            chunk["patientunitstayid"].isin(eligible_stays)
            & names.isin(accepted_names)
            & offsets.between(first_offset, last_offset, inclusive="both")
        ][["patientunitstayid", "labresult"]]
        if not selected.empty:
            selected_chunks.append(selected)

    if not selected_chunks:
        return pd.DataFrame(columns=["patientunitstayid", "mean_value"])
    measurements = pd.concat(selected_chunks, ignore_index=True)
    measurements["labresult"] = pd.to_numeric(measurements["labresult"], errors="coerce")
    measurements = measurements.dropna(subset=["labresult"])
    return (
        measurements.groupby("patientunitstayid", as_index=False)["labresult"]
        .mean()
        .rename(columns={"labresult": "mean_value"})
    )


def categorize_lab_values(values: pd.Series, task_name: str) -> pd.Series:
    """Apply the existing benchmark severity boundaries."""
    conditions: Sequence[pd.Series]
    labels: Sequence[int]
    if task_name == "creatinine":
        conditions = (
            values < 1.2,
            values.between(1.2, 2.0, inclusive="left"),
            values.between(2.0, 3.5, inclusive="left"),
            values.between(3.5, 5.0, inclusive="left"),
            values >= 5.0,
        )
        labels = (0, 1, 2, 3, 4)
    elif task_name == "bilirubin":
        conditions = (
            values < 1.2,
            values.between(1.2, 2.0, inclusive="left"),
            values.between(2.0, 6.0, inclusive="left"),
            values.between(6.0, 12.0, inclusive="left"),
            values >= 12.0,
        )
        labels = (0, 1, 2, 3, 4)
    elif task_name == "platelets":
        conditions = (
            values >= 150.0,
            values.between(100.0, 150.0, inclusive="left"),
            values.between(50.0, 100.0, inclusive="left"),
            values.between(20.0, 50.0, inclusive="left"),
            values < 20.0,
        )
        labels = (0, 1, 2, 3, 4)
    elif task_name == "wbc":
        conditions = (values < 4.0, values.between(4.0, 12.0), values > 12.0)
        labels = (0, 1, 2)
    else:
        raise ValueError(f"Unsupported laboratory task: {task_name}")
    categories = np.select(conditions, labels, default=np.nan)
    return pd.Series(categories, index=values.index, dtype="Int64")


def add_lab_task_label(
    raw_dir: str,
    cohorts: pd.DataFrame,
    task_name: str,
    *,
    observation_hours: int,
    gap_hours: int,
    prediction_hours: int,
    chunk_size: int,
) -> pd.DataFrame:
    """Attach one laboratory label column to the cohort."""
    mean_values = mean_lab_values(
        raw_dir,
        cohorts,
        task_name,
        observation_hours=observation_hours,
        gap_hours=gap_hours,
        prediction_hours=prediction_hours,
        chunk_size=chunk_size,
    )
    mean_values[task_name] = categorize_lab_values(mean_values["mean_value"], task_name)

    if task_name == "creatinine" and not mean_values.empty:
        dialysis_patients = identify_dialysis_patients(
            raw_dir,
            cohorts,
            observation_hours=observation_hours,
            prediction_hours=prediction_hours,
            chunk_size=chunk_size,
        )
        stay_to_patient = cohorts.set_index("patientunitstayid")["uniquepid"].astype(str).to_dict()
        patient_ids = mean_values["patientunitstayid"].map(stay_to_patient).astype(str)
        mean_values = mean_values[~patient_ids.isin(dialysis_patients)]

    result = cohorts.merge(
        mean_values[["patientunitstayid", task_name]],
        on="patientunitstayid",
        how="left",
    )
    label_counts = result[task_name].value_counts(dropna=False).sort_index()
    logger.info("%s label counts: %s", task_name, label_counts.to_dict())
    return result
