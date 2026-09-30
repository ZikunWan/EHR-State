"""Generate eICU downstream-task labels from the filtered cohort."""

from __future__ import annotations

import argparse
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ehr_state.preprocessing.eicu.diagnosis_mapping import (
    add_diagnosis_labels,
    create_diagnosis_mapping,
    load_ccs_mapping,
    load_icd10_to_icd9_mapping,
)
from ehr_state.preprocessing.eicu.lab_task_labels import add_lab_task_label

logger = logging.getLogger(__name__)

default_tasks = (
    "mortality",
    "long_term_mortality",
    "readmission",
    "los_3day",
    "los_7day",
    "final_acuity",
    "imminent_discharge",
    "diagnosis",
    "creatinine",
    "bilirubin",
    "platelets",
    "wbc",
)


def _parse_tasks(value: str) -> tuple[str, ...]:
    tasks = tuple(dict.fromkeys(task.strip() for task in value.split(",") if task.strip()))
    unknown_tasks = sorted(set(tasks) - set(default_tasks))
    if unknown_tasks:
        raise argparse.ArgumentTypeError(f"Unsupported eICU tasks: {unknown_tasks}")
    if not tasks:
        raise argparse.ArgumentTypeError("At least one task is required")
    return tasks


def _raw_table_path(raw_dir: Path, table_name: str) -> Path:
    compressed_path = raw_dir / f"{table_name}.csv.gz"
    plain_path = raw_dir / f"{table_name}.csv"
    if compressed_path.is_file():
        return compressed_path
    if plain_path.is_file():
        return plain_path
    raise FileNotFoundError(f"Required eICU table not found: {compressed_path} or {plain_path}")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    frame.to_csv(temporary_path, index=False)
    shutil.copyfile(temporary_path, path)
    temporary_path.unlink()


def _write_classes(categories: Sequence[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        for category_id, category in enumerate(categories):
            output_file.write(f"{category_id}\t{category}\n")
    shutil.copyfile(temporary_path, path)
    temporary_path.unlink()


def _encode_categories(values: pd.Series, name: str) -> tuple[pd.Series, tuple[str, ...]]:
    """Use the lexicographic pandas category ids emitted by GenHPF."""
    encoded = pd.Categorical(values)
    if (encoded.codes < 0).any():
        unknown_values = sorted(set(values[encoded.codes < 0].astype(str)))
        raise ValueError(f"Unknown {name} categories: {unknown_values}")
    categories = tuple(str(category) for category in encoded.categories)
    return pd.Series(encoded.codes, index=values.index, dtype=int), categories


def generate_task_labels(
    cohorts: pd.DataFrame,
    raw_dir: Path,
    tasks: Sequence[str],
    *,
    observation_hours: int,
    gap_hours: int,
    prediction_hours: int,
    long_term_prediction_hours: int,
    chunk_size: int,
    ccs_path: Path | None,
    gem_path: Path | None,
    output_dir: Path,
) -> pd.DataFrame:
    """Create labels without adding supervision-only rows to patient Timelines."""
    required_columns = {
        "patientunitstayid",
        "patienthealthsystemstayid",
        "uniquepid",
        "readmission",
        "LOS",
        "INTIME",
        "OUTTIME",
        "DISCHTIME",
        "IN_ICU_MORTALITY",
        "HOS_DISCHARGE_LOCATION",
    }
    missing_columns = sorted(required_columns - set(cohorts.columns))
    if missing_columns:
        raise ValueError(f"Cohort is missing required columns: {missing_columns}")

    cohort_columns = [
        "patientunitstayid",
        "patienthealthsystemstayid",
        "uniquepid",
        "readmission",
        "LOS",
        "INTIME",
        "OUTTIME",
        "DISCHTIME",
        "IN_ICU_MORTALITY",
        "HOS_DISCHARGE_LOCATION",
    ]
    labeled = cohorts[cohort_columns].copy()
    prediction_offset = (observation_hours + gap_hours) * 60
    prediction_end_offset = (observation_hours + prediction_hours) * 60
    if prediction_end_offset < prediction_offset:
        raise ValueError("prediction_hours must be at least gap_hours")
    is_death = labeled["IN_ICU_MORTALITY"].eq(True) | labeled["HOS_DISCHARGE_LOCATION"].eq("Death")

    if "mortality" in tasks:
        labeled["mortality"] = (
            is_death
            & labeled["DISCHTIME"].gt(prediction_offset)
            & labeled["DISCHTIME"].le(prediction_end_offset)
        ).astype(int)
    if "long_term_mortality" in tasks:
        last_offset = (observation_hours + long_term_prediction_hours) * 60
        labeled["long_term_mortality"] = (
            is_death
            & labeled["DISCHTIME"].gt(prediction_offset)
            & labeled["DISCHTIME"].le(last_offset)
        ).astype(int)
    if "los_3day" in tasks:
        labeled["los_3day"] = labeled["LOS"].gt(3).astype(int)
    if "los_7day" in tasks:
        labeled["los_7day"] = labeled["LOS"].gt(7).astype(int)

    in_hospital_mortality = ~labeled["IN_ICU_MORTALITY"].eq(True) & labeled[
        "HOS_DISCHARGE_LOCATION"
    ].eq("Death")
    if "final_acuity" in tasks:
        values = labeled["HOS_DISCHARGE_LOCATION"].copy()
        values.loc[labeled["IN_ICU_MORTALITY"].eq(True)] = "IN_ICU_MORTALITY"
        values.loc[in_hospital_mortality] = "IN_HOSPITAL_MORTALITY"
        labeled["final_acuity"], categories = _encode_categories(values, "final_acuity")
        _write_classes(categories, output_dir / "final_acuity_classes.tsv")

    if "imminent_discharge" in tasks:
        is_discharged = labeled["DISCHTIME"].between(
            prediction_offset, prediction_end_offset, inclusive="both"
        )
        values = pd.Series("No Discharge", index=labeled.index, dtype="object")
        values.loc[is_discharged] = labeled.loc[is_discharged, "HOS_DISCHARGE_LOCATION"]
        values.loc[is_discharged & (is_death | in_hospital_mortality)] = "Death"
        labeled["imminent_discharge"], categories = _encode_categories(values, "imminent_discharge")
        _write_classes(categories, output_dir / "imminent_discharge_classes.tsv")

    if "diagnosis" in tasks:
        diagnosis_path = _raw_table_path(raw_dir, "diagnosis")
        diagnosis_frame = pd.read_csv(diagnosis_path, low_memory=False)
        diagnosis_to_ccs = create_diagnosis_mapping(
            diagnosis_frame,
            load_ccs_mapping(ccs_path),
            load_icd10_to_icd9_mapping(gem_path),
        )
        labeled = add_diagnosis_labels(labeled, diagnosis_frame, diagnosis_to_ccs)

    for task_name in ("creatinine", "bilirubin", "platelets", "wbc"):
        if task_name not in tasks:
            continue
        labeled = add_lab_task_label(
            raw_dir,
            labeled,
            task_name,
            observation_hours=observation_hours,
            gap_hours=gap_hours,
            prediction_hours=prediction_hours,
            chunk_size=chunk_size,
        )

    labeled = labeled.drop(
        columns=["LOS", "IN_ICU_MORTALITY", "DISCHTIME", "HOS_DISCHARGE_LOCATION"]
    )
    for task_name in tasks:
        if task_name in labeled:
            values = labeled[task_name]
            if task_name == "diagnosis":
                # Count each category in the multi-label diagnosis lists.
                values = values.explode()
            logger.info("%s label counts: %s", task_name, values.value_counts().to_dict())
    return labeled


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate eICU downstream-task labels.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--cohorts-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--tasks", type=_parse_tasks, default=default_tasks)
    parser.add_argument("--observation-hours", type=int, default=12)
    parser.add_argument("--gap-hours", type=int, default=12)
    parser.add_argument("--prediction-hours", type=int, default=24)
    parser.add_argument("--long-term-prediction-hours", type=int, default=336)
    parser.add_argument("--chunk-size", type=int, default=500_000)
    parser.add_argument(
        "--ccs-path",
        type=Path,
        help="Optional CCS mapping override; the packaged resource is used by default.",
    )
    parser.add_argument(
        "--gem-path",
        type=Path,
        help="Optional GEM mapping override; the packaged resource is used by default.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    hour_values = (
        args.observation_hours,
        args.gap_hours,
        args.prediction_hours,
        args.long_term_prediction_hours,
    )
    if min(hour_values) < 0:
        raise ValueError("Task windows must be non-negative")
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    if not args.cohorts_path.is_file():
        raise FileNotFoundError(f"Cohort file not found: {args.cohorts_path}")

    cohorts = pd.read_csv(args.cohorts_path, low_memory=False)
    labels = generate_task_labels(
        cohorts,
        args.raw_dir,
        args.tasks,
        observation_hours=args.observation_hours,
        gap_hours=args.gap_hours,
        prediction_hours=args.prediction_hours,
        long_term_prediction_hours=args.long_term_prediction_hours,
        chunk_size=args.chunk_size,
        ccs_path=args.ccs_path,
        gem_path=args.gem_path,
        output_dir=args.output_path.parent,
    )
    _write_csv(labels, args.output_path)
    logger.info("Saved labels for %d ICU stays to %s", len(labels), args.output_path)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
