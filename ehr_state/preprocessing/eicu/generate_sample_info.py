"""Generate patient-level eICU data splits and sample indexes."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ehr_state.preprocessing.eicu.generate_task_labels import default_tasks

logger = logging.getLogger(__name__)


def _parse_tasks(value: str) -> tuple[str, ...]:
    tasks = tuple(dict.fromkeys(task.strip() for task in value.split(",") if task.strip()))
    unknown_tasks = sorted(set(tasks) - set(default_tasks))
    if unknown_tasks:
        raise argparse.ArgumentTypeError(f"Unsupported eICU tasks: {unknown_tasks}")
    if not tasks:
        raise argparse.ArgumentTypeError("At least one task is required")
    return tasks


def _write_json(records: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(records, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")
    shutil.copyfile(temporary_path, path)
    temporary_path.unlink()


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    frame.to_csv(temporary_path, index=False)
    shutil.copyfile(temporary_path, path)
    temporary_path.unlink()


def load_patient_splits(directory: Path) -> dict[str, str]:
    patient_split = {}
    for split in ("train", "val", "test"):
        frame = pd.read_csv(directory / f"{split}.csv", dtype={"patient_id": str})
        patient_split.update(dict.fromkeys(frame["patient_id"].astype(str), split))
    return patient_split


def assign_patient_splits(
    patient_ids: Sequence[str],
    *,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> dict[str, str]:
    """Assign each unique patient to exactly one deterministic split."""
    if not math.isclose(train_ratio + validation_ratio + test_ratio, 1.0):
        raise ValueError("Train, validation, and test ratios must sum to 1")
    if min(train_ratio, validation_ratio, test_ratio) < 0:
        raise ValueError("Split ratios must be non-negative")
    unique_ids = np.array(sorted(set(patient_ids)), dtype=object)
    np.random.default_rng(random_seed).shuffle(unique_ids)
    train_end = int(len(unique_ids) * train_ratio)
    validation_end = train_end + int(len(unique_ids) * validation_ratio)

    patient_split: dict[str, str] = {}
    for patient_id in unique_ids[:train_end]:
        patient_split[str(patient_id)] = "train"
    for patient_id in unique_ids[train_end:validation_end]:
        patient_split[str(patient_id)] = "val"
    for patient_id in unique_ids[validation_end:]:
        patient_split[str(patient_id)] = "test"
    return patient_split


def _label_value(value: Any, task_name: str) -> int | list[int] | None:
    if task_name == "diagnosis":
        if isinstance(value, str):
            value = ast.literal_eval(value) if value.strip().startswith("[") else [value]
        if not isinstance(value, (list, tuple)) or not value:
            return None
        return [int(item) for item in value]
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return int(value)


def build_classification_samples(
    labeled_cohorts: pd.DataFrame,
    tasks: Sequence[str],
    patient_split: dict[str, str],
    *,
    observation_hours: int,
    gap_hours: int,
    prediction_hours: int,
    long_term_prediction_hours: int,
) -> list[dict[str, Any]]:
    """Create one sample for each stay and available task label."""
    samples: list[dict[str, Any]] = []
    for row in labeled_cohorts.itertuples(index=False):
        row_values = row._asdict()
        stay_id = int(row_values["patientunitstayid"])
        patient_id = str(row_values["uniquepid"])
        split = patient_split[patient_id]
        for task_name in tasks:
            if task_name not in row_values:
                continue
            label = _label_value(row_values[task_name], task_name)
            if label is None:
                continue
            task_prediction_hours = prediction_hours
            if task_name == "long_term_mortality":
                task_prediction_hours = long_term_prediction_hours
            samples.append(
                {
                    "dataset": "eicu",
                    "sample_id": f"eicu|{patient_id}|{stay_id}|{task_name}",
                    "patient_id": patient_id,
                    "icustay_id": stay_id,
                    "task_name": task_name,
                    "label": label,
                    "split": split,
                    "obs_hours": observation_hours,
                    "gap_hours": gap_hours,
                    "pred_hours": task_prediction_hours,
                }
            )
    return samples


def build_pretraining_samples(
    stays: pd.DataFrame,
    patient_split: dict[str, str],
) -> list[dict[str, Any]]:
    """Create one non-cross-stay pretraining context per ICU stay."""
    samples: list[dict[str, Any]] = []
    for row in stays.itertuples(index=False):
        stay_id = int(row.patientunitstayid)
        patient_id = str(row.uniquepid)
        context_end = int(math.ceil(float(row.unitdischargeoffset)))
        if context_end <= 0:
            continue
        samples.append(
            {
                "dataset": "eicu",
                "sample_id": f"eicu|{patient_id}|{stay_id}|0|{context_end}",
                "patient_id": patient_id,
                "icustay_id": stay_id,
                "context_begin": 0,
                "context_end": context_end,
                "obs_hours": int(math.ceil(context_end / 60)),
                "split": patient_split[patient_id],
                "task": "pretraining_context",
            }
        )
    return samples


def write_sample_indexes(
    classification_samples: Sequence[dict[str, Any]],
    pretraining_samples: Sequence[dict[str, Any]],
    *,
    sample_info_dir: Path,
    classification_index_dir: Path,
    pretraining_index_dir: Path,
) -> None:
    """Atomically write shared sample metadata and task-specific CSV indexes."""
    classification_frame = pd.DataFrame(classification_samples)
    pretraining_frame = pd.DataFrame(pretraining_samples)
    _write_csv(classification_frame, sample_info_dir / "sample_info_all.csv")

    for split in ("train", "val", "test"):
        split_records = [record for record in classification_samples if record["split"] == split]
        _write_json(split_records, sample_info_dir / f"sample_info_{split}.json")
        split_frame = classification_frame[classification_frame["split"] == split]
        for task_name, task_frame in split_frame.groupby("task_name", sort=True):
            _write_csv(task_frame, classification_index_dir / split / f"{task_name}.csv")

        pretraining_split = pretraining_frame[pretraining_frame["split"] == split]
        _write_csv(pretraining_split, pretraining_index_dir / f"sample_info_{split}.csv")
        _write_json(
            pretraining_split.to_dict(orient="records"),
            pretraining_index_dir / f"sample_info_{split}.json",
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate eICU sample indexes.")
    parser.add_argument("--labeled-cohorts-path", type=Path, required=True)
    parser.add_argument("--patient-events-dir", type=Path, required=True)
    parser.add_argument("--sample-info-dir", type=Path, required=True)
    parser.add_argument("--classification-index-dir", type=Path, required=True)
    parser.add_argument("--pretraining-index-dir", type=Path, required=True)
    parser.add_argument("--patient-split-dir", type=Path)
    parser.add_argument("--tasks", type=_parse_tasks, default=default_tasks)
    parser.add_argument("--observation-hours", type=int, default=12)
    parser.add_argument("--gap-hours", type=int, default=12)
    parser.add_argument("--prediction-hours", type=int, default=24)
    parser.add_argument("--long-term-prediction-hours", type=int, default=336)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.labeled_cohorts_path.is_file():
        raise FileNotFoundError(f"Labeled cohort not found: {args.labeled_cohorts_path}")
    if not args.patient_events_dir.is_dir():
        raise FileNotFoundError(f"Patient event directory not found: {args.patient_events_dir}")
    labeled_cohorts = pd.read_csv(args.labeled_cohorts_path, low_memory=False)
    required_columns = {"patientunitstayid", "uniquepid"}
    missing_columns = sorted(required_columns - set(labeled_cohorts.columns))
    if missing_columns:
        raise ValueError(f"Labeled cohort is missing required columns: {missing_columns}")

    stay_index_path = args.patient_events_dir / "stay_index.csv"
    if not stay_index_path.is_file():
        raise FileNotFoundError(f"ICU-stay Timeline index not found: {stay_index_path}")
    stay_index = pd.read_csv(stay_index_path, low_memory=False)
    index_columns = {"patientunitstayid", "uniquepid", "unitdischargeoffset", "row_count"}
    missing_columns = sorted(index_columns - set(stay_index.columns))
    if missing_columns:
        raise ValueError(f"{stay_index_path} is missing columns: {missing_columns}")
    if stay_index["patientunitstayid"].duplicated().any():
        raise ValueError(f"{stay_index_path} contains duplicate patientunitstayid values")
    active_stays = stay_index[
        stay_index["row_count"].gt(0) & stay_index["unitdischargeoffset"].gt(0)
    ].copy()
    active_stay_ids = set(active_stays["patientunitstayid"])
    before_count = len(labeled_cohorts)
    labeled_cohorts = labeled_cohorts[
        labeled_cohorts["patientunitstayid"].isin(active_stay_ids)
    ].copy()
    logger.info(
        "Retained %d/%d cohort stays with GenHPF-style input events",
        len(labeled_cohorts),
        before_count,
    )
    if labeled_cohorts.empty:
        raise ValueError("No labeled cohort stays have generated patient events")

    if args.patient_split_dir:
        patient_split = load_patient_splits(args.patient_split_dir)
        labeled_cohorts = labeled_cohorts[
            labeled_cohorts["uniquepid"].astype(str).isin(patient_split)
        ].copy()
        active_stays = active_stays[
            active_stays["patientunitstayid"].isin(labeled_cohorts["patientunitstayid"])
        ].copy()
    else:
        patient_split = assign_patient_splits(
            stay_index["uniquepid"].astype(str).tolist(),
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            random_seed=args.random_seed,
        )
    classification_samples = build_classification_samples(
        labeled_cohorts,
        args.tasks,
        patient_split,
        observation_hours=args.observation_hours,
        gap_hours=args.gap_hours,
        prediction_hours=args.prediction_hours,
        long_term_prediction_hours=args.long_term_prediction_hours,
    )
    pretraining_samples = build_pretraining_samples(active_stays, patient_split)
    write_sample_indexes(
        classification_samples,
        pretraining_samples,
        sample_info_dir=args.sample_info_dir,
        classification_index_dir=args.classification_index_dir,
        pretraining_index_dir=args.pretraining_index_dir,
    )

    split_counts = Counter(sample["split"] for sample in pretraining_samples)
    logger.info(
        "Generated %d classification samples and %d pretraining contexts; splits=%s",
        len(classification_samples),
        len(pretraining_samples),
        dict(split_counts),
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
