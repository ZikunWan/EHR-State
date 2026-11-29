"""Generate patient-level eICU data splits and sample indexes."""

from __future__ import annotations

import argparse
import logging
import math
import os
import shutil
from collections import Counter
from collections.abc import Sequence
from typing import Any

import pandas as pd

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.eicu.task_info import TASK_INFO

logger = logging.getLogger(__name__)
default_tasks = tuple(TASK_INFO)


def _parse_tasks(value: str) -> tuple[str, ...]:
    tasks = tuple(dict.fromkeys(task.strip() for task in value.split(",") if task.strip()))
    unknown_tasks = sorted(set(tasks) - set(default_tasks))
    if unknown_tasks:
        raise argparse.ArgumentTypeError(f"Unsupported eICU tasks: {unknown_tasks}")
    if not tasks:
        raise argparse.ArgumentTypeError("At least one task is required")
    return tasks


def _write_csv(frame: pd.DataFrame, path: str) -> None:
    os.makedirs((os.path.dirname(path) or "."), exist_ok=True)
    temporary_path = os.fspath(path) + ".tmp"
    frame.to_csv(temporary_path, index=False)
    shutil.copyfile(temporary_path, path)
    os.unlink(temporary_path)


def load_patient_splits(directory: str) -> dict[str, str]:
    patient_split = {}
    for split in ("train", "val", "test"):
        frame = pd.read_csv(os.path.join(directory, f"{split}.csv"), dtype={"patient_id": str})
        for patient in frame["patient_id"]:
            if pd.isna(patient) or patient in patient_split:
                raise ValueError("Patient split contains an empty or duplicate identifier")
            patient_split[patient] = split
    return patient_split


def _label_value(value: Any) -> int | None:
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
            label = _label_value(row_values[task_name])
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
    task_dir: str,
    tasks: Sequence[str],
    overwrite: bool,
) -> None:
    """Write one classification CSV per task and one context CSV per split."""
    classification = pd.DataFrame(classification_samples)
    pretraining = pd.DataFrame(pretraining_samples)
    files = {}
    for split in ("train", "val", "test"):
        group = classification.loc[classification["split"].eq(split)]
        for task in tasks:
            files[os.path.join(task_dir, split, task + ".csv")] = group.loc[
                group["task_name"].eq(task)
            ]
        files[os.path.join(task_dir, split, "pretraining.csv")] = pretraining.loc[
            pretraining["split"].eq(split)
        ]
    for path in files:
        if os.path.exists(path) and not overwrite:
            raise FileExistsError(path)
    for path, frame in files.items():
        _write_csv(frame, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate eICU sample indexes.")
    parser.add_argument("--config", default=DATA_CONFIGS["eicu"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--labeled-cohorts-path")
    parser.add_argument("--patient-events-dir")
    parser.add_argument("--classification-index-dir")
    parser.add_argument("--patient-split-dir")
    parser.add_argument("--tasks", type=_parse_tasks, default=default_tasks)
    parser.add_argument("--observation-hours", type=int, default=12)
    parser.add_argument("--gap-hours", type=int, default=12)
    parser.add_argument("--prediction-hours", type=int, default=24)
    parser.add_argument("--long-term-prediction-hours", type=int, default=336)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if None in (
        args.labeled_cohorts_path,
        args.patient_events_dir,
        args.classification_index_dir,
        args.patient_split_dir,
    ):
        paths = load_paths(args.config, "eicu")
        args.labeled_cohorts_path = args.labeled_cohorts_path or os.path.join(
            paths["work"], "labeled_cohorts.csv"
        )
        args.patient_events_dir = args.patient_events_dir or paths["timeline"]
        args.classification_index_dir = args.classification_index_dir or paths["tasks"]
        args.patient_split_dir = args.patient_split_dir or paths["splits"]
    labeled_cohorts = pd.read_csv(args.labeled_cohorts_path, low_memory=False)
    required_columns = {"patientunitstayid", "uniquepid"}
    missing_columns = sorted(required_columns - set(labeled_cohorts.columns))
    if missing_columns:
        raise ValueError(f"Labeled cohort is missing required columns: {missing_columns}")

    stay_index_path = os.path.join(args.patient_events_dir, "stay_index.csv")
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

    patient_split = load_patient_splits(args.patient_split_dir)
    labeled_cohorts = labeled_cohorts[
        labeled_cohorts["uniquepid"].astype(str).isin(patient_split)
    ].copy()
    active_stays = active_stays[
        active_stays["patientunitstayid"].isin(labeled_cohorts["patientunitstayid"])
    ].copy()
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
        task_dir=args.classification_index_dir,
        tasks=args.tasks,
        overwrite=args.overwrite,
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
