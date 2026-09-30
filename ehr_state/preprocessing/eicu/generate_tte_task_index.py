"""Generate eICU time-to-event task indexes from ICU-relative offsets."""

from __future__ import annotations

import argparse
import shutil
import csv
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


def _read_json(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Sample info file not found: {path}")
    with path.open(encoding="utf-8") as input_file:
        records = json.load(input_file)
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError(f"Expected a JSON list of sample objects in {path}")
    return records


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    field_names = sorted({key for row in rows for key in row})
    with temporary_path.open("w", encoding="utf-8", newline="") as output_file:
        if field_names:
            writer = csv.DictWriter(output_file, fieldnames=field_names)
            writer.writeheader()
            writer.writerows(rows)
    shutil.copyfile(temporary_path, path)
    temporary_path.unlink()


def _is_death(cohort: dict[str, Any]) -> bool:
    in_icu_value = cohort.get("IN_ICU_MORTALITY")
    in_icu_death = (
        in_icu_value is True
        or str(in_icu_value).strip().lower() in {"true", "1"}
        or in_icu_value == 1
    )
    hospital_death = str(cohort.get("HOS_DISCHARGE_LOCATION", "")).lower() == "death"
    return in_icu_death or hospital_death


def _duration_row(
    base_row: dict[str, Any],
    *,
    prediction_offset: float,
    event_offset: float | None,
    censor_offset: float,
    event_observed: bool,
    horizon_days: float,
) -> dict[str, Any] | None:
    """Create a survival row without inventing calendar timestamps for eICU."""
    if censor_offset <= prediction_offset:
        return None
    horizon_offset = prediction_offset + horizon_days * 1_440
    observed = bool(
        event_observed
        and event_offset is not None
        and prediction_offset < event_offset <= horizon_offset
    )
    if observed:
        observed_offset = float(event_offset)
    else:
        observed_offset = min(censor_offset, horizon_offset)
    if observed_offset <= prediction_offset:
        return None

    return {
        **base_row,
        "prediction_offset_minutes": f"{prediction_offset:.6f}",
        "event_offset_minutes": f"{float(event_offset):.6f}" if observed else "",
        "censor_offset_minutes": f"{censor_offset:.6f}",
        "time_to_event": f"{(observed_offset - prediction_offset) / 1_440:.6f}",
        "event_observed": int(observed),
        "horizon_days": f"{horizon_days:.6f}",
        "time_unit": "day",
    }


def build_split(
    cohorts: dict[int, dict[str, Any]],
    samples: Sequence[dict[str, Any]],
    split: str,
) -> dict[str, list[dict[str, Any]]]:
    """Build mortality and ICU-discharge survival rows for one split."""
    samples_by_stay: dict[int, list[dict[str, Any]]] = {}
    for sample in samples:
        if sample.get("task_name") not in {
            "mortality",
            "long_term_mortality",
            "los_3day",
            "los_7day",
        }:
            continue
        samples_by_stay.setdefault(int(sample["icustay_id"]), []).append(sample)

    rows_by_task: dict[str, list[dict[str, Any]]] = {
        "Time_to_Mortality": [],
        "Time_to_ICU_Discharge": [],
    }
    for stay_id, stay_samples in tqdm(
        samples_by_stay.items(), desc=f"Generating eICU TTE {split}", unit="stay"
    ):
        cohort = cohorts.get(stay_id)
        if cohort is None:
            continue
        sample = stay_samples[0]
        source_tasks = {str(record["task_name"]) for record in stay_samples}
        prediction_offset = (
            float(sample.get("obs_hours", 12)) + float(sample.get("gap_hours", 0))
        ) * 60
        icu_discharge_offset = float(cohort["OUTTIME"])
        hospital_discharge_offset = float(cohort.get("DISCHTIME", icu_discharge_offset))
        base_row = {
            "icustay_id": stay_id,
            "patient_id": sample.get("patient_id", ""),
            "label": "tte",
            "split": split,
            "obs_hours": sample.get("obs_hours", ""),
            "gap_hours": sample.get("gap_hours", ""),
            "pred_hours": sample.get("pred_hours", ""),
        }

        if source_tasks & {"mortality", "long_term_mortality"}:
            death = _is_death(cohort)
            row = _duration_row(
                {
                    **base_row,
                    "task_name": "Time_to_Mortality",
                    "source_binary_task": "mortality+long_term_mortality",
                },
                prediction_offset=prediction_offset,
                event_offset=hospital_discharge_offset if death else None,
                censor_offset=hospital_discharge_offset,
                event_observed=death,
                horizon_days=14.0,
            )
            if row is not None:
                rows_by_task["Time_to_Mortality"].append(row)

        if source_tasks & {"los_3day", "los_7day"}:
            horizon_days = max(7.0 - prediction_offset / 1_440, 1.0)
            row = _duration_row(
                {
                    **base_row,
                    "task_name": "Time_to_ICU_Discharge",
                    "source_binary_task": "los_3day+los_7day",
                },
                prediction_offset=prediction_offset,
                event_offset=icu_discharge_offset,
                censor_offset=icu_discharge_offset,
                event_observed=True,
                horizon_days=horizon_days,
            )
            if row is not None:
                rows_by_task["Time_to_ICU_Discharge"].append(row)
    return rows_by_task


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate eICU time-to-event indexes.")
    parser.add_argument("--cohorts-path", type=Path, required=True)
    parser.add_argument("--sample-info-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.cohorts_path.is_file():
        raise FileNotFoundError(f"Cohort file not found: {args.cohorts_path}")
    cohort_frame = pd.read_csv(args.cohorts_path, low_memory=False)
    required_columns = {
        "patientunitstayid",
        "OUTTIME",
        "DISCHTIME",
        "IN_ICU_MORTALITY",
        "HOS_DISCHARGE_LOCATION",
    }
    missing_columns = sorted(required_columns - set(cohort_frame.columns))
    if missing_columns:
        raise ValueError(f"Cohort is missing required columns: {missing_columns}")
    cohorts = cohort_frame.set_index("patientunitstayid").to_dict(orient="index")

    for split in args.splits or ("train", "val", "test"):
        samples = _read_json(args.sample_info_dir / f"sample_info_{split}.json")
        rows_by_task = build_split(cohorts, samples, split)
        for task_name, rows in rows_by_task.items():
            output_path = args.output_dir / split / f"{task_name}.csv"
            _write_csv(rows, output_path)
            logger.info("Saved %d %s/%s samples", len(rows), split, task_name)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
