"""Generate the adult eICU benchmark cohort from ``patient.csv``."""

from __future__ import annotations

import argparse
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def _patient_path(raw_dir: Path) -> Path:
    compressed_path = raw_dir / "patient.csv.gz"
    plain_path = raw_dir / "patient.csv"
    if compressed_path.is_file():
        return compressed_path
    if plain_path.is_file():
        return plain_path
    raise FileNotFoundError(
        f"Required eICU patient table not found: {compressed_path} or {plain_path}"
    )


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    frame.to_csv(temporary_path, index=False)
    shutil.copyfile(temporary_path, path)
    temporary_path.unlink()


def generate_cohorts(
    raw_dir: Path,
    *,
    minimum_age: int,
    maximum_age: int | None,
    observation_hours: int,
    gap_hours: int,
    first_icu_only: bool,
) -> pd.DataFrame:
    """Filter ICU stays and derive stable encounter-level benchmark fields."""
    input_path = _patient_path(raw_dir)
    required_columns = {
        "patientunitstayid",
        "patienthealthsystemstayid",
        "uniquepid",
        "age",
        "gender",
        "ethnicity",
        "unittype",
        "unitadmitsource",
        "unitvisitnumber",
        "unitdischargeoffset",
        "hospitaldischargeoffset",
        "unitdischargestatus",
        "hospitaldischargelocation",
    }
    stays = pd.read_csv(input_path, low_memory=False)
    missing_columns = sorted(required_columns - set(stays.columns))
    if missing_columns:
        raise ValueError(f"{input_path} is missing required columns: {missing_columns}")

    original_count = len(stays)
    # GenHPF retains eICU's deidentified oldest-age group as the sentinel 300.
    ages = stays["age"].replace("> 89", 300)
    stays["AGE"] = pd.to_numeric(ages, errors="coerce")
    stays["LOS"] = pd.to_numeric(stays["unitdischargeoffset"], errors="coerce") / 1_440
    stays["INTIME"] = 0
    stays["OUTTIME"] = pd.to_numeric(stays["unitdischargeoffset"], errors="coerce")
    stays["DISCHTIME"] = pd.to_numeric(stays["hospitaldischargeoffset"], errors="coerce")
    stays["IN_ICU_MORTALITY"] = stays["unitdischargestatus"].eq("Expired")

    discharge_locations = {
        "Home": "Home",
        "Death": "Death",
        "Rehabilitation": "Rehabilitation",
        "Skilled Nursing Facility": "Skilled Nursing Facility",
    }
    stays["HOS_DISCHARGE_LOCATION"] = (
        stays["hospitaldischargelocation"].map(discharge_locations).fillna("Other")
    )

    minimum_los_days = (observation_hours + gap_hours) / 24
    eligible = stays["LOS"].ge(minimum_los_days) & stays["AGE"].ge(minimum_age)
    if maximum_age is not None:
        eligible &= stays["AGE"].le(maximum_age)
    stays = stays[eligible].copy()
    stays["unitvisitnumber"] = pd.to_numeric(stays["unitvisitnumber"], errors="raise")
    stays = stays.sort_values(["patienthealthsystemstayid", "unitvisitnumber", "patientunitstayid"])

    last_icu_indices = stays.groupby("patienthealthsystemstayid")["unitvisitnumber"].idxmax()
    stays["readmission"] = 1
    stays.loc[last_icu_indices, "readmission"] = 0
    if first_icu_only:
        first_icu_indices = stays.groupby("patienthealthsystemstayid")["unitvisitnumber"].idxmin()
        stays = stays.loc[first_icu_indices].copy()

    output_columns = [
        "patientunitstayid",
        "patienthealthsystemstayid",
        "uniquepid",
        "age",
        "AGE",
        "gender",
        "ethnicity",
        "unittype",
        "unitadmitsource",
        "unitvisitnumber",
        "LOS",
        "INTIME",
        "OUTTIME",
        "DISCHTIME",
        "IN_ICU_MORTALITY",
        "HOS_DISCHARGE_LOCATION",
        "readmission",
    ]
    cohorts = stays[output_columns].reset_index(drop=True)
    logger.info(
        "Selected %d of %d ICU stays from %d unique patients",
        len(cohorts),
        original_count,
        cohorts["uniquepid"].nunique(),
    )
    return cohorts


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the eICU benchmark cohort.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--minimum-age", type=int, default=18)
    parser.add_argument("--maximum-age", type=int)
    parser.add_argument("--observation-hours", type=int, default=12)
    parser.add_argument("--gap-hours", type=int, default=12)
    parser.add_argument(
        "--first-icu-only",
        action="store_true",
        help="Keep only the first eligible ICU stay per hospitalization.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.minimum_age < 0 or (
        args.maximum_age is not None and args.maximum_age < args.minimum_age
    ):
        raise ValueError("Invalid age range")
    if args.observation_hours < 0 or args.gap_hours < 0:
        raise ValueError("Observation and gap hours must be non-negative")
    cohorts = generate_cohorts(
        args.raw_dir,
        minimum_age=args.minimum_age,
        maximum_age=args.maximum_age,
        observation_hours=args.observation_hours,
        gap_hours=args.gap_hours,
        first_icu_only=args.first_icu_only,
    )
    _write_csv(cohorts, args.output_path)
    logger.info("Saved eICU cohorts to %s", args.output_path)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
