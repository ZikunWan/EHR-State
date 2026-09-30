"""Map eICU diagnosis strings to CCS level-one categories."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from importlib.resources import files
from pathlib import Path
from typing import BinaryIO

import pandas as pd

logger = logging.getLogger(__name__)


def _mapping_input(path: Path | None, file_name: str) -> Path | BinaryIO:
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"Diagnosis mapping file not found: {path}")
        return path
    return files("ehr_state.resources.eicu").joinpath(file_name).open("rb")


def load_ccs_mapping(path: Path | None = None) -> dict[str, int]:
    """Load ICD-9-CM to zero-indexed CCS level-one mappings."""
    mapping_input = _mapping_input(path, "ccs_multi_dx_tool_2015.csv")
    try:
        frame = pd.read_csv(mapping_input, dtype=str)
    finally:
        if not isinstance(mapping_input, Path):
            mapping_input.close()

    code_column = "'ICD-9-CM CODE'"
    category_column = "'CCS LVL 1'"
    missing_columns = sorted({code_column, category_column} - set(frame.columns))
    if missing_columns:
        raise ValueError(f"CCS mapping is missing columns: {missing_columns}")

    codes = frame[code_column].str.strip().str.strip("'").str.replace(".", "", regex=False)
    categories = (
        pd.to_numeric(frame[category_column].str.strip().str.strip("'"), errors="raise").astype(int)
        - 1
    )
    mapping = dict(zip(codes, categories, strict=True))
    logger.info("Loaded %d ICD-9 to CCS mappings", len(mapping))
    return mapping


def load_icd10_to_icd9_mapping(path: Path | None = None) -> dict[str, str]:
    """Load ICD-10-CM to ICD-9-CM General Equivalence Mappings."""
    mapping_input = _mapping_input(path, "icd10cmtoicd9gem.csv")
    try:
        frame = pd.read_csv(mapping_input, dtype=str)
    finally:
        if not isinstance(mapping_input, Path):
            mapping_input.close()
    missing_columns = sorted({"icd10cm", "icd9cm"} - set(frame.columns))
    if missing_columns:
        raise ValueError(f"GEM mapping is missing columns: {missing_columns}")

    icd10_codes = frame["icd10cm"].str.strip().str.replace(".", "", regex=False)
    icd9_codes = frame["icd9cm"].str.strip().str.replace(".", "", regex=False)
    mapping = dict(zip(icd10_codes, icd9_codes, strict=True))
    logger.info("Loaded %d ICD-10 to ICD-9 mappings", len(mapping))
    return mapping


def _normalize_codes(frame: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"diagnosisstring", "icd9code"}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Diagnosis table is missing columns: {missing_columns}")

    records = frame[["diagnosisstring", "icd9code"]].dropna().copy()
    records["diagnosisstring"] = records["diagnosisstring"].astype(str).str.strip()
    records["icd9code"] = records["icd9code"].astype(str).str.split(",")
    records = records.explode("icd9code", ignore_index=True)
    records["icd9code"] = (
        records["icd9code"].str.strip().str.replace(".", "", regex=False).str.upper()
    )
    return records[(records["diagnosisstring"] != "") & (records["icd9code"] != "")]


def _prefix_mappings(codes: set[str], icd10_to_icd9: dict[str, str]) -> dict[str, str]:
    """Infer a GEM mapping by the longest supported ICD-10 prefix."""
    requested_prefixes = {code[:length] for code in codes for length in range(1, len(code) + 1)}
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for icd10_code, icd9_code in icd10_to_icd9.items():
        for length in range(1, len(icd10_code) + 1):
            prefix = icd10_code[:length]
            if prefix in requested_prefixes:
                votes[prefix][icd9_code] += 1

    inferred: dict[str, str] = {}
    for code in codes:
        for length in range(len(code), 0, -1):
            prefix = code[:length]
            if prefix in icd10_to_icd9:
                inferred[code] = icd10_to_icd9[prefix]
                break
            if votes[prefix]:
                inferred[code] = votes[prefix].most_common(1)[0][0]
                break
    return inferred


def create_diagnosis_mapping(
    diagnosis_frame: pd.DataFrame,
    icd9_to_ccs: dict[str, int],
    icd10_to_icd9: dict[str, str],
) -> dict[str, int]:
    """Map diagnosis strings with ICD codes first and hierarchy fallback second."""
    records = _normalize_codes(diagnosis_frame)
    unknown_codes = set(records["icd9code"]) - set(icd9_to_ccs) - set(icd10_to_icd9)
    inferred_icd9 = _prefix_mappings(unknown_codes, icd10_to_icd9)

    diagnosis_to_ccs: dict[str, int] = {}
    conflicting_diagnoses: set[str] = set()
    for row in records.itertuples(index=False):
        diagnosis = str(row.diagnosisstring)
        code = str(row.icd9code)
        icd9_code = code if code in icd9_to_ccs else icd10_to_icd9.get(code)
        if icd9_code is None:
            icd9_code = inferred_icd9.get(code)
        category = icd9_to_ccs.get(icd9_code) if icd9_code is not None else None
        if category is None:
            continue
        if diagnosis in diagnosis_to_ccs and diagnosis_to_ccs[diagnosis] != category:
            conflicting_diagnoses.add(diagnosis)
        diagnosis_to_ccs[diagnosis] = category

    hierarchy_votes: dict[str, Counter[int]] = defaultdict(Counter)
    for diagnosis, category in diagnosis_to_ccs.items():
        parts = diagnosis.split("|")
        for length in range(2, len(parts) + 1):
            hierarchy_votes["|".join(parts[:length])][category] += 1

    all_diagnoses = {
        value.strip()
        for value in diagnosis_frame["diagnosisstring"].dropna().astype(str)
        if value.strip()
    }
    hierarchy_count = 0
    for diagnosis in sorted(all_diagnoses - set(diagnosis_to_ccs)):
        parts = diagnosis.split("|")
        for length in range(len(parts), 1, -1):
            votes = hierarchy_votes.get("|".join(parts[:length]))
            if votes:
                diagnosis_to_ccs[diagnosis] = votes.most_common(1)[0][0]
                hierarchy_count += 1
                break

    logger.info(
        "Mapped %d/%d diagnosis strings; %d used hierarchy fallback; %d had conflicting codes",
        len(diagnosis_to_ccs),
        len(all_diagnoses),
        hierarchy_count,
        len(conflicting_diagnoses),
    )
    return diagnosis_to_ccs


def add_diagnosis_labels(
    cohorts: pd.DataFrame,
    diagnosis_frame: pd.DataFrame,
    diagnosis_to_ccs: dict[str, int],
) -> pd.DataFrame:
    """Attach hospital-stay CCS labels while excluding the benchmark's rare class 14."""
    required_columns = {"patientunitstayid", "diagnosisstring"}
    missing_columns = sorted(required_columns - set(diagnosis_frame.columns))
    if missing_columns:
        raise ValueError(f"Diagnosis table is missing columns: {missing_columns}")

    hospital_key = "patienthealthsystemstayid"
    labels = diagnosis_frame[["patientunitstayid", "diagnosisstring"]].merge(
        cohorts[["patientunitstayid", hospital_key]], on="patientunitstayid", how="inner"
    )
    labels["diagnosis"] = labels["diagnosisstring"].map(diagnosis_to_ccs)
    labels = labels[labels["diagnosis"].notna() & labels["diagnosis"].ne(14)].copy()
    labels.loc[labels["diagnosis"] > 14, "diagnosis"] -= 1
    grouped = (
        labels.groupby(hospital_key)["diagnosis"]
        .agg(lambda values: sorted({int(value) for value in values}))
        .rename("diagnosis")
    )

    result = cohorts.merge(grouped, on=hospital_key, how="left")
    result["diagnosis"] = result["diagnosis"].apply(
        lambda value: value if isinstance(value, list) else []
    )
    logger.info(
        "Added diagnosis labels to %d/%d cohort stays",
        int(result["diagnosis"].map(bool).sum()),
        len(result),
    )
    return result
