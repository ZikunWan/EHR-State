"""Generate canonical ICU-stay Timelines from GenHPF's eICU event tables.

GenHPF's table and field semantics are retained, while the full stay is kept so
pretraining and downstream tasks can apply different observation cutoffs.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from ehr_state.config import DATA_CONFIGS, TRAIN_CONFIG, load_paths

logger = logging.getLogger(__name__)

type Event = dict[str, Any]
type CatalogIndex = dict[tuple[str, str], tuple[str, str]]


@dataclass(frozen=True)
class SourceSpec:
    """Raw eICU table and the fields excluded by GenHPF all-features mode."""

    name: str
    time_column: str
    item_column: str
    value_column: str
    unit_columns: tuple[str, ...]
    category: str
    required_columns: tuple[str, ...]
    excluded_columns: tuple[str, ...]


source_specs = (
    SourceSpec(
        name="lab",
        time_column="labresultoffset",
        item_column="labname",
        value_column="labresult",
        unit_columns=("labmeasurenamesystem", "labmeasurenameinterface"),
        category="measurement",
        required_columns=(
            "labid",
            "patientunitstayid",
            "labresultoffset",
            "labtypeid",
            "labname",
            "labresult",
            "labresulttext",
            "labmeasurenamesystem",
            "labmeasurenameinterface",
            "labresultrevisedoffset",
        ),
        excluded_columns=("labid", "labresultrevisedoffset"),
    ),
    SourceSpec(
        name="medication",
        time_column="drugstartoffset",
        item_column="drugname",
        value_column="dosage",
        unit_columns=(),
        category="drug_exposure",
        required_columns=(
            "medicationid",
            "patientunitstayid",
            "drugorderoffset",
            "drugstartoffset",
            "drugivadmixture",
            "drugordercancelled",
            "drugname",
            "drughiclseqno",
            "dosage",
            "routeadmin",
            "frequency",
            "loadingdose",
            "prn",
            "drugstopoffset",
            "gtc",
        ),
        excluded_columns=(
            "drugorderoffset",
            "drugstopoffset",
            "medicationid",
            "gtc",
            "drughiclseqno",
            "drugordercancelled",
        ),
    ),
    SourceSpec(
        name="infusionDrug",
        time_column="infusionoffset",
        item_column="drugname",
        value_column="drugrate",
        unit_columns=(),
        category="drug_exposure",
        required_columns=(
            "infusiondrugid",
            "patientunitstayid",
            "infusionoffset",
            "drugname",
            "drugrate",
            "infusionrate",
            "drugamount",
            "volumeoffluid",
            "patientweight",
        ),
        excluded_columns=("infusiondrugid",),
    ),
)


def _raw_table_path(raw_dir: str, table_name: str) -> str:
    compressed_path = os.path.join(raw_dir, f"{table_name}.csv.gz")
    plain_path = os.path.join(raw_dir, f"{table_name}.csv")
    if os.path.isfile(compressed_path):
        return compressed_path
    if os.path.isfile(plain_path):
        return plain_path
    raise FileNotFoundError(f"Required eICU table not found: {compressed_path} or {plain_path}")


def _file_signature(path: str) -> dict[str, Any]:
    stat = os.stat(path)
    return {
        "path": os.path.realpath(path),
        "size": stat.st_size,
        "modified_time_ns": stat.st_mtime_ns,
    }


def _clean_value(value: Any) -> Any:
    """Convert pandas scalars while retaining missing values as JSON null."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        return value.replace("\u00a0", " ")
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def _clean_text(value: Any) -> str:
    cleaned = _clean_value(value)
    if cleaned is None:
        return ""
    return " ".join(str(cleaned).split())


def _catalog_key(description: Any, unit: Any) -> tuple[str, str]:
    return _clean_text(description).casefold(), _clean_text(unit).casefold()


def _infusion_rate_unit(description: str) -> str:
    """Read only an explicit terminal drug-rate unit; retain the source item."""
    match = re.search(r"\(([^()]*)\)\s*$", description)
    if not match:
        return ""
    unit = match.group(1).strip().casefold()
    if unit == "ml/hr":
        return "mL/hr"
    if unit == "nanograms/kg/min":
        return "ng/kg/min"
    if re.fullmatch(r"(?:mg|mcg|units)(?:/kg)?/(?:hr|min)", unit):
        return unit
    return ""


def _load_catalog(path: str) -> CatalogIndex:
    """Index one code per description/unit; reject conflicting catalog rows."""
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as handle:
            frame = pd.DataFrame(json.load(handle)["eicu"]).fillna("")
    else:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required_columns = {"domain", "code", "raw_description", "unit"}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {missing_columns}")

    grouped: dict[tuple[str, str], dict[str, list[str]]] = {}
    for domain, code, description, unit in frame[
        ["domain", "code", "raw_description", "unit"]
    ].itertuples(index=False, name=None):
        key = _catalog_key(description, unit)
        if not key[0]:
            continue
        values = grouped.setdefault(key, {"codes": [], "categories": []})
        # A description-fallback code may itself contain a literal semicolon.
        normalized_code = str(code).strip()
        if normalized_code and normalized_code not in values["codes"]:
            values["codes"].append(normalized_code)
        category = _clean_text(domain)
        if category and category not in values["categories"]:
            values["categories"].append(category)

    index: CatalogIndex = {}
    for key, values in grouped.items():
        categories = values["categories"]
        if len(categories) > 1:
            raise ValueError(
                f"Catalog maps description={key[0]!r}, unit={key[1]!r} "
                f"to multiple categories: {categories}"
            )
        codes = values["codes"]
        if len(codes) > 1:
            raise ValueError(
                f"Catalog maps description={key[0]!r}, unit={key[1]!r} to multiple codes: {codes}"
            )
        index[key] = (codes[0] if codes else "", categories[0] if categories else "")
    return index


def _catalog_entry(
    catalog: CatalogIndex,
    description: str,
    unit: str,
    default_category: str,
) -> tuple[str, str]:
    code, category = catalog.get(_catalog_key(description, unit), ("", ""))
    if not code and unit:
        code, fallback_category = catalog.get(_catalog_key(description, ""), ("", ""))
        category = category or fallback_category
    return code or description, category or default_category


def _stay_id(value: Any) -> str:
    number = pd.to_numeric(value, errors="raise")
    if pd.isna(number) or float(number) != int(number):
        raise ValueError(f"patientunitstayid must be integer-like: {value!r}")
    return str(int(number))


def _read_manifest(path: str) -> dict[str, Any] | None:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as input_file:
        payload = json.load(input_file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _write_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs((os.path.dirname(path) or "."), exist_ok=True)
    temporary_path = os.fspath(path) + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, sort_keys=True)
        output_file.write("\n")
    os.replace(temporary_path, path)


def _event_records(frame: pd.DataFrame, spec: SourceSpec) -> Iterator[tuple[str, Event]]:
    feature_columns = [
        column
        for column in frame.columns
        if column not in {"patientunitstayid", spec.time_column, *spec.excluded_columns}
    ]
    for row in frame.itertuples(index=False):
        values = row._asdict()
        stay_id = _stay_id(values["patientunitstayid"])
        time_minutes = int(float(values[spec.time_column]))
        attributes = {
            column: cleaned
            for column in feature_columns
            if (cleaned := _clean_value(values[column])) is not None
        }
        yield (
            stay_id,
            {
                "time": time_minutes,
                "table": spec.name,
                "item": _clean_value(values[spec.item_column]),
                "attributes": attributes,
            },
        )


def _partition_source(
    spec: SourceSpec,
    raw_dir: str,
    patient_path: str,
    stay_end_times: dict[int, float],
    work_dir: str,
    *,
    chunk_size: int,
    overwrite: bool,
) -> tuple[int, int]:
    source_path = _raw_table_path(raw_dir, spec.name)
    source_dir = os.path.join(work_dir, spec.name)
    building_dir = os.path.join(work_dir, f".{spec.name}.building")
    manifest = {
        "format": "ehr_state.eicu_genhpf_source.v1",
        "source": spec.name,
        "time_column": spec.time_column,
        "item_column": spec.item_column,
        "excluded_columns": list(spec.excluded_columns),
        "raw_table": _file_signature(source_path),
        "patient_table": _file_signature(patient_path),
    }
    if os.path.exists(source_dir) and not overwrite:
        if _read_manifest(os.path.join(source_dir, "manifest.json")) == manifest:
            stay_count = sum(name.endswith(".jsonl") for name in os.listdir(source_dir))
            logger.info("Skipping completed %s source (%d stays)", spec.name, stay_count)
            return 0, stay_count
        raise FileExistsError(
            f"Existing source checkpoint does not match current inputs: {source_dir}. "
            "Use --overwrite to rebuild it."
        )
    if os.path.exists(building_dir):
        shutil.rmtree(building_dir)
    os.makedirs(building_dir)

    stay_ids = set(stay_end_times)
    event_count = 0
    reader = pd.read_csv(source_path, chunksize=chunk_size, low_memory=False)
    for chunk in tqdm(reader, desc=f"Processing {spec.name}", unit="chunk"):
        missing_columns = sorted(set(spec.required_columns) - set(chunk.columns))
        if missing_columns:
            raise ValueError(f"{source_path} is missing required columns: {missing_columns}")
        offsets = pd.to_numeric(chunk[spec.time_column], errors="coerce")
        end_times = chunk["patientunitstayid"].map(stay_end_times)
        selected = chunk[
            chunk["patientunitstayid"].isin(stay_ids) & offsets.ge(0) & offsets.le(end_times)
        ].copy()
        selected[spec.time_column] = offsets.loc[selected.index]
        grouped_events: dict[str, list[Event]] = {}
        for stay_id, event in _event_records(selected, spec):
            grouped_events.setdefault(stay_id, []).append(event)
        for stay_id, events in grouped_events.items():
            output_path = os.path.join(building_dir, f"{stay_id}.jsonl")
            with open(output_path, "a", encoding="utf-8") as output_file:
                for event in events:
                    output_file.write(json.dumps(event, ensure_ascii=False, allow_nan=False))
                    output_file.write("\n")
            event_count += len(events)

    _write_json(os.path.join(building_dir, "manifest.json"), manifest)
    if os.path.exists(source_dir):
        shutil.rmtree(source_dir)
    os.replace(building_dir, source_dir)
    stay_count = sum(name.endswith(".jsonl") for name in os.listdir(source_dir))
    logger.info("Processed %d %s events across %d stays", event_count, spec.name, stay_count)
    return event_count, stay_count


def _read_events(path: str) -> list[Event]:
    events: list[Event] = []
    with open(path, encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            if not isinstance(event, dict):
                raise ValueError(f"Expected a JSON object in {path} at line {line_number}")
            events.append(event)
    return events


def _timeline_rows(event: Event, catalog: CatalogIndex) -> list[dict[str, Any]]:
    table_name = str(event["table"])
    spec = next(spec for spec in source_specs if spec.name == table_name)
    attributes = event["attributes"]
    description = _clean_text(event.get("item"))
    unit = next(
        (
            cleaned
            for column in spec.unit_columns
            if (cleaned := _clean_text(attributes.get(column)))
        ),
        "",
    )
    if table_name == "infusionDrug" and not unit:
        unit = _infusion_rate_unit(description)
    code, category = _catalog_entry(catalog, description, unit, spec.category)
    rows: list[dict[str, Any]] = []
    if description:
        rows.append(
            {
                "time": int(event["time"]),
                "item": description,
                "code": code,
                "value": _clean_text(attributes.get(spec.value_column)),
                "unit": unit,
                "category": category,
            }
        )

    consumed_columns = {spec.item_column, spec.value_column}
    for column, value in attributes.items():
        if column in consumed_columns or not (cleaned_value := _clean_text(value)):
            continue
        rows.append(
            {
                "time": int(event["time"]),
                "item": column,
                "code": column,
                "value": cleaned_value,
                "unit": "",
                "category": spec.category,
            }
        )
    return rows


def _write_patient_events(
    stay_id: str,
    work_dir: str,
    output_dir: str,
    catalog: CatalogIndex,
) -> tuple[int, str]:
    events: list[Event] = []
    table_order = {spec.name: index for index, spec in enumerate(source_specs)}
    for spec in source_specs:
        source_path = os.path.join(work_dir, spec.name, f"{stay_id}.jsonl")
        if os.path.isfile(source_path):
            events.extend(_read_events(source_path))
    events.sort(key=lambda event: (int(event["time"]), table_order[str(event["table"])]))

    output_path = os.path.join(output_dir, f"{stay_id}.parquet")
    os.makedirs((os.path.dirname(output_path) or "."), exist_ok=True)
    temporary_path = os.path.splitext(output_path)[0] + ".tmp.parquet"
    records = [row for event in events for row in _timeline_rows(event, catalog)]
    frame = pd.DataFrame.from_records(
        records,
        columns=["time", "item", "code", "value", "unit", "category"],
    )
    try:
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, output_path)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary_path)
    return len(records), output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate GenHPF-style eICU events grouped by ICU stay."
    )
    parser.add_argument("--raw-dir")
    parser.add_argument("--config", default=DATA_CONFIGS["eicu"])
    parser.add_argument("--train-config", default=TRAIN_CONFIG)
    parser.add_argument("--catalog-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=500_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if None in (args.raw_dir, args.catalog_path, args.output_dir):
        paths = load_paths(args.config, "eicu")
        args.raw_dir = args.raw_dir or paths["raw"]
        args.catalog_path = args.catalog_path or load_paths(args.train_config, "joint_timeline")["catalog"]
        args.output_dir = args.output_dir or paths["timeline"]
    if os.path.exists(args.output_dir) and not args.overwrite:
        raise FileExistsError(args.output_dir)
    if args.num_workers < 1 or args.chunk_size < 1:
        raise ValueError("--num-workers and --chunk-size must be positive")
    patient_path = _raw_table_path(args.raw_dir, "patient")
    required_columns = {
        "patientunitstayid",
        "patienthealthsystemstayid",
        "uniquepid",
        "unitdischargeoffset",
    }
    stays = pd.read_csv(patient_path, usecols=list(required_columns), low_memory=False)
    missing_columns = sorted(required_columns - set(stays.columns))
    if missing_columns:
        raise ValueError(f"{patient_path} is missing required columns: {missing_columns}")
    if stays["patientunitstayid"].duplicated().any():
        raise ValueError(f"{patient_path} contains duplicate patientunitstayid values")
    end_times = pd.to_numeric(stays["unitdischargeoffset"], errors="coerce")
    if end_times.isna().any():
        raise ValueError(f"{patient_path} contains missing unitdischargeoffset values")
    stay_end_times = dict(zip(stays["patientunitstayid"], end_times, strict=True))
    catalog = _load_catalog(args.catalog_path)

    work_dir = os.path.join(
        (os.path.dirname(args.output_dir) or "."), f".{os.path.basename(args.output_dir)}.work"
    )
    for spec in source_specs:
        _partition_source(
            spec,
            args.raw_dir,
            patient_path,
            stay_end_times,
            work_dir,
            chunk_size=args.chunk_size,
            overwrite=args.overwrite,
        )

    stay_ids = sorted((_stay_id(value) for value in stays["patientunitstayid"]), key=int)
    building_output_dir = os.path.join(
        (os.path.dirname(args.output_dir) or "."), f".{os.path.basename(args.output_dir)}.building"
    )
    if os.path.exists(building_output_dir):
        shutil.rmtree(building_output_dir)
    os.makedirs(building_output_dir)
    results = Parallel(n_jobs=args.num_workers)(
        delayed(_write_patient_events)(stay_id, work_dir, building_output_dir, catalog)
        for stay_id in tqdm(stay_ids, desc="Writing eICU patient events", unit="stay")
    )
    row_counts = {
        int(os.path.splitext(os.path.basename(path))[0]): row_count for row_count, path in results
    }
    stay_index = stays[
        [
            "patientunitstayid",
            "patienthealthsystemstayid",
            "uniquepid",
            "unitdischargeoffset",
        ]
    ].copy()
    stay_index["row_count"] = stay_index["patientunitstayid"].map(row_counts)
    stay_index.to_csv(os.path.join(building_output_dir, "stay_index.csv"), index=False)
    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)
    os.replace(building_output_dir, args.output_dir)
    logger.info(
        "Wrote %d Timeline rows for %d ICU stays to %s",
        sum(event_count for event_count, _ in results),
        len(results),
        args.output_dir,
    )
    logger.info(
        "Empty ICU-stay Timelines: %d", sum(row_count == 0 for row_count in row_counts.values())
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
