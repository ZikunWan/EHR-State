"""Build MIMIC-IV clinical caches from native Timeline blocks and fixed task splits.

Patient token order follows the existing encoder. Task ranges identify inclusive
positions in that encoded patient sequence, after block and time filtering.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, TRAIN_CONFIG, load_paths
from ehr_state.datasets.mimic_iv.dataset import (
    TimelineBlock,
    build_timeline_rows,
    event_available_time,
    read_patient_timeline,
    timeline_block_ranges,
)
from ehr_state.datasets.mimic_iv.event_context import age_at_time, event_context
from ehr_state.datasets.mimic_iv.event_mapping import MIMICIVStringConvertor
from ehr_state.datasets.mimic_iv.task_info import TASK_INFO

# Matches the classification ID in the encoded task-cache contract.
TASK_CLASSIFICATION = 0
EXCLUDED_BLOCKS = {"diagnosis", "diagnoses_icd", "edstays", "icustays"}
MEASUREMENT_BLOCKS = {"labevents", "chartevents", "outputevents"}
TASK_NAMES = tuple(sorted(TASK_INFO))
ED_HOSPITALIZATION_TASK_ID = TASK_NAMES.index("ED_Hospitalization")


SPLITS = {"train": "train", "val": "validation", "test": "test"}
TOKEN_SCHEMA = pa.schema(
    [
        (name, pa.string())
        for name in (
            "dataset",
            "subject_id",
            "encounter_id",
            "stay_id",
            "sequence_id",
            "split",
        )
    ]
    + [
        ("time", pa.timestamp("us")),
        ("time_offset_minutes", pa.float64()),
        ("token_id", pa.int32()),
        ("numeric_value", pa.float64()),
        ("category", pa.string()),
        ("source_order", pa.int64()),
        ("source_event_type", pa.string()),
        ("timeline_block_index", pa.int32()),
        ("available_time", pa.timestamp("us")),
    ]
)

_TOKENS: dict[tuple[str, str, str], int] = {}
_BINS: dict[tuple[str, str], list[float]] = {}
_PATIENT_TOKENS_DIR: str
_TIMELINE: str
_CONVERTER: MIMICIVStringConvertor
_PATIENT_SPLITS: dict[str, str]
_TIMELINE_SIGNATURES: dict[str, list[int]]


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).split())


def _initialize_patient_encoder(
    vocabulary: str,
    bins: str,
    tokens_dir: str,
    timeline: str,
    raw: str,
    splits: dict[str, str],
    timeline_signatures: dict[str, list[int]],
) -> None:
    global _TOKENS, _BINS, _PATIENT_TOKENS_DIR, _TIMELINE, _CONVERTER
    global _PATIENT_SPLITS, _TIMELINE_SIGNATURES
    with open(os.fspath(vocabulary), newline="") as handle:
        _TOKENS = {
            (row["code"], row["value_token"], row["unit"]): int(row["id"])
            for row in csv.DictReader(handle)
        }
    with open(bins, encoding="utf-8") as file:
        _BINS = {(row["code"], row["unit"]): row["edges"] for row in json.load(file)}
    _PATIENT_TOKENS_DIR = tokens_dir
    _TIMELINE = timeline
    _CONVERTER = MIMICIVStringConvertor(raw)
    _PATIENT_SPLITS = splits
    _TIMELINE_SIGNATURES = timeline_signatures


def _event_token(code: str, unit: str, numeric, text: str) -> int:
    if pd.notna(numeric):
        edges = _BINS.get((code, unit))
        value = "[Q_UNK]" if edges is None else f"[Q{bisect.bisect_left(edges, float(numeric))}]"
    else:
        value = text or "[NONE]"
    return _TOKENS.get((code, value, unit), 1)


def _source_text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _timeline_origins(
    blocks: list[TimelineBlock], patient: pd.DataFrame
) -> tuple[list[int], list[datetime | None]]:
    """Recover verified source blocks and flag extra legacy infusion-rate rows."""
    expected = []
    for block_index, block in enumerate(blocks):
        source = block["file_name"]
        if source in EXCLUDED_BLOCKS:
            continue
        for item in block["items"]:
            clock, admission = event_context(source, item)
            if source in MEASUREMENT_BLOCKS:
                mapped = _CONVERTER.map_event_items(source, [item])[0]
                description = _source_text(mapped.get("item_name"))
                values = (_source_text(item.get(key)) for key in ("valuenum", "value"))
                value = next(
                    (text for text in values if text.lower() not in {"", "nan", "none"}), None
                )
                if not description or value is None:
                    continue
                extracted = [(description, value, _source_text(item.get("itemid")))]
            else:
                atomic = {"file_name": source, "items": [item]}
                extracted = [
                    (_source_text(row["Item"]), _source_text(row["Value"]), "")
                    for row in build_timeline_rows(atomic, _CONVERTER)
                ]
            available = event_available_time(clock, item) if clock is not None else None
            origin = -1 if source == "patients" else block_index
            rate = _source_text(item.get("rate")) if source == "inputevents" else ""
            for description, value, itemid in extracted:
                key = (source, admission, clock, description, value, itemid)
                expected.append((key, origin, available))
                if description.endswith("_Amount") and rate.lower() not in {"", "nan", "none"}:
                    rate_key = (
                        source,
                        admission,
                        clock,
                        description.removesuffix("_Amount") + "_Rate",
                        rate,
                        itemid,
                    )
                    expected.append((rate_key, -2, available))

    columns = ["source_event_type", "encounter_id", "time", "description", "raw_value", "itemid"]
    recorded = [
        (source, admission, None if pd.isna(clock) else clock, description, value, itemid)
        for source, admission, clock, description, value, itemid in patient[columns].itertuples(
            index=False, name=None
        )
    ]
    if not np.array_equal(patient.source_order.to_numpy(), np.arange(len(patient))):
        raise ValueError("Native layer-1 source order is incomplete")
    canonical = [row for row in expected if row[1] != -2]
    if recorded == [row[0] for row in canonical]:
        chosen = canonical
    elif recorded == [row[0] for row in expected]:
        chosen = expected
    else:
        raise ValueError("Grouped Timeline events do not match the ordered native layer-1 records")
    return [row[1] for row in chosen], [row[2] for row in chosen]


def _encode_patient_shard(source_name: str) -> tuple[list[dict], str, list[int]]:
    source = os.fspath(source_name)
    target = os.path.join(_PATIENT_TOKENS_DIR, "events", os.path.basename(source))

    with pq.ParquetFile(source) as parquet:
        schema = parquet.schema_arrow
        columns = [
            "subject_id",
            "source_event_type",
            "encounter_id",
            "description",
            "raw_value",
            "itemid",
            "time",
            "code",
            "numeric_value",
            "text_value",
            "unit",
            "category",
            "source_order",
            "anchor_year",
        ]
        has_block_origins = {"timeline_block_index", "available_time"}.issubset(schema.names)
        source_signatures = {}
        if has_block_origins:
            columns += ["timeline_block_index", "available_time"]
            manifest = json.loads(schema.metadata[b"cache"])
            source_signatures = {
                os.path.basename(path): [size, mtime] for path, size, mtime in manifest["files"]
            }
        frame = parquet.read(columns=columns).to_pandas()
    encoded, index_rows = [], []
    for subject, patient in frame.groupby("subject_id", sort=False):
        if subject not in _PATIENT_SPLITS:
            continue
        patient = patient.sort_values("source_order", kind="stable").copy()
        name = f"{subject}.parquet"
        path = os.path.join(_TIMELINE, name)
        recorded = _TIMELINE_SIGNATURES.get(name)
        info = os.stat(path)
        signature = [info.st_size, info.st_mtime_ns]
        if recorded is not None and recorded != signature:
            raise ValueError(f"{os.path.basename(source)}: Timeline changed since step 4")
        blocks = read_patient_timeline(path)
        if has_block_origins:
            if (
                source_signatures.get(name) != signature
                or not patient.timeline_block_index.between(-1, len(blocks) - 1).all()
            ):
                raise ValueError(f"{os.path.basename(source)}: invalid native block provenance")
        else:
            try:
                origins, available = _timeline_origins(blocks, patient)
            except ValueError as error:
                raise ValueError(
                    f"{os.path.basename(source)}: cannot verify native block alignment"
                ) from error
            patient["timeline_block_index"] = origins
            patient["available_time"] = pd.to_datetime(available)
            patient = patient.loc[patient.timeline_block_index.ne(-2)].copy()
        clinical_times = patient.loc[patient["time"].notna(), "time"]
        if clinical_times.empty:
            continue
        first = clinical_times.min()
        split = _PATIENT_SPLITS[subject]
        demographic = patient["source_event_type"].eq("patients")
        patient.loc[demographic, "time"] = first
        patient.loc[demographic, "available_time"] = first
        age = demographic & patient["description"].eq("Age") & patient["numeric_value"].notna()
        for row in patient.index[age]:
            patient.at[row, "numeric_value"] = age_at_time(
                patient.at[row, "numeric_value"], patient.at[row, "anchor_year"], first
            )
        patient = patient.loc[patient["time"].notna()].sort_values(
            ["time", "source_order"], kind="stable"
        )
        start = len(encoded)
        sequence_id = f"mimic_iv:patient:{subject}"
        for position, (_, event) in enumerate(patient.iterrows()):
            code = _text(event["code"])
            unit = _text(event["unit"])
            numeric = (
                float(event["numeric_value"]) if pd.notna(event["numeric_value"]) else math.nan
            )
            encoded.append(
                {
                    "dataset": "mimic_iv",
                    "subject_id": str(subject),
                    "encounter_id": event["encounter_id"],
                    "stay_id": "",
                    "sequence_id": sequence_id,
                    "split": split,
                    "time": event["time"],
                    "time_offset_minutes": (event["time"] - first).total_seconds() / 60,
                    "token_id": _event_token(code, unit, numeric, _text(event["text_value"])),
                    "numeric_value": numeric,
                    "category": _text(event["category"]),
                    "source_order": position,
                    "source_event_type": event["source_event_type"],
                    "timeline_block_index": int(event["timeline_block_index"]),
                    "available_time": event["available_time"],
                }
            )
        index_rows.append(
            {
                "sequence_id": sequence_id,
                "dataset": "mimic_iv",
                "subject_id": str(subject),
                "split": split,
                "encounter_id": "",
                "stay_id": "",
                "file": f"events/{os.path.basename(source)}",
                "row_start": start,
                "row_count": len(patient),
                "initial_count": int((patient["time"] == first).sum()),
                "block_count": len(blocks),
                "step4_verified": recorded is not None,
            }
        )

    shard = f"events/{os.path.basename(source)}"
    if not index_rows:
        return [], shard, []
    pq.write_table(pa.Table.from_pylist(encoded, schema=TOKEN_SCHEMA), target, compression="zstd")
    info = os.stat(target)
    return index_rows, shard, [info.st_size, info.st_mtime_ns]


def build_patient_cache(
    paths: dict[str, str],
    splits: dict[str, str],
    timeline_signatures: dict[str, list[int]],
    workers: int,
) -> str:
    output_root, ntp_sequence_dir = paths["downstream"], paths["ntp_adapter"]
    adapter_dir = os.path.join(output_root, "adapter")
    complete = os.path.join(adapter_dir, "complete.json")
    joint = os.path.dirname(ntp_sequence_dir)
    events = os.path.join(joint, "events")
    sources = sorted(
        os.path.join(events, name)
        for name in os.listdir(events)
        if name.startswith("mimic_iv.") and name.endswith(".parquet")
    )
    if not sources:
        raise FileNotFoundError(f"No standardized MIMIC-IV shards found under {events}")
    tokens_dir = os.path.join(output_root, "tokens")
    os.makedirs(os.path.join(tokens_dir, "events"))
    vocabulary = paths["token_dictionary"]
    bins = os.path.join(joint, "tokens", "numeric_bins.json")

    records, signatures = [], {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_patient_encoder,
        initargs=(
            vocabulary,
            bins,
            tokens_dir,
            paths["timeline"],
            paths["raw"],
            splits,
            timeline_signatures,
        ),
    ) as pool:
        for rows, filename, signature in tqdm(
            pool.map(_encode_patient_shard, map(str, sources), chunksize=1),
            total=len(sources),
            desc="MIMIC-IV patient sequences",
            unit="shard",
        ):
            records.extend(rows)
            if rows:
                signatures[filename] = signature

    if not records:
        raise ValueError("No encoded patients in the supplied split")
    os.makedirs(adapter_dir)
    index_path = os.path.join(adapter_dir, "sequence_index.csv")
    with open(index_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    source = os.path.join(ntp_sequence_dir, "adapter.pt")
    adapter = torch.load(source, map_location="cpu", weights_only=False)
    adapter["metadata"] = dict(
        adapter["metadata"],
        sequence_granularity="patient",
        time_unit="days",
        time_origin="mimic_anchor_age",
        source_index_kind="patient_sequence_row",
    )
    adapter["shard_signatures"] = signatures
    torch.save(adapter, os.path.join(adapter_dir, "adapter.pt"))
    with open(complete, "w", encoding="utf-8") as file:
        json.dump({"format": "ehr_state.sharded_ntp.v1", "sequences": len(records)}, file)
    return adapter_dir


def _patient_splits(directory: str) -> dict[str, str]:
    splits = {}
    for split in SPLITS:
        frame = pd.read_csv(os.path.join(directory, split + ".csv"), dtype=str)
        column = "subject_id" if "subject_id" in frame else "patient_id"
        for subject in frame[column]:
            if pd.isna(subject) or subject in splits:
                raise ValueError("Patient split contains an empty or duplicate identifier")
            splits[subject] = split
    return splits


def _task_samples(directory: str, split: str, samples_index: pd.DataFrame) -> pd.DataFrame:
    fields = {
        "subject_id",
        "hadm_id",
        "prediction_time",
        "context_ranges",
        "input_start_time",
        "target",
    }
    required = fields - {"input_start_time"}
    frames = []
    for task_id, task in enumerate(TASK_NAMES):
        frame = pd.read_csv(
            os.path.join(directory, split, task + ".csv"),
            usecols=lambda name: name in fields,
            dtype={"subject_id": str, "hadm_id": str},
            keep_default_na=False,
        )
        if not required.issubset(frame):
            raise ValueError(f"{task}: missing fields {sorted(required - set(frame))}")
        if task.startswith("Readmission_") and not frame.empty:
            if "input_start_time" not in frame or frame["input_start_time"].eq("").any():
                raise ValueError(f"{task}: missing lower input time bound")
        frame["task_id"] = task_id
        frames.append(frame)
    samples = pd.concat(frames, ignore_index=True)
    samples = samples.join(samples_index, on="subject_id", validate="many_to_one")
    if not samples["split"].eq(split).all():
        raise ValueError(f"{split}: task patients are missing or outside their fixed split")
    if not samples["step4_verified"].all():
        raise ValueError(f"{split}: task patients are absent from the step 4 Timeline manifest")
    if not samples["target"].isin([0, 1]).all():
        raise ValueError(f"{split}: expected numeric binary targets")
    samples["cutoff_time_ns"] = pd.to_datetime(samples["prediction_time"], format="mixed").astype(
        "int64"
    )
    if samples["cutoff_time_ns"].eq(np.iinfo(np.int64).min).any():
        raise ValueError(f"{split}: sample missing a prediction time")
    starts = samples.get("input_start_time", pd.Series(index=samples.index, dtype=str))
    samples["start_time_ns"] = pd.to_datetime(starts, format="mixed").astype("int64")
    if samples["start_time_ns"].ge(samples["cutoff_time_ns"]).any():
        raise ValueError(f"{split}: input time window must end after it begins")
    return samples


def _allowed_positions(
    blocks: np.ndarray,
    occur: np.ndarray,
    available: np.ndarray,
    admissions: np.ndarray,
    admission_events: np.ndarray,
    ranges: list[tuple[int, int]],
    cutoff: int,
    start: int,
    hadm: str,
    *,
    mask_admissions: bool,
) -> np.ndarray:
    selected = np.zeros(len(blocks), dtype=bool)
    for left, right in ranges:
        selected |= (blocks >= left) & (blocks < right)
    selected &= available != np.iinfo(np.int64).min
    if start != np.iinfo(np.int64).min:
        selected &= (admissions == hadm) & (occur >= start) & (available < cutoff)
    else:
        selected &= available <= cutoff
    if mask_admissions and hadm:
        selected &= ~(admission_events & (admissions == hadm))
    # Keep the existing age/gender tokens only when the sample has clinical input.
    if selected.any():
        selected |= (blocks == -1) & (occur <= cutoff)
    return np.flatnonzero(selected)


def _format_positions(positions: np.ndarray) -> str:
    cuts = np.flatnonzero(np.diff(positions) != 1) + 1
    return ";".join(
        str(rows[0]) if len(rows) == 1 else f"{rows[0]}-{rows[-1]}"
        for rows in np.split(positions, cuts)
    )


def _split_payload(
    samples: pd.DataFrame, tokens_dir: str, split: str
) -> tuple[dict, dict[str, int]]:
    ranges = np.full(len(samples), "", dtype=object)
    lengths = np.zeros(len(samples), dtype=np.int32)
    samples = samples.assign(mask_admissions=samples["task_id"].eq(ED_HOSPITALIZATION_TASK_ID))
    for filename, group in tqdm(samples.groupby("file", sort=False), desc=f"Indexing {split}"):
        table = pq.read_table(
            os.path.join(tokens_dir, filename),
            columns=[
                "timeline_block_index",
                "time",
                "available_time",
                "encounter_id",
                "source_event_type",
            ],
        )
        block_indices = table["timeline_block_index"].to_numpy()
        times = table["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        availability = table["available_time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        admissions = table["encounter_id"].to_numpy()
        admission_events = table["source_event_type"].to_numpy() == "admissions"
        for _, group_rows in group.groupby("sequence_index", sort=False):
            first = group_rows.iloc[0]
            window = slice(first.row_start, first.row_start + first.row_count)
            for key, equivalent in group_rows.groupby(
                ["context_ranges", "cutoff_time_ns", "start_time_ns", "hadm_id", "mask_admissions"],
                sort=False,
            ):
                context, cutoff, start, hadm, mask_admissions = key
                blocks = timeline_block_ranges(context, first.block_count)
                positions = _allowed_positions(
                    block_indices[window],
                    times[window],
                    availability[window],
                    admissions[window],
                    admission_events[window],
                    blocks,
                    cutoff,
                    start,
                    hadm,
                    mask_admissions=mask_admissions,
                )
                if len(positions):
                    ranges[equivalent.index] = _format_positions(positions)
                    lengths[equivalent.index] = len(positions)
    keep = lengths > 0
    if len(samples) and not keep.any():
        raise ValueError(f"{split}: every requested sample has empty clinical history")
    columns = {
        "sequence_index": samples.loc[keep, "sequence_index"].to_numpy(dtype=np.int32),
        "sample_length": lengths[keep],
        "cutoff_time_ns": samples.loc[keep, "cutoff_time_ns"].to_numpy(dtype=np.int64),
        "cutoff_hours": np.full(keep.sum(), -1, dtype=np.float32),
        "input_idx_ranges": ranges[keep],
        "task_id": samples.loc[keep, "task_id"].to_numpy(dtype=np.int16),
        "label": samples.loc[keep, "target"].to_numpy(dtype=np.float32),
        "event_observed": np.zeros(keep.sum(), dtype=np.float32),
        "multilabel_mask": np.zeros(keep.sum(), dtype=np.uint32),
    }
    stats = {
        "input": len(samples),
        "retained": int(keep.sum()),
        "empty_history": int((~keep).sum()),
    }
    return {
        "columns": columns,
        "task_types": [TASK_CLASSIFICATION] * len(TASK_NAMES),
        "task_output_counts": [2] * len(TASK_NAMES),
    }, stats


def build(paths: dict[str, str], workers: int) -> str:
    """Write a versioned clinical task cache and its patient sequence adapter."""
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    splits = _patient_splits(paths["splits"])
    manifest_path = os.path.join(paths["work"], "task_samples", "sample_info_complete.json")
    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)
    timeline_signatures = manifest["run"]["input_signature"]["sources"]
    os.makedirs(paths["downstream"], exist_ok=False)
    adapter_dir = build_patient_cache(paths, splits, timeline_signatures, workers)
    index = pd.read_csv(os.path.join(adapter_dir, "sequence_index.csv"), dtype={"subject_id": str})
    index = index.assign(sequence_index=np.arange(len(index))).set_index(
        "subject_id", verify_integrity=True
    )
    adapter = torch.load(
        os.path.join(adapter_dir, "adapter.pt"), map_location="cpu", weights_only=False
    )
    metadata = dict(
        adapter["metadata"],
        task_specs=[
            {
                "name": name,
                "type": "classification",
                "label_values": [0, 1],
                "prototype_keys": [f"{name}:0", f"{name}:1"],
                "binary": True,
            }
            for name in TASK_NAMES
        ],
        candidate_vocab={},
        benchmark="ehr_bench",
        global_sequence_index=True,
        sequence_cache="adapter",
        sample_range_version="mimic_iv.clinical_ranges.v2",
    )
    payload = {"metadata": metadata}
    stats = {}
    tokens_dir = os.path.join(paths["downstream"], "tokens")
    for source, target in SPLITS.items():
        samples = _task_samples(paths["tasks"], source, index)
        payload[target], stats[target] = _split_payload(samples, tokens_dir, source)
        print(f"{source}: {stats[target]}", flush=True)
    output = os.path.join(paths["downstream"], "task_samples.pt")
    torch.save(payload, output)
    with open(os.path.join(paths["downstream"], "complete.json"), "w", encoding="utf-8") as file:
        json.dump({"format": metadata["sample_range_version"], "splits": stats}, file, indent=2)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["mimic_iv"])
    parser.add_argument("--train-config", default=TRAIN_CONFIG)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    paths = load_paths(args.config, "mimic_iv")
    paths["token_dictionary"] = load_paths(args.train_config, "joint_timeline")["token_dictionary"]
    print(build(paths, args.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
