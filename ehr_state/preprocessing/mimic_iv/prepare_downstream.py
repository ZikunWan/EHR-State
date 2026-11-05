"""Build EHR-Bench samples from local MIMIC-IV events and benchmark task metadata."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from ehr_state.datasets.mimic_iv.event_context import age_at_time
from ehr_state.datasets.mimic_iv.task_info import TASK_INFO
from ehr_state.models.objectives import TASK_CLASSIFICATION
from ehr_state.preprocessing.pretraining.prepare_auxiliary_caches import (
    _build_mts,
    _cutoff_lengths,
)
from ehr_state.utils import glob_paths, read_text, write_text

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
    ]
)

_TOKENS: dict[tuple[str, str, str], int] = {}
_BINS: dict[tuple[str, str], list[float]] = {}
_PATIENT_LAYER2: str | None = None


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).split())


def _initialize_patient_encoder(vocabulary: str, bins: str, layer2: str) -> None:
    global _TOKENS, _BINS, _PATIENT_LAYER2
    with open(os.fspath(vocabulary), newline="") as handle:
        _TOKENS = {
            (row["code"], row["value_token"], row["unit"]): int(row["id"])
            for row in csv.DictReader(handle)
        }
    _BINS = {
        (row["code"], row["unit"]): [float(value) for value in row["edges"]]
        for row in json.loads(read_text(os.fspath(bins)))
    }
    _PATIENT_LAYER2 = os.fspath(layer2)


def _event_token(code: str, unit: str, numeric, text: str) -> int:
    if pd.notna(numeric):
        edges = _BINS.get((code, unit))
        value = "[Q_UNK]" if edges is None else f"[Q{bisect.bisect_left(edges, float(numeric))}]"
    else:
        value = text or "[NONE]"
    return _TOKENS.get((code, value, unit), 1)


def _copy_from_temporary(temporary: str, target: str) -> None:
    shutil.copyfile(temporary, target)
    os.unlink(temporary)


def _encode_patient_shard(source_name: str) -> tuple[list[dict], str, list[int]]:
    assert _PATIENT_LAYER2 is not None
    source = os.fspath(source_name)
    target = os.path.join(_PATIENT_LAYER2, "events", os.path.basename(source))
    index_path = os.path.join(_PATIENT_LAYER2, "indices", f"{os.path.splitext(os.path.basename(source))[0]}.json")
    if os.path.exists(target) and os.path.exists(index_path):
        stat = os.stat(target)
        return (
            json.loads(read_text(index_path)),
            f"events/{os.path.basename(source)}",
            [
                stat.st_size,
                stat.st_mtime_ns,
            ],
        )

    frame = pq.read_table(
        source,
        columns=[
            "subject_id",
            "split",
            "source_event_type",
            "description",
            "time",
            "code",
            "numeric_value",
            "text_value",
            "unit",
            "category",
            "source_order",
            "anchor_year",
        ],
    ).to_pandas()
    encoded, index_rows = [], []
    for subject, patient in frame.groupby("subject_id", sort=False):
        patient = patient.copy()
        clinical_times = patient.loc[patient["time"].notna(), "time"]
        if clinical_times.empty:
            continue
        first = clinical_times.min()
        demographic = patient["source_event_type"].eq("patients")
        patient.loc[demographic, "time"] = first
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
                    "encounter_id": "",
                    "stay_id": "",
                    "sequence_id": sequence_id,
                    "split": _text(event["split"]),
                    "time": event["time"],
                    "time_offset_minutes": (event["time"] - first).total_seconds() / 60,
                    "token_id": _event_token(code, unit, numeric, _text(event["text_value"])),
                    "numeric_value": numeric,
                    "category": _text(event["category"]),
                    "source_order": position,
                }
            )
        index_rows.append(
            {
                "sequence_id": sequence_id,
                "dataset": "mimic_iv",
                "subject_id": str(subject),
                "split": _text(patient.iloc[0]["split"]),
                "encounter_id": "",
                "stay_id": "",
                "file": f"events/{os.path.basename(source)}",
                "row_start": start,
                "row_count": len(patient),
                "initial_count": int((patient["time"] == first).sum()),
            }
        )

    temporary = (os.path.splitext(target)[0] + ".tmp")
    pq.write_table(
        pa.Table.from_pylist(encoded, schema=TOKEN_SCHEMA), temporary, compression="zstd"
    )
    _copy_from_temporary(temporary, target)
    temporary_index = (os.path.splitext(index_path)[0] + ".tmp")
    write_text(temporary_index, json.dumps(index_rows))
    _copy_from_temporary(temporary_index, index_path)
    stat = os.stat(target)
    return index_rows, f"events/{os.path.basename(source)}", [stat.st_size, stat.st_mtime_ns]


def build_patient_cache(ntp_sequence_dir: str, output_root: str, workers: int) -> str:
    adapter_dir = os.path.join(output_root, "adapter")
    complete = os.path.join(adapter_dir, "complete.json")
    if os.path.exists(complete):
        return adapter_dir
    layer1 = os.path.join((os.path.dirname(ntp_sequence_dir) or "."), "layer1")
    sources = sorted(glob_paths(layer1, "mimic_iv.*.parquet"))
    if not sources:
        raise FileNotFoundError(f"No local MIMIC-IV layer-1 shards found under {layer1}")
    layer2 = os.path.join(output_root, "layer2")
    os.makedirs(os.path.join(layer2, "events"), exist_ok=True)
    os.makedirs(os.path.join(layer2, "indices"), exist_ok=True)
    vocabulary = os.path.join((os.path.dirname(ntp_sequence_dir) or "."), "layer2/token_dictionary.csv")
    bins = os.path.join((os.path.dirname(ntp_sequence_dir) or "."), "layer2/numeric_bins.json")

    records, signatures = [], {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_patient_encoder,
        initargs=(str(vocabulary), str(bins), str(layer2)),
    ) as pool:
        for rows, filename, signature in tqdm(
            pool.map(_encode_patient_shard, map(str, sources), chunksize=1),
            total=len(sources),
            desc="MIMIC-IV patient sequences",
            unit="shard",
        ):
            records.extend(rows)
            signatures[filename] = signature

    os.makedirs(adapter_dir, exist_ok=True)
    index_path = os.path.join(adapter_dir, "sequence_index.csv")
    temporary_index = (os.path.splitext(index_path)[0] + ".tmp")
    with open(temporary_index, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    _copy_from_temporary(temporary_index, index_path)

    adapter = torch.load(os.path.join(ntp_sequence_dir, "adapter.pt"), map_location="cpu", weights_only=False)
    adapter["metadata"] = dict(adapter["metadata"], sequence_granularity="patient")
    adapter["shard_signatures"] = signatures
    temporary_adapter = (os.path.splitext(os.path.join(adapter_dir, "adapter.pt"))[0] + ".tmp")
    torch.save(adapter, temporary_adapter)
    _copy_from_temporary(temporary_adapter, os.path.join(adapter_dir, "adapter.pt"))
    write_text(complete, json.dumps(
            {
                "format": "ehr_state.sharded_ntp.v1",
                "sequences": len(records),
                "source": os.path.realpath(layer1),
            },
            indent=2,
        )
        + "\n")
    return adapter_dir


def _sequence_map(index_path: str) -> dict[str, tuple[int, int]]:
    frame = pd.read_csv(index_path, dtype={"subject_id": str}, keep_default_na=False)
    return {
        str(row["subject_id"]): (index, int(row["row_count"])) for index, row in frame.iterrows()
    }


def _classification_spec(path: str) -> dict:
    keys = [f"{os.path.splitext(os.path.basename(path))[0]}:0", f"{os.path.splitext(os.path.basename(path))[0]}:1"]
    return {
        "name": os.path.splitext(os.path.basename(path))[0],
        "type": "classification",
        "prototype_keys": keys,
        "binary": True,
    }


def _empty_columns() -> defaultdict[str, list[np.ndarray]]:
    return defaultdict(list)


def _append(columns, name: str, values, dtype) -> None:
    columns[name].append(np.asarray(values, dtype=dtype))


def _add_task_file(
    columns,
    path: str,
    task_id: int,
    sequence_map: dict[str, tuple[int, int]],
    cutoff_lengths: dict[int, dict[int, int]],
) -> None:
    for chunk in pd.read_csv(
        path,
        usecols=["subject_id", "prediction_time", "label"],
        dtype={"subject_id": str},
        chunksize=250_000,
    ):
        entries = [sequence_map.get(subject) for subject in chunk["subject_id"]]
        if any(entry is None for entry in entries):
            missing = chunk.loc[[entry is None for entry in entries], "subject_id"].nunique()
            raise ValueError(
                f"{path}: {missing} task patients are absent from the local patient cache"
            )
        sequence_indices = np.asarray([entry[0] for entry in entries if entry is not None])
        cutoff_ns = (
            pd.to_datetime(chunk["prediction_time"])
            .to_numpy(dtype="datetime64[ns]")
            .astype(np.int64)
        )
        lengths = [
            cutoff_lengths[entry[0]][int(cutoff)]
            for entry, cutoff in zip(entries, cutoff_ns, strict=True)
            if entry is not None
        ]
        labels = chunk["label"].str.lower().map({"no": 0.0, "yes": 1.0}).to_numpy()
        _append(columns, "sequence_index", sequence_indices, np.int32)
        _append(columns, "sample_length", lengths, np.int32)
        _append(columns, "cutoff_time_ns", cutoff_ns, np.int64)
        _append(columns, "cutoff_hours", np.full(len(chunk), -1), np.float32)
        _append(columns, "task_id", np.full(len(chunk), task_id), np.int16)
        _append(columns, "label", labels, np.float32)
        _append(columns, "event_observed", np.zeros(len(chunk)), np.float32)
        _append(columns, "multilabel_mask", np.zeros(len(chunk)), np.uint32)


def _payload(columns, task_specs: list[dict]) -> dict:
    return {
        "columns": {name: np.concatenate(parts) for name, parts in columns.items()},
        "task_types": [TASK_CLASSIFICATION] * len(task_specs),
        "task_output_counts": [len(spec["prototype_keys"]) for spec in task_specs],
    }


def build(root: str, workers: int, ntp_sequence_dir: str) -> str:
    patient_adapter = build_patient_cache(
        ntp_sequence_dir, os.path.join(root, "input/cache/ehr_bench/patient"), workers
    )
    tasks_root = os.path.join(root, "input/tasks")
    class_root = os.path.join(tasks_root, "classification/mimic_iv")
    task_files = {
        split: [
            path for path in sorted(glob_paths(os.path.join(class_root, split), "*.csv")) if os.path.splitext(os.path.basename(path))[0] in TASK_INFO
        ]
        for split in SPLITS
    }
    task_specs = [_classification_spec(path) for path in task_files["train"]]
    task_ids = {spec["name"]: index for index, spec in enumerate(task_specs)}
    sequence_map = _sequence_map(os.path.join(patient_adapter, "sequence_index.csv"))
    files = [path for paths in task_files.values() for path in paths]
    cutoff_lengths = _cutoff_lengths(patient_adapter, files, sequence_map)

    source_adapter = torch.load(
        os.path.join(patient_adapter, "adapter.pt"), map_location="cpu", weights_only=False
    )
    metadata = dict(source_adapter["metadata"])
    metadata.update(
        task_specs=task_specs,
        candidate_vocab={},
        benchmark="ehr_bench",
        global_sequence_index=True,
        sequence_cache=os.path.realpath(patient_adapter),
    )
    payload = {"metadata": metadata}
    for source_split, target_split in SPLITS.items():
        columns = _empty_columns()
        for path in task_files[source_split]:
            _add_task_file(columns, path, task_ids[os.path.splitext(os.path.basename(path))[0]], sequence_map, cutoff_lengths)
        payload[target_split] = _payload(columns, task_specs)

    output = os.path.join(root, "input/cache/ehr_bench/downstream.pt")
    os.makedirs((os.path.dirname(output) or "."), exist_ok=True)
    temporary = (os.path.splitext(output)[0] + ".tmp")
    torch.save(payload, temporary)
    _copy_from_temporary(temporary, output)
    auxiliary = os.path.join((os.path.dirname(ntp_sequence_dir) or "."), "auxiliary")
    _build_mts(
        ntp_sequence_dir,
        patient_adapter,
        tasks_root,
        os.path.join(auxiliary, "mts.pt"),
        os.path.join(auxiliary, "prototype_texts.json"),
        mimic_cutoff_lengths=cutoff_lengths,
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.path.normpath(os.path.join(os.path.realpath(__file__), '../../../../..')))
    parser.add_argument("--ntp-sequence-dir", required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    print(build(os.path.realpath(args.root), args.workers, os.path.realpath(args.ntp_sequence_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
