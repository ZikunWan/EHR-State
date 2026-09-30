"""Build EHR-Bench samples from local MIMIC-IV events and benchmark task metadata."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from ehr_state.datasets.mimic_iv.event_context import age_at_time
from ehr_state.models.objectives import TASK_CLASSIFICATION, TASK_MULTILABEL, TASK_TTE
from ehr_state.preprocessing.pretraining.prepare_auxiliary_caches import (
    _build_mts,
    _cutoff_lengths,
)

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
_PATIENT_LAYER2: Path | None = None


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).split())


def _initialize_patient_encoder(vocabulary: str, bins: str, layer2: str) -> None:
    global _TOKENS, _BINS, _PATIENT_LAYER2
    with Path(vocabulary).open(newline="") as handle:
        _TOKENS = {
            (row["code"], row["value_token"], row["unit"]): int(row["id"])
            for row in csv.DictReader(handle)
        }
    _BINS = {
        (row["code"], row["unit"]): [float(value) for value in row["edges"]]
        for row in json.loads(Path(bins).read_text())
    }
    _PATIENT_LAYER2 = Path(layer2)


def _event_token(code: str, unit: str, numeric, text: str) -> int:
    if pd.notna(numeric):
        edges = _BINS.get((code, unit))
        value = "[Q_UNK]" if edges is None else f"[Q{bisect.bisect_left(edges, float(numeric))}]"
    else:
        value = text or "[NONE]"
    return _TOKENS.get((code, value, unit), 1)


def _copy_from_temporary(temporary: Path, target: Path) -> None:
    shutil.copyfile(temporary, target)
    temporary.unlink()


def _encode_patient_shard(source_name: str) -> tuple[list[dict], str, list[int]]:
    assert _PATIENT_LAYER2 is not None
    source = Path(source_name)
    target = _PATIENT_LAYER2 / "events" / source.name
    index_path = _PATIENT_LAYER2 / "indices" / f"{source.stem}.json"
    if target.exists() and index_path.exists():
        stat = target.stat()
        return json.loads(index_path.read_text()), f"events/{source.name}", [
            stat.st_size,
            stat.st_mtime_ns,
        ]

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
                float(event["numeric_value"])
                if pd.notna(event["numeric_value"])
                else math.nan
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
                    "token_id": _event_token(
                        code, unit, numeric, _text(event["text_value"])
                    ),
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
                "file": f"events/{source.name}",
                "row_start": start,
                "row_count": len(patient),
                "initial_count": int((patient["time"] == first).sum()),
            }
        )

    temporary = target.with_suffix(".tmp")
    pq.write_table(
        pa.Table.from_pylist(encoded, schema=TOKEN_SCHEMA), temporary, compression="zstd"
    )
    _copy_from_temporary(temporary, target)
    temporary_index = index_path.with_suffix(".tmp")
    temporary_index.write_text(json.dumps(index_rows))
    _copy_from_temporary(temporary_index, index_path)
    stat = target.stat()
    return index_rows, f"events/{source.name}", [stat.st_size, stat.st_mtime_ns]


def build_patient_cache(ntp_sequence_dir: Path, output_root: Path, workers: int) -> Path:
    adapter_dir = output_root / "adapter"
    complete = adapter_dir / "complete.json"
    if complete.exists():
        return adapter_dir
    layer1 = ntp_sequence_dir.parent / "layer1"
    sources = sorted(layer1.glob("mimic_iv.*.parquet"))
    if not sources:
        raise FileNotFoundError(f"No local MIMIC-IV layer-1 shards found under {layer1}")
    layer2 = output_root / "layer2"
    (layer2 / "events").mkdir(parents=True, exist_ok=True)
    (layer2 / "indices").mkdir(parents=True, exist_ok=True)
    vocabulary = ntp_sequence_dir.parent / "layer2/token_dictionary.csv"
    bins = ntp_sequence_dir.parent / "layer2/numeric_bins.json"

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

    adapter_dir.mkdir(parents=True, exist_ok=True)
    index_path = adapter_dir / "sequence_index.csv"
    temporary_index = index_path.with_suffix(".tmp")
    with temporary_index.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    _copy_from_temporary(temporary_index, index_path)

    adapter = torch.load(
        ntp_sequence_dir / "adapter.pt", map_location="cpu", weights_only=False
    )
    adapter["metadata"] = dict(adapter["metadata"], sequence_granularity="patient")
    adapter["shard_signatures"] = signatures
    temporary_adapter = (adapter_dir / "adapter.pt").with_suffix(".tmp")
    torch.save(adapter, temporary_adapter)
    _copy_from_temporary(temporary_adapter, adapter_dir / "adapter.pt")
    complete.write_text(
        json.dumps(
            {
                "format": "ehr_state.sharded_ntp.v1",
                "sequences": len(records),
                "source": str(layer1.resolve()),
            },
            indent=2,
        )
        + "\n"
    )
    return adapter_dir


def _sequence_map(index_path: Path) -> dict[str, tuple[int, int]]:
    frame = pd.read_csv(index_path, dtype={"subject_id": str}, keep_default_na=False)
    return {
        str(row["subject_id"]): (index, int(row["row_count"]))
        for index, row in frame.iterrows()
    }


def _classification_spec(path: Path) -> dict:
    keys = [f"{path.stem}:0", f"{path.stem}:1"]
    return {
        "name": path.stem,
        "type": "classification",
        "prototype_keys": keys,
        "binary": True,
    }


def _tte_spec(path: Path) -> dict:
    bins = max(
        1,
        int(
            math.ceil(
                float(pd.read_csv(path, usecols=["horizon_days"])["horizon_days"].max())
            )
        ),
    )
    return {
        "name": path.stem,
        "type": "tte",
        "prototype_keys": [f"mimic_{path.stem}:event"],
        "num_bins": bins,
    }


def _empty_columns() -> defaultdict[str, list[np.ndarray]]:
    return defaultdict(list)


def _append(columns, name: str, values, dtype) -> None:
    columns[name].append(np.asarray(values, dtype=dtype))


def _add_task_file(
    columns,
    path: Path,
    task_id: int,
    task_type: str,
    sequence_map: dict[str, tuple[int, int]],
    cutoff_lengths: dict[int, dict[int, int]],
) -> None:
    usecols = ["subject_id", "prediction_time"]
    usecols += (
        ["time_to_event", "event_observed"] if task_type == "tte" else ["label"]
    )
    for chunk in pd.read_csv(
        path, usecols=usecols, dtype={"subject_id": str}, chunksize=250_000
    ):
        entries = [sequence_map.get(subject) for subject in chunk["subject_id"]]
        if any(entry is None for entry in entries):
            missing = chunk.loc[
                [entry is None for entry in entries], "subject_id"
            ].nunique()
            raise ValueError(
                f"{path}: {missing} task patients are absent from the local patient cache"
            )
        sequence_indices = np.asarray(
            [entry[0] for entry in entries if entry is not None]
        )
        cutoff_ns = pd.to_datetime(chunk["prediction_time"]).astype("int64").to_numpy()
        lengths = [
            cutoff_lengths[entry[0]][int(cutoff)]
            for entry, cutoff in zip(entries, cutoff_ns, strict=True)
            if entry is not None
        ]
        if task_type == "tte":
            labels = chunk["time_to_event"].to_numpy(dtype=np.float32)
            observed = chunk["event_observed"].to_numpy(dtype=np.float32)
        else:
            labels = (
                chunk["label"]
                .str.lower()
                .map({"no": 0.0, "yes": 1.0})
                .to_numpy()
            )
            observed = np.zeros(len(chunk), dtype=np.float32)
        _append(columns, "sequence_index", sequence_indices, np.int32)
        _append(columns, "sample_length", lengths, np.int32)
        _append(columns, "cutoff_time_ns", cutoff_ns, np.int64)
        _append(columns, "cutoff_hours", np.full(len(chunk), -1), np.float32)
        _append(columns, "task_id", np.full(len(chunk), task_id), np.int16)
        _append(columns, "label", labels, np.float32)
        _append(columns, "event_observed", observed, np.float32)
        _append(columns, "multilabel_mask", np.zeros(len(chunk)), np.uint32)


def _payload(columns, task_specs: list[dict]) -> dict:
    task_types = {
        "classification": TASK_CLASSIFICATION,
        "multilabel": TASK_MULTILABEL,
        "tte": TASK_TTE,
    }
    return {
        "columns": {name: np.concatenate(parts) for name, parts in columns.items()},
        "task_types": [task_types[spec["type"]] for spec in task_specs],
        "task_output_counts": [
            int(spec.get("num_bins", len(spec["prototype_keys"])))
            for spec in task_specs
        ],
    }


def build(root: Path, workers: int, ntp_sequence_dir: Path) -> Path:
    patient_adapter = build_patient_cache(
        ntp_sequence_dir, root / "input/cache/ehr_bench/patient", workers
    )
    tasks_root = root / "input/tasks"
    class_root = tasks_root / "classification/mimic_iv"
    tte_root = tasks_root / "time_to_event/mimic_iv/indices"
    train_class = sorted((class_root / "train").glob("*.csv"))
    train_tte = sorted((tte_root / "train").glob("*.csv"))
    task_specs = [_classification_spec(path) for path in train_class]
    task_specs += [_tte_spec(path) for path in train_tte]
    task_ids = {spec["name"]: index for index, spec in enumerate(task_specs)}
    sequence_map = _sequence_map(patient_adapter / "sequence_index.csv")
    task_files = [
        path
        for split in SPLITS
        for path in (
            list((class_root / split).glob("*.csv"))
            + list((tte_root / split).glob("*.csv"))
        )
    ]
    cutoff_lengths = _cutoff_lengths(patient_adapter, task_files, sequence_map)

    source_adapter = torch.load(
        patient_adapter / "adapter.pt", map_location="cpu", weights_only=False
    )
    metadata = dict(source_adapter["metadata"])
    metadata.update(
        task_specs=task_specs,
        candidate_vocab={},
        benchmark="ehr_bench",
        global_sequence_index=True,
        sequence_cache=str(patient_adapter.resolve()),
    )
    payload = {"metadata": metadata}
    for source_split, target_split in SPLITS.items():
        columns = _empty_columns()
        for path in sorted((class_root / source_split).glob("*.csv")):
            task_id = task_ids[path.stem]
            _add_task_file(
                columns,
                path,
                task_id,
                task_specs[task_id]["type"],
                sequence_map,
                cutoff_lengths,
            )
        for path in sorted((tte_root / source_split).glob("*.csv")):
            task_id = task_ids[path.stem]
            _add_task_file(
                columns, path, task_id, "tte", sequence_map, cutoff_lengths
            )
        payload[target_split] = _payload(columns, task_specs)

    output = root / "input/cache/ehr_bench/downstream.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    torch.save(payload, temporary)
    _copy_from_temporary(temporary, output)
    auxiliary = ntp_sequence_dir.parent / "auxiliary"
    _build_mts(
        ntp_sequence_dir,
        patient_adapter,
        tasks_root,
        auxiliary / "mts.pt",
        auxiliary / "prototype_texts.json",
        mimic_cutoff_lengths=cutoff_lengths,
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[4]
    )
    parser.add_argument("--ntp-sequence-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    print(build(args.root.resolve(), args.workers, args.ntp_sequence_dir.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
