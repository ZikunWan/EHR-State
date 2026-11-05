from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import random
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

PAD_ID = 0
UNK_ID = 1
NONE_TOKEN = "[NONE]"
NUMERIC_TOKEN = "[NUMERIC]"
REQUIRED_COLUMNS = {
    "subject_id",
    "time",
    "code",
    "description",
    "numeric_value",
    "text_value",
    "unit",
    "category",
}
OMOP_CLINICAL_TYPE_VOCAB = {
    "person": 1,
    "observation_period": 2,
    "visit_occurrence": 3,
    "visit_detail": 4,
    "condition_occurrence": 5,
    "drug_exposure": 6,
    "procedure_occurrence": 7,
    "device_exposure": 8,
    "measurement": 9,
    "observation": 10,
    "death": 11,
    "note": 12,
    "note_nlp": 13,
    "specimen": 14,
    "fact_relationship": 15,
}


def normalize_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def resolved_code(code, description) -> str:
    """Use a normalized description as the code only when the source code is absent."""
    return normalize_text(code) or normalize_text(description)


def canonicalize_events(events: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the public event-cache input contract."""
    missing = REQUIRED_COLUMNS - set(events.columns)
    if missing:
        raise ValueError(f"Canonical events are missing columns: {sorted(missing)}")
    events = events[list(sorted(REQUIRED_COLUMNS))].copy()
    events["subject_id"] = events["subject_id"].map(normalize_text)
    events["code"] = [
        resolved_code(code, description)
        for code, description in zip(events["code"], events["description"], strict=True)
    ]
    events["unit"] = events["unit"].map(normalize_text)
    events["text_value"] = events["text_value"].map(normalize_text)
    events["category"] = events["category"].map(normalize_text)
    events["time"] = pd.to_datetime(events["time"], errors="coerce", format="mixed")
    events["numeric_value"] = pd.to_numeric(events["numeric_value"], errors="coerce")
    events = events[(events["subject_id"] != "") & (events["code"] != "")].copy()
    missing_times = int(events["time"].isna().sum())
    if missing_times:
        raise ValueError(
            f"Canonical events contain {missing_times} missing times. Assign an explicit, "
            "conservative availability time before building longitudinal sequences."
        )
    return events.sort_values(["subject_id", "time"], kind="stable", na_position="last")


def read_events(paths: Sequence[str | os.PathLike[str]]) -> pd.DataFrame:
    frames = []
    for raw_path in paths:
        path = os.path.expanduser(raw_path)
        if os.path.splitext(path)[1] == ".parquet":
            frame = pd.read_parquet(path)
        elif os.path.splitext(path)[1] in {".csv", ".gz"}:
            frame = pd.read_csv(path, low_memory=False)
        else:
            raise ValueError(f"Unsupported event file format: {path}")
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frames.append(frame)
    if not frames:
        raise ValueError("At least one event file is required")
    return canonicalize_events(pd.concat(frames, ignore_index=True))


def split_subjects(subjects: Sequence[str], validation_fraction: float, seed: int) -> set[str]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    if len(subjects) < 2:
        raise ValueError("At least two patients are required for a train/validation split")
    ordered = sorted(map(str, subjects))
    random.Random(seed).shuffle(ordered)
    validation_count = min(len(ordered) - 1, max(1, round(len(ordered) * validation_fraction)))
    return set(ordered[:validation_count])


def numeric_deciles(train: pd.DataFrame) -> dict[tuple[str, str], tuple[float, ...]]:
    numeric = train[train["numeric_value"].notna()]
    result = {}
    for key, values in numeric.groupby(["code", "unit"], sort=False)["numeric_value"]:
        finite = values[np.isfinite(values.to_numpy())].to_numpy(dtype=np.float64)
        if finite.size:
            result[tuple(map(str, key))] = tuple(
                map(float, np.quantile(finite, np.arange(1, 10) / 10.0))
            )
    return result


def value_token(row, deciles: dict[tuple[str, str], tuple[float, ...]]) -> str:
    if math.isfinite(float(row.numeric_value)):
        edges = deciles.get((row.code, row.unit))
        return "[Q_UNK]" if edges is None else f"[Q{bisect.bisect_left(edges, row.numeric_value)}]"
    return row.text_value or NONE_TOKEN


def ordered_vocabulary(counts: Counter) -> dict:
    return {
        key: index + 2
        for index, (key, _) in enumerate(
            sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        )
    }


def build_vocabularies(train: pd.DataFrame, deciles: dict) -> tuple[dict, dict, dict]:
    event_counts = Counter()
    component_counts = Counter()
    for code, unit in deciles:
        for bin_id in range(10):
            event_counts[(code, f"[Q{bin_id}]", unit)] += 0
    for row in train.itertuples(index=False):
        token = value_token(row, deciles)
        event_counts[(row.code, token, row.unit)] += 1
        component_counts[row.code] += 1
        component_counts[row.unit] += 1
        component_counts[NUMERIC_TOKEN if math.isfinite(float(row.numeric_value)) else token] += 1
    return (
        ordered_vocabulary(event_counts),
        ordered_vocabulary(component_counts),
        dict(OMOP_CLINICAL_TYPE_VOCAB),
    )


def encode_subject(frame: pd.DataFrame, metadata: dict, deciles: dict) -> dict:
    event_vocab = metadata["event_vocab"]
    component_vocab = metadata["component_vocab"]
    type_vocab = metadata["type_vocab"]
    valid_times = frame["time"].dropna()
    origin = valid_times.min() if len(valid_times) else None
    encoded = {
        "subject_id": str(frame["subject_id"].iloc[0]),
        "event_ids": [],
        "item_ids": [],
        "unit_ids": [],
        "value_text_ids": [],
        "times": [],
        "numeric_values": [],
        "numeric_mask": [],
        "type_ids": [],
    }
    for row in frame.itertuples(index=False):
        numeric = math.isfinite(float(row.numeric_value))
        token = value_token(row, deciles)
        component_value = NUMERIC_TOKEN if numeric else token
        encoded["event_ids"].append(event_vocab.get((row.code, token, row.unit), UNK_ID))
        encoded["item_ids"].append(component_vocab.get(row.code, UNK_ID))
        encoded["unit_ids"].append(component_vocab.get(row.unit, UNK_ID))
        encoded["value_text_ids"].append(component_vocab.get(component_value, UNK_ID))
        encoded["times"].append(
            0.0
            if origin is None or pd.isna(row.time)
            else float((row.time - origin).total_seconds() / 3600.0)
        )
        encoded["numeric_values"].append(float(row.numeric_value) if numeric else 0.0)
        encoded["numeric_mask"].append(float(numeric))
        encoded["type_ids"].append(type_vocab.get(row.category, 0))
    return encoded


def build_cache(
    events: pd.DataFrame,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> dict:
    events = canonicalize_events(events)
    subjects = events["subject_id"].astype(str)
    validation_subjects = split_subjects(subjects.unique(), validation_fraction, seed)
    validation_mask = subjects.isin(validation_subjects)
    train = events[~validation_mask]
    deciles = numeric_deciles(train)
    event_vocab, component_vocab, type_vocab = build_vocabularies(train, deciles)
    metadata = {
        "format_version": 2,
        "time_unit": "hours",
        "numeric_bins": 10,
        "numeric_deciles": deciles,
        "event_vocab": event_vocab,
        "component_vocab": component_vocab,
        "type_vocab": type_vocab,
        "event_vocab_size": max(event_vocab.values(), default=1) + 1,
        "component_vocab_size": max(component_vocab.values(), default=1) + 1,
        "type_vocab_size": max(type_vocab.values(), default=0) + 1,
        "numeric_feature_keys": sorted(
            int(item_id) * (1 << 32) + int(unit_id)
            for code, unit in deciles
            if (item_id := component_vocab.get(code)) is not None
            and (unit_id := component_vocab.get(unit)) is not None
        ),
        "seed": seed,
        "validation_fraction": validation_fraction,
    }
    payload = {"metadata": metadata, "train": [], "validation": []}
    for subject_id, frame in events.groupby(subjects, sort=False):
        sequence = encode_subject(frame, metadata, deciles)
        if len(sequence["event_ids"]) < 2:
            continue
        split = "validation" if str(subject_id) in validation_subjects else "train"
        payload[split].append(sequence)
    return payload


def write_cache(payload: dict, path: str | os.PathLike[str]) -> None:
    output = os.path.expanduser(path)
    os.makedirs((os.path.dirname(output) or "."), exist_ok=True)
    temporary = os.path.join(os.path.dirname(output), f".{os.path.basename(output)}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, output)
    manifest = {
        "format_version": payload["metadata"]["format_version"],
        "time_unit": payload["metadata"]["time_unit"],
        "numeric_bins": payload["metadata"]["numeric_bins"],
        "train_subjects": len(payload["train"]),
        "validation_subjects": len(payload["validation"]),
        "event_vocab_size": payload["metadata"]["event_vocab_size"],
        "component_vocab_size": payload["metadata"]["component_vocab_size"],
    }
    manifest_path = os.fspath(output) + ".json"
    manifest_temporary = os.path.join(os.path.dirname(manifest_path), f".{os.path.basename(manifest_path)}.tmp")
    with open(manifest_temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    os.replace(manifest_temporary, manifest_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an encoded EHR-State sequence cache")
    parser.add_argument("--events", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = build_cache(
        read_events(args.events),
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    write_cache(payload, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
