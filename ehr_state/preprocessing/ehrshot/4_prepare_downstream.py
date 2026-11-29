from __future__ import annotations

import argparse
import math
import os
import pickle
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.ehrshot.dataset import (
    AGGREGATED_MAPPING,
    EHRSHOTDataset,
    code_description,
    load_code_descriptions,
    read_task_samples,
)
from ehr_state.datasets.ehrshot.task_info import get_task_info

encode_texts = import_module("ehr_state.preprocessing.eicu.5_generate_text_embeddings").encode_texts
TASK_CLASSIFICATION = 0
SPLITS = ("train", "validation", "test")

_DATASET = None
_COMPONENT_VOCAB = None
_TYPE_VOCAB = None


def _init_worker(patient_dir: str, code_mapping_path: str, component_vocab: dict, type_vocab: dict):
    global _DATASET, _COMPONENT_VOCAB, _TYPE_VOCAB
    dataset = EHRSHOTDataset.__new__(EHRSHOTDataset)
    dataset.ehr_dir = patient_dir
    dataset.patient_cache_size = 1
    dataset._patient_cache = OrderedDict()
    dataset.code_2_description = load_code_descriptions(code_mapping_path)
    dataset.code_2_description.update(AGGREGATED_MAPPING)
    _DATASET = dataset
    _COMPONENT_VOCAB = component_vocab
    _TYPE_VOCAB = type_vocab


def normalize_text(value) -> str:
    return "" if value is None or pd.isna(value) else " ".join(str(value).split())


def _component_id(value) -> int:
    text = normalize_text(value)
    return 0 if not text else int(_COMPONENT_VOCAB.get(text, 1))


def _encode_patient(patient_id: str) -> tuple[dict, int]:
    frame = _DATASET._load_patient_info(patient_id)
    clinical = frame.index[frame["omop_table"].astype(str).str.lower().ne("person")]
    sample = {
        "patient_id": patient_id,
        "period_begin": int(clinical[0]),
        "period_end": int(frame.index[-1]),
    }
    table = _DATASET.structed_EHR_input_process(
        sample, include_code=True, include_source_index=True
    ).dropna(subset=["Time"])
    origin = table["Time"].min()
    sequence = {
        "subject_id": patient_id,
        "start_time": pd.Timestamp(origin).isoformat(),
        "event_ids": [],
        "item_ids": [],
        "unit_ids": [],
        "value_text_ids": [],
        "times": [],
        "numeric_values": [],
        "numeric_mask": [],
        "type_ids": [],
        "source_indices": table["SourceIndex"].astype(int).tolist(),
    }
    unknown = 0
    for row in table.itertuples(index=False):
        item_id = _component_id(row.Code)
        unit_id = _component_id(row.Unit)
        try:
            numeric_value = float(row.Value)
            numeric = math.isfinite(numeric_value)
        except (TypeError, ValueError):
            numeric_value, numeric = 0.0, False
        value_id = 0 if numeric else _component_id(row.Value)
        unknown += int(item_id == 1) + int(unit_id == 1) + int(value_id == 1)
        sequence["event_ids"].append(1)
        sequence["item_ids"].append(item_id)
        sequence["unit_ids"].append(unit_id)
        sequence["value_text_ids"].append(value_id)
        sequence["times"].append(float((row.Time - origin).total_seconds() / 3600.0))
        sequence["numeric_values"].append(numeric_value if numeric else 0.0)
        sequence["numeric_mask"].append(float(numeric))
        sequence["type_ids"].append(int(_TYPE_VOCAB.get(normalize_text(row.Category).lower(), 0)))
    return sequence, unknown


def _task_assets() -> tuple[list[dict], dict[str, str]]:
    specs, texts = [], {}
    for name, info in get_task_info().items():
        if info["task_type"] == "binary_classification":
            labels = [info["candidate_prompts"][key] for key in ("no", "yes")]
            binary = True
        else:
            labels = [info["candidate_prompts"][label] for label in info["candidate"]]
            binary = False
        keys = [f"ehrshot:{name}:{index}" for index in range(len(labels))]
        specs.append(
            {
                "name": name,
                "type": "classification",
                "label_values": list(range(len(labels))),
                "prototype_keys": keys,
                "binary": binary,
            }
        )
        texts.update(dict(zip(keys, labels, strict=True)))
    return specs, texts


def _records(
    frame: pd.DataFrame, patient_indices: dict[str, int], task_ids: dict[str, int]
) -> dict:
    # Intermediate ranges come from task CSVs. Evaluation uses the frozen range-indexed cache.
    cutoff = pd.to_datetime(frame["prediction_time"], format="mixed").astype("int64")
    columns = {
        "sequence_index": np.asarray(
            [patient_indices[str(value)] for value in frame["patient_id"]], dtype=np.int32
        ),
        "cutoff_time_ns": cutoff.to_numpy(dtype=np.int64),
        "task_id": np.asarray([task_ids[value] for value in frame["task_name"]], dtype=np.int16),
        "label": frame["label"].to_numpy(dtype=np.float32),
        "input_idx_ranges": (
            frame["period_begin"].astype(str) + "-" + frame["period_end"].astype(str)
        ).to_numpy(),
    }
    return {
        "columns": columns,
        "task_types": [TASK_CLASSIFICATION] * len(task_ids),
        "task_output_counts": [],
    }


def _numeric_feature_keys(sequences: list[dict]) -> list[int]:
    keys = set()
    for sequence in sequences:
        for item_id, unit_id, numeric in zip(
            sequence["item_ids"],
            sequence["unit_ids"],
            sequence["numeric_mask"],
            strict=True,
        ):
            if numeric:
                keys.add(int(item_id) * (1 << 32) + int(unit_id))
    return sorted(keys)


def _patient_codes(payload: tuple[str, str]) -> set[str]:
    patient_dir, patient_id = payload
    frame = pd.read_csv(os.path.join(os.fspath(patient_dir), f"{patient_id}.csv"), usecols=["code"])
    return {normalize_text(value) for value in frame["code"] if normalize_text(value)}


@torch.inference_mode()
def prepare(args: argparse.Namespace) -> None:
    if os.path.exists(args.output_dir):
        raise FileExistsError(args.output_dir)
    adapter = torch.load(args.adapter, map_location="cpu", weights_only=False)
    metadata = dict(adapter["metadata"])
    component_vocab = dict(metadata["component_vocab"])
    frames = {split: read_task_samples(args.tasks_dir, split) for split in SPLITS}
    patient_ids = sorted(
        {str(patient_id) for frame in frames.values() for patient_id in frame["patient_id"]}
    )
    code_mapping = load_code_descriptions(args.code_mapping)
    code_mapping.update(AGGREGATED_MAPPING)
    observed_codes = set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for values in tqdm(
            pool.map(
                _patient_codes,
                ((str(args.patient_dir), patient_id) for patient_id in patient_ids),
                chunksize=8,
            ),
            total=len(patient_ids),
            desc="Collecting EHRSHOT codes",
        ):
            observed_codes.update(values)
    with open(args.component_inventory, "rb") as handle:
        ehrshot_components = sorted(
            {normalize_text(value) for value in pickle.load(handle) if normalize_text(value)}
        )
    component_texts = {value: value for value in ehrshot_components}
    component_texts.update(
        {
            code: normalize_text(code_description(code, code_mapping)) or code
            for code in observed_codes
            if code_description(code, code_mapping) is not None
        }
    )
    next_id = int(adapter["embedding_matrix"].size(0))
    missing_components = sorted(value for value in component_texts if value not in component_vocab)
    for value in missing_components:
        component_vocab[value] = next_id
        next_id += 1

    task_specs, prototype_texts = _task_assets()
    requested_texts = sorted(
        {component_texts[value] for value in missing_components} | set(prototype_texts.values())
    )
    vectors = encode_texts(
        requested_texts,
        args.embedding_model,
        device=torch.device(args.device),
        batch_size=args.embedding_batch_size,
    )
    vector_by_text = dict(zip(requested_texts, vectors, strict=True))
    matrix = torch.zeros(next_id, vectors.size(1), dtype=torch.float32)
    base = adapter["embedding_matrix"].float()
    matrix[: base.size(0)] = base
    for value in missing_components:
        matrix[component_vocab[value]] = vector_by_text[component_texts[value]]

    os.makedirs(args.output_dir)
    torch.save(
        {
            "model_name_or_path": args.embedding_model,
            "component_vocab": component_vocab,
            "embedding_matrix": matrix,
        },
        os.path.join(args.output_dir, "component_embeddings.pt"),
    )
    torch.save(
        {
            "model_name_or_path": args.embedding_model,
            "embeddings": {key: vector_by_text[text] for key, text in prototype_texts.items()},
        },
        os.path.join(args.output_dir, "semantic_embeddings.pt"),
    )

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(
            str(args.patient_dir),
            str(args.code_mapping),
            component_vocab,
            metadata["type_vocab"],
        ),
    ) as pool:
        encoded = list(
            tqdm(
                pool.map(_encode_patient, patient_ids, chunksize=8),
                total=len(patient_ids),
                desc="Encoding EHRSHOT patients",
            )
        )
    sequences = [value[0] for value in encoded]
    unknown_components = sum(value[1] for value in encoded)
    numeric_feature_keys = _numeric_feature_keys(sequences)
    patient_indices = {patient_id: index for index, patient_id in enumerate(patient_ids)}
    task_ids = {spec["name"]: index for index, spec in enumerate(task_specs)}
    output_counts = [len(spec["prototype_keys"]) for spec in task_specs]
    metadata.update(
        component_vocab=component_vocab,
        component_vocab_size=matrix.size(0),
        numeric_feature_keys=numeric_feature_keys,
        task_specs=task_specs,
        candidate_vocab={},
        dataset="ehrshot",
        time_unit="hours",
        time_origin="birth_event",
        unknown_components=unknown_components,
    )
    cache = {
        "metadata": metadata,
        "sequences": sequences,
        **{split: _records(frame, patient_indices, task_ids) for split, frame in frames.items()},
    }
    for split in SPLITS:
        cache[split]["task_output_counts"] = output_counts
    torch.save(cache, os.path.join(args.output_dir, "task_samples.pt"))
    print(
        f"Saved {len(sequences)} patients and "
        f"{sum(len(cache[s]['columns']['label']) for s in ('train', 'validation', 'test'))} samples; "
        f"numeric features={len(numeric_feature_keys)}; unknown components={unknown_components}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare an intermediate hours-based EHRSHOT cache for the 14 original tasks"
    )
    parser.add_argument("--config", default=DATA_CONFIGS["ehrshot"])
    parser.add_argument("--output-dir")
    parser.add_argument("--embedding-model", default="FremyCompany/BioLORD-2023")
    parser.add_argument("--embedding-batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    paths = load_paths(args.config, "ehrshot")
    args.adapter = paths["ntp_adapter"]
    args.component_inventory = paths["text_inventory"]
    args.patient_dir = paths["timeline"]
    args.code_mapping = paths["code_mapping"]
    args.tasks_dir = paths["tasks"]
    args.output_dir = args.output_dir or paths["hours_cache"]
    return args


if __name__ == "__main__":
    prepare(parse_args())
