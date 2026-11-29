"""Package the nine PDS SAE trials and their shared frozen text assets."""

import argparse
import math
import os
from collections import defaultdict
from datetime import datetime
from importlib import import_module

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.pds.task_info import (
    SAE_PROTOCOL,
    SAE_TASK,
    SPLITS,
    TASK_INFO,
    TRIALS,
)
from ehr_state.utils.input_text import standard_descriptions

timelines = import_module("ehr_state.preprocessing.pds.1_build_patient_timelines")
sae = import_module("ehr_state.preprocessing.pds.2_build_sae_samples")
FIELD_DTYPES = {
    "sequence_index": np.int32,
    "cutoff": np.int32,
    "sample_length": np.int32,
    "task_id": np.int16,
    "label": np.int8,
    "input_idx_ranges": str,
    "source_row_idx": np.int32,
}


def normalize_text(value: object) -> str:
    return "" if value is None or pd.isna(value) else " ".join(str(value).split())


def text_value(value) -> tuple[float, bool]:
    try:
        number = float(value)
        if math.isfinite(number):
            return number, True
    except (TypeError, ValueError):
        pass
    return 0.0, False


def encoded_event(
    code: str, unit: str, value: str, category: str, age: float, vocab: dict, type_vocab: dict
) -> dict:
    code, unit, value = map(normalize_text, (code, unit, value))
    number, numeric = text_value(value)
    if (
        not code
        or code not in vocab
        or (unit and unit not in vocab)
        or (value and not numeric and value not in vocab)
    ):
        raise ValueError(f"Unencoded event component: {code!r}, {unit!r}, {value!r}")
    return {
        "event_ids": 1,
        "item_ids": vocab[code],
        "unit_ids": vocab[unit] if unit else 0,
        "value_text_ids": 0 if numeric or not value else vocab[value],
        "times": float(age),
        "numeric_values": number,
        "numeric_mask": float(numeric),
        "type_ids": int(type_vocab.get(normalize_text(category).lower(), 0)),
    }


FIELDS = (
    "event_ids",
    "item_ids",
    "unit_ids",
    "value_text_ids",
    "times",
    "numeric_values",
    "numeric_mask",
    "type_ids",
)


def add_event(sequence: dict, event: dict, source_index: int) -> None:
    for field in FIELDS:
        sequence[field].append(event[field])
    sequence["source_indices"].append(source_index)


def start_sequence(start_time: str) -> dict:
    return {"start_time": start_time, **{key: [] for key in (*FIELDS, "source_indices")}}


def numeric_features(sequences: list[dict], original: list[int]) -> list[int]:
    keys = set(original)
    for sequence in sequences:
        keys.update(
            int(item) * (1 << 32) + int(unit)
            for item, unit, numeric in zip(
                sequence["item_ids"], sequence["unit_ids"], sequence["numeric_mask"], strict=True
            )
            if numeric
        )
    return sorted(keys)


def prototype_texts() -> dict[str, str]:
    prompts = TASK_INFO[SAE_TASK]["candidate_prompts"]
    return {f"pds:{SAE_TASK}:{i}": prompts[k] for i, k in enumerate(("no", "yes"))}


def matrix_from(bundle: dict) -> torch.Tensor:
    if "embedding_matrix" in bundle:
        return bundle["embedding_matrix"]
    return bundle["component_embeddings"]


def read_assets(directory: str) -> tuple[dict, dict, dict]:
    """Use the immutable fitted text assets when available."""
    names = ("component_embeddings.pt", "semantic_embeddings.pt", "standard_code_embeddings.pt")
    components, semantic, standard = (
        torch.load(os.path.join(directory, name), map_location="cpu", weights_only=False)
        for name in names
    )
    return components, semantic, standard


@torch.inference_mode()
def encode_assets(
    paths: dict[str, str], vocabulary: dict, device: torch.device
) -> tuple[dict, dict, dict]:
    """Build all three banks from the fixed IDs and their original encoding texts."""
    encode = import_module("ehr_state.preprocessing.eicu.5_generate_text_embeddings").encode_texts
    vocab = vocabulary["component_vocab"]
    ordered = sorted(vocab, key=vocab.__getitem__)
    size = int(vocabulary["component_vocab_size"])
    descriptions = vocabulary["component_texts"]
    component_texts = [descriptions[value] for value in ordered]
    prototypes = prototype_texts()
    names = standard_descriptions(vocab, paths["omop_concepts"], paths["loinc_terms"])
    if not names:
        raise ValueError("No PDS vocabulary entries matched the standard catalogs")
    unique = list(dict.fromkeys([*component_texts, *prototypes.values(), *names.values()]))
    vectors = encode(unique, paths["biolord"], device=device)
    lookup = dict(zip(unique, vectors, strict=True))
    matrix = vectors.new_zeros((size, vectors.size(1)))
    matrix[[vocab[value] for value in ordered]] = torch.stack(
        [lookup[text] for text in component_texts]
    )
    standard = matrix.clone()
    for code, description in names.items():
        standard[vocab[code]] = lookup[description]
    return (
        {"embedding_matrix": matrix},
        {"embeddings": {key: lookup[phrase] for key, phrase in prototypes.items()}},
        {"embedding_matrix": standard, "component_vocab": vocab, "descriptions": names},
    )


def build_trial(timeline_root: str, samples_file: str, vocabulary: dict, trial: str) -> dict:
    """Join sample rows to age sequences and preserve gaps in the selected input ranges."""
    index = timelines.read_rows(os.path.join(timeline_root, "sequence_index.csv"))
    events = pq.read_table(
        os.path.join(timeline_root, "events.parquet"),
        columns=["source_index", "age_days", "code", "unit", "value", "category"],
    )
    vocab, types = vocabulary["component_vocab"], vocabulary["type_vocab"]
    sequences = []
    patient_index = {}
    for anchor in index:
        patient = anchor["patient_id"]
        patient_index[patient] = len(sequences)
        sequence = start_sequence(anchor["inferred_birth_time"])
        rows = events.slice(int(anchor["row_start"]), int(anchor["row_count"])).to_pylist()
        for row in rows:
            age = row["age_days"]
            if age < 0:
                continue
            event = encoded_event(
                row["code"], row["unit"], row["value"], row["category"], age, vocab, types
            )
            add_event(sequence, event, row["source_index"])
        sequences.append(sequence)

    source_indices = [np.asarray(seq["source_indices"], dtype=np.int64) for seq in sequences]
    rows_by_split = defaultdict(list)
    for sample in timelines.read_rows(samples_file):
        sequence_id = patient_index[sample["patient_id"]]
        source = source_indices[sequence_id]
        sequence = sequences[sequence_id]
        selected = np.flatnonzero(
            np.isin(source, list(sae.input_indices(sample["input_idx_ranges"])))
        )
        anchor = datetime.fromisoformat(sample["anchor_time"])
        birth = datetime.fromisoformat(sequence["start_time"])
        age = (anchor - birth).total_seconds() / 86400
        target = int(sample["label"])
        split = sample["split"]
        if split != index[sequence_id]["split"] or target not in (0, 1):
            raise ValueError(f"Invalid SAE target or split for PDS trial {trial}")
        if not selected.size or sequence["times"][int(selected[-1])] > age + 1e-8:
            raise ValueError(f"Empty or post-visit history for PDS trial {trial}")
        rows_by_split[split].append(
            (
                sequence_id,
                int(selected[-1]) + 1,
                int(selected.size) + 1,
                0,
                target,
                sample["input_idx_ranges"],
                int(sample["source_row_idx"]),
            )
        )
    payload = {}
    for split, csv_split in SPLITS.items():
        rows = rows_by_split[csv_split]
        if not rows:
            raise ValueError(f"No resolved SAE samples for trial {trial} split {split}")
        payload[split] = {
            "columns": {
                key: np.asarray(values, dtype=dtype)
                for (key, dtype), values in zip(
                    FIELD_DTYPES.items(), zip(*rows, strict=True), strict=True
                )
            },
            "task_types": [0],
            "task_output_counts": [2],
        }
    payload["sequences"] = sequences
    payload["metadata"] = {
        **{
            key: vocabulary[key]
            for key in ("component_vocab", "component_vocab_size", "type_vocab", "event_vocab_size")
        },
        "format_version": vocabulary.get("format_version", "sharded_ntp.v1"),
        "time_unit": "days",
        "sequence_granularity": "patient",
        "numeric_feature_keys": numeric_features(
            sequences, vocabulary.get("numeric_feature_keys", [])
        ),
        "candidate_vocab": {},
        "dataset": "pds",
        "trial_id": trial,
        "task_protocol": SAE_PROTOCOL,
        "age_anchor_provenance": "Baseline inferred birth from recorded age/range",
        "task_specs": [
            {
                "name": SAE_TASK,
                "type": "classification",
                "label_values": [0, 1],
                "binary": True,
                "prototype_keys": list(prototype_texts()),
            }
        ],
    }
    return payload


def build(paths: dict[str, str], *, encode_text: bool, device: torch.device) -> None:
    output = paths["clinical"]
    if os.path.exists(output):
        raise FileExistsError(output)
    volume = torch.load(paths["vocabulary"], map_location="cpu", weights_only=False)
    vocabulary = volume.get("metadata", volume)
    if encode_text:
        components, semantic, standard = encode_assets(paths, vocabulary, device)
    else:
        components, semantic, standard = read_assets(paths["text_assets"])
    matrix = matrix_from(components)
    if matrix.ndim != 2 or matrix.shape[0] != vocabulary["component_vocab_size"]:
        raise ValueError("Event embeddings do not match the fixed PDS vocabulary")
    if standard["component_vocab"] != vocabulary["component_vocab"]:
        raise ValueError("Standard-code embeddings do not match the fixed PDS vocabulary")
    if standard["embedding_matrix"].shape != matrix.shape:
        raise ValueError("Standard-code matrix shape differs from the component matrix")
    if set(semantic["embeddings"]) != set(prototype_texts()):
        raise ValueError("Expected the two formal SAE label vectors")
    os.makedirs(output)
    signatures = {}
    for trial in TRIALS:
        timeline = os.path.join(paths["timelines"], trial)
        samples = os.path.join(paths["sae_samples"], trial + ".csv")
        payload = build_trial(timeline, samples, vocabulary, trial)
        target_dir = os.path.join(output, trial)
        os.mkdir(target_dir)
        target = os.path.join(target_dir, "task_samples.pt")
        torch.save(payload, target)
        stat = os.stat(target)
        signatures[trial] = [stat.st_size, stat.st_mtime_ns]
        print(f"PDS {trial}: {len(payload['sequences'])} encoded patient sequences", flush=True)
    report = dict(standard.get("report", {}))
    report.pop("adapter_signature", None)
    report.update(format="ehr_state.standard_code_embeddings.v1", trial_signatures=signatures)
    torch.save(
        {"embedding_matrix": matrix, "component_vocab": vocabulary["component_vocab"]},
        os.path.join(output, "component_embeddings.pt"),
    )
    torch.save(semantic, os.path.join(output, "semantic_embeddings.pt"))
    torch.save({**standard, "report": report}, os.path.join(output, "standard_code_embeddings.pt"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["pds"])
    parser.add_argument(
        "--encode-text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Build vector banks from text by default. Use --no-encode-text to reuse text_assets.",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    build(
        load_paths(args.config, "pds"),
        encode_text=args.encode_text,
        device=torch.device(args.device),
    )


if __name__ == "__main__":
    main()
