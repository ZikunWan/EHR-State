"""Attach PDS visit-level SAE labels to existing age-indexed patient histories."""

from __future__ import annotations

import argparse
import json
import os
from importlib import import_module
from datetime import datetime

import numpy as np
import torch

from ehr_state.datasets.pds.task_info import SAE_PROTOCOL, SAE_TASK, TASK_INFO
from ehr_state.models.objectives import TASK_CLASSIFICATION
from ehr_state.utils import file_signature, write_text

_visit_sae = import_module("ehr_state.preprocessing.pds.3_prepare_visit_sae")
input_indices = _visit_sae.input_indices
read_rows = _visit_sae.read_rows


def build_cache(source, windows, labels):
    metadata = source["metadata"]
    if metadata["time_unit"] != "days" or metadata["task_specs"][0]["name"] != "adverse_event_next_visit":
        raise ValueError("Expected the PDS age-day next-visit source cache")
    sequences = source["sequences"]
    sample_lookup = {}
    patient_by_sequence = {}
    sequence_by_patient = {}
    for split, cache_split in (("train", "train"), ("val", "validation"), ("test", "test")):
        columns = source[cache_split]["columns"]
        for row, seq, ranges in zip(
            columns["source_row_idx"], columns["sequence_index"], columns["input_idx_ranges"], strict=True
        ):
            row, seq = int(row), int(seq)
            if not 0 <= row < len(windows) or not 0 <= seq < len(sequences):
                raise ValueError(f"Out-of-range source cache record: window {row}, sequence {seq}")
            original = windows[row]
            if original["split"] != split:
                continue  # Ignore injected records from legacy diagnostic caches.
            if row in sample_lookup or ranges != original["input_idx_ranges"]:
                raise ValueError(f"Source cache does not match visit window {row}")
            patient = original["patient_id"]
            if (patient_by_sequence.setdefault(seq, patient) != patient
                    or sequence_by_patient.setdefault(patient, seq) != seq):
                raise ValueError(f"Conflicting patient identities for cached sequence {seq}")
            sample_lookup[row] = seq

    prompts = TASK_INFO[SAE_TASK]["candidate_prompts"]
    texts = {f"pds:{SAE_TASK}:{label}": prompts[key] for label, key in enumerate(("no", "yes"))}
    spec = dict(name=SAE_TASK, type="classification", binary=True, prototype_keys=list(texts))
    output_metadata = {
        key: value for key, value in metadata.items()
        if not key.startswith("tte_") and key not in {"diagnostic_only", "label_signature"}
    }
    output_metadata.update(task_specs=[spec], task_protocol=SAE_PROTOCOL)
    output = dict(metadata=output_metadata, sequences=sequences)
    records = {"train": [], "val": [], "test": []}
    used_rows = set()
    for label in labels:
        row = int(label["source_row_idx"])
        if row in used_rows or row not in sample_lookup:
            raise ValueError(f"Missing or duplicate source window {row}")
        used_rows.add(row)
        for field in ("patient_id", "split", "anchor_time", "next_time", "input_idx_ranges"):
            if label[field] != windows[row][field]:
                raise ValueError(f"SAE label does not match original window {row}: {field}")
        seq = sample_lookup[row]
        sequence = sequences[seq]
        source_indices = np.asarray(sequence["source_indices"])
        indices = np.isin(source_indices, list(input_indices(label["input_idx_ranges"])))
        anchor = datetime.fromisoformat(label["anchor_time"])
        start = datetime.fromisoformat(sequence["start_time"])
        ages = np.asarray(sequence["times"])
        if not indices.any() or (ages[indices] > (anchor - start).total_seconds() / 86400 + 1e-4).any():
            raise ValueError(f"Empty or post-anchor cached history for window {row}")
        target = int(label["label"])
        if target not in (0, 1):
            raise ValueError(f"Invalid SAE label for window {row}: {target}")
        records[label["split"]].append((
            seq, int(np.flatnonzero(indices)[-1]) + 1, int((indices | (source_indices == -1)).sum()),
            0, target, label["input_idx_ranges"], row,
        ))
    fields = dict(sequence_index=np.int32, cutoff=np.int32, sample_length=np.int32,
                  task_id=np.int16, label=np.int8, input_idx_ranges=str, source_row_idx=np.int32)
    for split, rows in records.items():
        if {row[4] for row in rows} != {0, 1}:
            raise ValueError(f"{split} split requires both SAE classes")
        output["validation" if split == "val" else split] = {
            "columns": {name: np.asarray(values, dtype=dtype) for (name, dtype), values
                        in zip(fields.items(), zip(*rows), strict=True)},
            "task_types": [TASK_CLASSIFICATION],
            "task_output_counts": [2],
        }
    return output, texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--component-embeddings", required=True)
    parser.add_argument("--source-windows", required=True)
    parser.add_argument("--sae-labels", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from ehr_state.training.pretraining.train import load_component_embeddings

    cache = torch.load(args.source_cache, map_location="cpu", weights_only=False)
    result, texts = build_cache(cache, read_rows(args.source_windows), read_rows(args.sae_labels))
    result["metadata"]["label_signature"] = file_signature(args.sae_labels)
    components = load_component_embeddings(args.component_embeddings, cache["metadata"])
    if components.ndim != 2 or components.shape[0] != cache["metadata"]["component_vocab_size"]:
        raise ValueError("Component embedding matrix does not match the trial vocabulary")
    os.makedirs(args.output, exist_ok=False)
    torch.save(result, os.path.join(args.output, "downstream.pt"))
    torch.save({"component_embeddings": components}, os.path.join(args.output, "component_embeddings.pt"))
    write_text(os.path.join(args.output, "prototype_texts.json"), json.dumps(texts, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
