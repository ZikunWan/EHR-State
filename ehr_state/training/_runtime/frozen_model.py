"""Frozen semantic evaluation, optionally reusing a source-trained projection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from ehr_state.datasets.mimic_iv.dataset import exact_history as exact_history
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import PrecomputedEmbeddingAdapter


def stratified_indices(available, labels, limit, rng):
    if len(available) <= limit:
        return np.asarray(available)
    classes, counts = np.unique(labels[available], return_counts=True)
    expected = counts * (limit / len(available))
    quotas = np.minimum(counts, np.maximum(1, np.floor(expected).astype(int)))
    while quotas.sum() < limit:
        candidates = np.where(quotas < counts, expected - quotas, -np.inf)
        quotas[int(np.argmax(candidates))] += 1
    while quotas.sum() > limit:
        candidates = np.where(quotas > 1, quotas - expected, -np.inf)
        quotas[int(np.argmax(candidates))] -= 1
    return np.sort(np.concatenate([rng.choice(available[labels[available] == value], int(quota), replace=False)
                                  for value, quota in zip(classes, quotas)]))


def union_components(source, target, target_matrix, source_matrix):
    """Keep every pretrained ID/PLR lookup intact; append unseen frozen texts."""
    vocab = dict(source["component_vocab"])
    mapping = np.zeros(int(target["component_vocab_size"]), dtype=np.int64)
    mapping[1] = 1
    additions = []
    for text, index in target["component_vocab"].items():
        index = int(index)
        if index in (0, 1):
            continue
        if text not in vocab:
            vocab[text] = len(source_matrix) + len(additions)
            additions.append(target_matrix[index])
        mapping[index] = int(vocab[text])
    matrix = torch.cat([source_matrix.float(), torch.stack(additions).float()]) if additions else source_matrix.float()
    return mapping, matrix, len(additions)


def supervised_component_metadata(source, native, matrix_rows):
    """Replay the SFT union so its appended text IDs remain stable at transfer."""
    result = dict(source, component_vocab=dict(source["component_vocab"]))
    next_id = int(source["component_vocab_size"])
    for text, index in native["component_vocab"].items():
        if int(index) not in (0, 1) and text not in result["component_vocab"]:
            result["component_vocab"][text] = next_id
            next_id += 1
    if next_id != matrix_rows:
        raise ValueError("SFT component vocabulary does not match the checkpoint")
    result["component_vocab_size"] = next_id
    return result


def frozen_bundle(root, weights, dataset, max_events, cache_directory=None, checkpoint_override=None):
    folder = ("downstream_code_age_days_units_v2_icdo3_care_site" if dataset == "ehrshot" else "downstream_record_year1_age_days")
    directory = Path(cache_directory) if cache_directory is not None else root / "input/cache" / dataset / folder
    source_directory = root / "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu"
    source_payload = torch.load(source_directory / "adapter.pt", map_location="cpu", weights_only=False)
    native = torch.load(root / "input/cache/ehr_bench/patient/adapter_age_days/adapter.pt",
                        map_location="cpu", weights_only=False)
    if dataset in ("mimic_iv", "eicu"):
        from ehr_state.datasets.mimic_iv.dataset import ParquetSequenceStore
        directory = Path(cache_directory) if cache_directory is not None else root / "input/cache" / ("ehr_bench" if dataset == "mimic_iv" else "genhpf")
        cache = torch.load(directory / ("downstream.pt" if cache_directory is not None else "downstream_age_days.pt"), map_location="cpu", weights_only=False)
        canonical = cache["metadata"].get("sequence_cache") == "v5_diagnoses"
        components = source_payload if canonical or dataset == "eicu" else native
        metadata, target_matrix = components["metadata"], components["embedding_matrix"]
        if canonical:
            sequences = ParquetSequenceStore(source_directory, split=None)
        elif dataset == "mimic_iv":
            sequences = ParquetSequenceStore(root / "input/cache/ehr_bench/patient/adapter_age_days", split=None)
        else:
            from ehr_state.datasets.eicu.dataset import legacy_eicu_stay_positions

            sequences = ParquetSequenceStore(source_directory, split=None)
            positions, age_days = legacy_eicu_stay_positions(
                root, sequences.index, sequences.segments, split="test"
            )
            old_ids = np.asarray(cache["test"]["columns"]["sequence_index"], dtype=np.int64)
            cache["test"]["columns"] = dict(cache["test"]["columns"])
            columns = cache["test"]["columns"]
            columns["sequence_index"] = positions[old_ids]
            columns["cutoff_age"] = age_days[old_ids] + columns["cutoff_hours"] / 24
        cache["sequences"] = sequences
        semantic = None
    else:
        cache = torch.load(directory / "downstream.pt", map_location="cpu", weights_only=False)
        metadata = cache["metadata"]
        components = torch.load(directory / "component_embeddings.pt", map_location="cpu", weights_only=False)
        target_matrix = components.get("embedding_matrix", components.get("component_embeddings"))
        semantic = torch.load(directory / "semantic_embeddings.pt", map_location="cpu", weights_only=False)
        semantic = semantic.get("embeddings", semantic)
    if metadata.get("time_unit") != "days":
        raise ValueError("Age-RoPE evaluation requires age in days")
    source = source_payload["metadata"]
    checkpoint = Path(checkpoint_override) if checkpoint_override is not None else weights / "model.safetensors"
    state = (load_file(str(checkpoint), device="cpu") if checkpoint.suffix == ".safetensors"
             else torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    if "task_prototypes" in state or "state_projection.weight" in state:
        source = supervised_component_metadata(source, native["metadata"], len(state["component_embedding.weight"]))
    resolved = json.loads((weights / "resolved_config.json").read_text())
    values = resolved["model"]
    if semantic is None:
        specs = json.loads((Path(resolved["sampled_cache"]) / "task_specs.json").read_text())
        semantic = {}
        for spec in cache["metadata"]["task_specs"]:
            if spec["type"] != "classification" or spec["name"].casefold() == "diagnosis":
                continue
            if "source_task_id" in spec:
                matched = specs[int(spec["source_task_id"])]
                if matched["name"] != spec["source_task_name"] or matched["label_values"] != spec["label_values"]:
                    raise ValueError("Evaluation labels differ from the frozen source task")
            else:
                matched = next(s for s in specs if s.get("dataset") == dataset and s["name"] == spec["name"])
            assert len(spec["prototype_keys"]) == len(matched["prototype_keys"])
            for j, key in enumerate(spec["prototype_keys"]):
                semantic[key] = state["task_prototypes"][matched["task_id"], j].float()
    if values.get("dim") != 768 or values.get("depth") != 9 or values.get("position_encoding") != "age_rope":
        raise ValueError("Unexpected pretrained architecture")
    values = dict(values, numeric_feature_keys=source["numeric_feature_keys"],
                  text_dim=int(target_matrix.shape[1]), max_sequence_length=max_events)
    mapping, matrix, appended = union_components(source, metadata, target_matrix, state["component_embedding.weight"])
    model = PrecomputedEmbeddingAdapter(EHREncoderConfig(**values), matrix)
    encoder_state = {key: value for key, value in state.items() if key.startswith("encoder.")}
    encoder_state["component_embedding.weight"] = model.component_embedding.weight.detach()
    model.load_state_dict(encoder_state, strict=True)
    if "state_projection.weight" in state:
        projection = torch.nn.Linear(values["dim"], values["text_dim"])
        projection.load_state_dict({key: state["state_projection." + key] for key in ("weight", "bias")}, strict=True)
        model.state_projection = projection
    model.requires_grad_(False)
    model.eval()
    device = torch.device("cuda:0")
    model.to(device)
    del state, matrix, target_matrix, encoder_state
    return cache, semantic, model, mapping, checkpoint, appended
