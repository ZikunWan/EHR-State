"""Evaluate frozen EHR checkpoints and merge lab prediction shards."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from ehr_state.datasets.ehrshot.dataset import EHRSHOTDataset
from ehr_state.datasets.eicu.dataset import EICUDataset
from ehr_state.datasets.mimic_iv.dataset import MimicIVDataset
from ehr_state.datasets.pds.dataset import PDSDataset
from ehr_state.datasets.renji.dataset import RenjiDataset
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import (
    PrecomputedEmbeddingAdapter,
    supervised_component_metadata,
    union_components,
)
from ehr_state.training.post_training import collate, stratified_indices
from ehr_state.training.pretraining.ntp import collate_sequences
from ehr_state.utils import file_signature, read_text, write_text
from ehr_state.utils.checkpoint import load_checkpoint_weights


def frozen_bundle(root, weights, dataset, max_events, cache_directory=None, checkpoint_override=None):
    folder = ("downstream_code_age_days_units_v2_icdo3_care_site" if dataset == "ehrshot" else "downstream_record_year1_age_days")
    directory = os.fspath(cache_directory) if cache_directory is not None else os.path.join(root, "input/cache", dataset, folder)
    source_directory = os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu")
    source_payload = torch.load(os.path.join(source_directory, "adapter.pt"), map_location="cpu", weights_only=False)
    native = torch.load(os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days/adapter.pt"),
                        map_location="cpu", weights_only=False)
    if dataset in ("mimic_iv", "eicu"):
        from ehr_state.datasets.mimic_iv.dataset import ParquetSequenceStore
        directory = os.fspath(cache_directory) if cache_directory is not None else os.path.join(root, "input/cache", "ehr_bench" if dataset == "mimic_iv" else "genhpf")
        cache = torch.load(os.path.join(directory, "downstream.pt" if cache_directory is not None else "downstream_age_days.pt"), map_location="cpu", weights_only=False)
        canonical = cache["metadata"].get("sequence_cache") == "v5_diagnoses"
        components = source_payload if canonical or dataset == "eicu" else native
        metadata, target_matrix = components["metadata"], components["embedding_matrix"]
        if canonical:
            sequences = ParquetSequenceStore(source_directory, split=None)
        elif dataset == "mimic_iv":
            sequences = ParquetSequenceStore(os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days"), split=None)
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
        cache = torch.load(os.path.join(directory, "downstream.pt"), map_location="cpu", weights_only=False)
        metadata = cache["metadata"]
        components = torch.load(os.path.join(directory, "component_embeddings.pt"), map_location="cpu", weights_only=False)
        target_matrix = components.get("embedding_matrix", components.get("component_embeddings"))
        semantic = torch.load(os.path.join(directory, "semantic_embeddings.pt"), map_location="cpu", weights_only=False)
        semantic = semantic.get("embeddings", semantic)
    if metadata.get("time_unit") != "days":
        raise ValueError("Age-RoPE evaluation requires age in days")
    source = source_payload["metadata"]
    checkpoint = os.fspath(checkpoint_override) if checkpoint_override is not None else os.path.join(weights, "model.safetensors")
    state = load_checkpoint_weights(checkpoint)
    if "task_prototypes" in state or "state_projection.weight" in state:
        source = supervised_component_metadata(source, native["metadata"], len(state["component_embedding.weight"]))
    resolved = json.loads(read_text(os.path.join(weights, "resolved_config.json")))
    values = resolved["model"]
    if semantic is None:
        specs = json.loads(read_text(os.path.join(os.fspath(resolved["sampled_cache"]), "task_specs.json")))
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


DATASETS = {
    "mimic_iv": MimicIVDataset,
    "eicu": EICUDataset,
    "ehrshot": EHRSHOTDataset,
    "renji": RenjiDataset,
    "pds": PDSDataset,
}


def history_key(columns, index):
    fields = ("sequence_index", "cutoff_time_ns", "cutoff_hours", "cutoff_age", "cutoff",
              "input_idx_ranges", "event_ranges")
    return tuple((name, str(columns[name][index])) for name in fields if name in columns)


def shard_indices(indices, sequence_ids, shard_id, shard_count):
    return indices[np.asarray(sequence_ids)[indices] % shard_count == shard_id]


def pooled_states(model, batch):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        states = model.pooled(batch)
        if hasattr(model, "state_projection"):
            states = model.state_projection(states)
    return F.normalize(states.float(), dim=-1)


def classification_metrics(labels, probabilities, raw_labels=None, label_values=None):
    labels = np.asarray(labels, dtype=np.int64)
    supported = (labels >= 0) & (labels < probabilities.shape[1])
    truth, scores = labels[supported], probabilities[supported]
    counts = dict(zip(*[a.tolist() for a in np.unique(truth, return_counts=True)]))
    auc = None
    if len(counts) == probabilities.shape[1]:
        auc = float(roc_auc_score(truth, scores[:, 1])) if scores.shape[1] == 2 else float(
            roc_auc_score(truth, scores, multi_class="ovr", average="macro"))
    result = dict(n=len(labels), native_supported_records=len(truth),
        unsupported_source_class_records=int((~supported).sum()), class_counts=counts,
        metric="AUROC" if probabilities.shape[1] == 2 else "macro AUROC", auroc=auc,
        accuracy=float(accuracy_score(truth, scores.argmax(-1))) if len(truth) else None)
    binary = {}
    if raw_labels is not None:
        if label_values is None or 1 not in label_values:
            raise ValueError("Lab task lacks a source-trained normal class")
        raw_labels = np.asarray(raw_labels)
        if not np.isin(raw_labels, [0, 1, 2]).all():
            raise ValueError("Invalid raw lab class")
        abnormal = (raw_labels != 1).astype(np.int8)
        probability = 1. - probabilities[:, list(label_values).index(1)]
        binary = dict(raw_labels=raw_labels, binary_labels=abnormal, binary_probabilities=probability)
        result.update(binary_n=len(abnormal), binary_abnormal_records=int(abnormal.sum()),
            binary_auroc=float(roc_auc_score(abnormal, probability)) if len(np.unique(abnormal)) == 2 else None,
            binary_accuracy=float(accuracy_score(abnormal, probability >= .5)) if len(abnormal) else None,
            binary_scoring="P(abnormal)=1-P(source normal class); no new head or fitting")
    return result, binary


def replace_label_vectors(semantic, target_specs, source_specs, bank, replacements):
    updated, changes = dict(semantic), {}
    for target_name, source_name in replacements.items():
        target = next((s for s in target_specs if s["name"] == target_name), None)
        source = next((s for s in source_specs if s["name"] == source_name and s.get("dataset") == "mimic_iv"), None)
        if target is None or source is None:
            raise ValueError("Unknown target task or MIMIC-IV source task")
        if len(target["prototype_keys"]) != 2 or len(source["prototype_keys"]) != 2:
            raise ValueError("Label replacement currently requires two binary tasks")
        for label, key in enumerate(target["prototype_keys"]):
            vector = bank[source["task_id"], label].float()
            if vector.shape != semantic[key].shape:
                raise ValueError("Source and target text dimensions differ")
            updated[key] = vector
        changes[target_name] = dict(source_task=source_name, source_task_id=source["task_id"],
            original_label_texts=target.get("label_texts"), replacement_label_texts=source["label_texts"],
            vector_source="frozen checkpoint task_prototypes", class_order="negative, positive")
    return updated, changes


def frozen_evaluate(args):
    if args.dataset == "pds" and args.cache_directory is None:
        raise ValueError("PDS requires an explicit trial-specific SAE classification cache")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    started = time.monotonic()
    cache, semantic, model, mapping, checkpoint, appended = frozen_bundle(
        args.root, args.weights, args.dataset, args.max_events,
        checkpoint_override=args.checkpoint, cache_directory=getattr(args, "cache_directory", None))
    split = getattr(args, "split", "test")
    dataset = DATASETS[args.dataset].from_cache(
        cache, split=split, max_events=args.max_events, component_mapping=mapping
    )
    columns = cache[split]["columns"]
    labels = np.asarray(columns["label"], dtype=np.int64)
    specs = cache["metadata"]["task_specs"]
    trial = None
    if args.dataset == "pds":
        from ehr_state.datasets.pds.task_info import SAE_PROTOCOL, SAE_TASK

        trial = str(cache["metadata"]["trial_id"])
        if (len(specs) != 1 or specs[0]["name"] != SAE_TASK or not specs[0].get("binary")
                or cache["metadata"].get("task_protocol") != SAE_PROTOCOL):
            raise ValueError("Expected the PDS visit-level SAE classification cache")
    if "raw_label" in columns:
        branch = cache["metadata"]["task_protocol"].split("_")[1]
        specs = [dict(s, name=s["name"].replace("lab_", "lab_"+branch+"_", 1)) for s in specs]
    tasks = [(i, s) for i, s in enumerate(specs) if s["type"] == "classification"
             and s["name"].casefold() != "diagnosis"
             and (not args.tasks or s["name"] in args.tasks)]
    if not tasks:
        raise ValueError("No eligible classification tasks")
    original_semantic, label_changes = semantic, {}
    if getattr(args, "label_overrides", None) is not None:
        replacements = json.loads(read_text(args.label_overrides))
        if set(replacements) - {s["name"] for _, s in tasks}:
            raise ValueError("Label override names a task outside this evaluation")
        resolved = json.loads(read_text(os.path.join(args.weights, "resolved_config.json")))
        source_specs = json.loads(read_text(os.path.join(os.fspath(resolved["sampled_cache"]), "task_specs.json")))
        if os.path.splitext(checkpoint)[1] == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
                bank = handle.get_tensor("task_prototypes")
        else:
            bank = load_checkpoint_weights(checkpoint)["task_prototypes"]
        semantic, label_changes = replace_label_vectors(semantic, specs, source_specs, bank, replacements)
        del bank
    rng = np.random.default_rng(args.seed)
    selected, keys, representatives = {}, {}, []
    record_to_history = np.full(len(labels), -1, dtype=np.int64)
    for task_id, spec in tasks:
        available = np.flatnonzero(np.asarray(columns["task_id"]) == task_id)
        available = shard_indices(available, columns["sequence_index"], args.shard_id, args.shard_count)
        indices = available if not args.samples else stratified_indices(available, labels, args.samples, rng)
        selected[task_id] = indices
        for index in indices:
            key = history_key(columns, index)
            if key not in keys:
                keys[key] = len(representatives)
                representatives.append(int(index))
            record_to_history[index] = keys[key]
    print(json.dumps(dict(stage="prepared", dataset=args.dataset, tasks=len(tasks),
                          records=sum(map(len, selected.values())), histories=len(keys))), flush=True)
    features = np.full((len(keys), model.config.dim), np.nan, dtype=np.float32)
    lengths = np.zeros(len(keys), dtype=np.int32)
    device = next(model.parameters()).device
    pending, pending_ids, tokens, checked = [], [], 0, False

    def flush():
        nonlocal pending, pending_ids, tokens, checked
        if not pending:
            return
        # Dummy collator labels never enter model.pooled or its attention input.
        packed = collate([dict(s, task_ids=[0], labels=[0]) for s in pending])
        batch = {key: value.to(device) for key, value in packed.items()}
        values = pooled_states(model, batch)
        if not checked:
            example = {key: value.to(device) for key, value in collate_sequences([pending[0]]).items()}
            alone = pooled_states(model, example)
            agreement = float(F.cosine_similarity(values[:1], alone).item())
            if agreement < .999:
                raise ValueError(f"Packed/individual representation mismatch: {agreement}")
            checked = True
            print(json.dumps(dict(stage="packing_verified", cosine=agreement)), flush=True)
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite patient states")
        features[pending_ids] = values.cpu().numpy()
        pending, pending_ids, tokens = [], [], 0

    order = sorted(range(len(representatives)), key=lambda h: (
        int(columns["sequence_index"][representatives[h]]), history_key(columns, representatives[h])))
    for position, history_id in enumerate(order):
        index = representatives[history_id]
        try:
            sample = dataset[index]
        except ValueError as error:
            if str(error) not in {
                "No matching sequence in the fixed patient split",
                "Empty history at the permitted prediction boundary",
            }:
                raise
            continue
        size = len(sample["event_ids"])
        if pending and (tokens + size > args.tokens_per_batch or len(pending) == 128):
            flush()
        lengths[history_id] = size
        pending.append(sample)
        pending_ids.append(history_id)
        tokens += size
        if position and position % 5000 == 0:
            print(json.dumps(dict(stage="encoding", completed=position, total=len(order),
                                  seconds=time.monotonic()-started)), flush=True)
    flush()
    report = dict(dataset=args.dataset, pretrained_signature=file_signature(checkpoint),
        checkpoint=str(checkpoint), seed=args.seed, split=split, optimizer_steps=0,
        trainable_parameters=0, projection=hasattr(model, "state_projection"), source_component_ids_preserved=True,
        unseen_component_texts_appended=appended, full_benchmark=args.samples == 0 and args.shard_count == 1,
        shard_id=args.shard_id, shard_count=args.shard_count,
        max_events=args.max_events, temperature=.07, task_protocol=cache["metadata"].get("task_protocol", "native"),
        domain="internal" if args.dataset in ("mimic_iv", "eicu") else "external",
        source_tasks_seen=args.dataset in ("mimic_iv", "eicu"),
        scoring=("cosine(source-trained projection(final valid state), fixed label embedding)"
                 if hasattr(model, "state_projection") else "cosine(final valid state, fixed label embedding)"),
        unique_histories=len(keys), encoded_histories=int((lengths > 0).sum()),
        packed_individual_parity_checked=checked, results={})
    if label_changes:
        report.update(label_prototype_overrides=label_changes, ground_truth_unchanged=True,
                      same_states_for_both_label_sets=True,
                      label_overrides_signature=file_signature(args.label_overrides))
    if getattr(args, "cache_directory", None) is not None:
        report.update(evaluation_cache=str(args.cache_directory),
                      evaluation_cache_signature=file_signature(os.path.join(args.cache_directory, "downstream.pt")),
                      sample_cap_per_task=cache["metadata"].get("sample_cap_per_task"))
    if trial is not None:
        report["trial_id"] = trial
    for task_id, spec in tasks:
        indices = selected[task_id]
        history_ids = record_to_history[indices]
        valid = lengths[history_ids] > 0
        kept, dropped = indices[valid], indices[~valid]
        prototypes = F.normalize(torch.stack([semantic[key] for key in spec["prototype_keys"]]).to(device).float(), dim=-1)
        original_prototypes = (F.normalize(torch.stack([original_semantic[key] for key in spec["prototype_keys"]]).to(device).float(), dim=-1)
                               if spec["name"] in label_changes else None)
        parts, original_parts = [], []
        with torch.inference_mode():
            for start in range(0, len(kept), 8192):
                states = torch.from_numpy(features[history_ids[valid][start:start+8192]]).to(device)
                parts.append((states @ prototypes.T).cpu().numpy())
                if original_prototypes is not None:
                    original_parts.append((states @ original_prototypes.T).cpu().numpy())
        cosine = np.concatenate(parts) if parts else np.empty((0, len(prototypes)), dtype=np.float32)
        probabilities = torch.softmax(torch.from_numpy(cosine) / .07, dim=-1).numpy()
        truth = labels[kept]
        raw = np.asarray(columns["raw_label"])[kept] if "raw_label" in columns else None
        result, binary = classification_metrics(truth, probabilities, raw, spec.get("label_values"))
        if trial is not None:
            result["auprc"] = (
                float(average_precision_score(truth, probabilities[:, 1]))
                if len(np.unique(truth)) == 2 else None
            )
        if original_prototypes is not None:
            original_cosine = (np.concatenate(original_parts) if original_parts
                               else np.empty((0, len(original_prototypes)), dtype=np.float32))
            original_probabilities = torch.softmax(torch.from_numpy(original_cosine) / .07, dim=-1).numpy()
            original_metrics, _ = classification_metrics(truth, original_probabilities, raw, spec.get("label_values"))
            result.update(original_labels=original_metrics,
                          delta_auroc=result["auroc"]-original_metrics["auroc"]
                          if result["auroc"] is not None and original_metrics["auroc"] is not None else None)
            binary.update(original_cosine=original_cosine, original_probabilities=original_probabilities)
        result.update(requested=len(indices), skipped=len(dropped),
            mean_input_events=float(lengths[history_ids[valid]].mean()) if len(kept) else None,
            predicted_class_counts={str(i): int((cosine.argmax(-1) == i).sum()) for i in range(len(prototypes))})
        task_name = spec["name"] if trial is None else f"trial_{trial}__{spec['name']}"
        directory = os.path.join(args.root, "outputs", args.dataset, args.model_name, str(args.seed), task_name)
        if args.shard_count > 1:
            directory = os.path.join(directory, "attempts", f"shard_{args.shard_id}_of_{args.shard_count}")
        os.makedirs(os.path.join(directory, "metrics"), exist_ok=True)
        np.savez(os.path.join(directory, "predictions.npz"), source_test_record_indices=kept, labels=truth,
                 cosine=cosine, probabilities=probabilities, skipped_record_indices=dropped, **binary)
        protocol = {key: value for key, value in report.items() if key != "results"}
        write_text(os.path.join(directory, "metrics/metrics.json"), json.dumps(dict(result, protocol=protocol), indent=2))
        report["results"][spec["name"]] = result
        print(json.dumps(dict(task=spec["name"], **result)), flush=True)
    report["elapsed_seconds"] = time.monotonic() - started
    os.makedirs((os.path.dirname(args.output) or "."), exist_ok=True)
    write_text(args.output, json.dumps(report, indent=2))
    print(json.dumps(dict(completed=True, dataset=args.dataset, output=str(args.output))), flush=True)


def evaluate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--cache-directory")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--label-overrides", help="JSON mapping target tasks to binary MIMIC-IV task names; keeps original labels as paired controls")
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--max-events", type=int, default=32768)
    parser.add_argument("--tokens-per-batch", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args(argv)
    if args.max_events > args.tokens_per_batch or args.max_events < 1:
        raise ValueError("Invalid event/token budget")
    if not 0 <= args.shard_id < args.shard_count:
        raise ValueError("Invalid inference shard")
    frozen_evaluate(args)


def merge_task(
    directory, columns, task_id, spec, shard_count, checkpoint_signature, cache_signature,
    *, checkpoint_path=None, cache_path=None,
):
    pieces, skipped, protocols = [], [], []
    for shard in range(shard_count):
        source = os.path.join(directory, "attempts", f"shard_{shard}_of_{shard_count}")
        metrics = json.loads(read_text(os.path.join(source, "metrics/metrics.json")))
        protocol = metrics["protocol"]
        if "pretrained_signature" in protocol:
            same_inputs = (
                protocol["pretrained_signature"] == checkpoint_signature
                and protocol["evaluation_cache_signature"] == cache_signature
            )
        else:
            same_inputs = (
                checkpoint_path is not None and cache_path is not None
                and os.path.realpath(protocol["checkpoint"]) == os.path.realpath(checkpoint_path)
                and os.path.join(os.path.realpath(protocol["evaluation_cache"]), "downstream.pt") == os.path.realpath(cache_path)
            )
        if not same_inputs or protocol["optimizer_steps"] != 0 or protocol["trainable_parameters"] != 0:
            raise ValueError("Inconsistent checkpoint/cache or non-frozen inference")
        protocols.append(protocol)
        with np.load(os.path.join(source, "predictions.npz")) as saved:
            pieces.append({key: saved[key] for key in saved.files if key != "skipped_record_indices"})
            skipped.append(saved["skipped_record_indices"])
    arrays = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
    order = np.argsort(arrays["source_test_record_indices"])
    arrays = {key: values[order] for key, values in arrays.items()}
    arrays["skipped_record_indices"] = np.sort(np.concatenate(skipped))
    kept, dropped = arrays["source_test_record_indices"], arrays["skipped_record_indices"]
    expected = np.flatnonzero(np.asarray(columns["task_id"]) == task_id)
    np.testing.assert_array_equal(np.sort(np.r_[kept, dropped]), expected)
    np.testing.assert_array_equal(arrays["labels"], np.asarray(columns["label"])[kept])
    raw = arrays.get("raw_labels")
    if "raw_label" in columns:
        np.testing.assert_array_equal(raw, np.asarray(columns["raw_label"])[kept])
    p = arrays["probabilities"]
    logits = arrays["cosine"] / .07
    logits -= logits.max(1, keepdims=True)
    exp = np.exp(logits)
    np.testing.assert_allclose(p, exp / exp.sum(1, keepdims=True), atol=2e-6, equal_nan=False)
    result, binary = classification_metrics(arrays["labels"], p, raw, spec.get("label_values"))
    for key, values in binary.items():
        np.testing.assert_allclose(arrays[key], values, atol=1e-7)
    capped = protocols[0].get("sample_cap_per_task") not in (None, 0)
    protocol = dict(protocols[0], shard_count=shard_count, shards_merged=True,
                    full_benchmark=not capped, full_fixed_test_cache=True, fixed_capped_test_cache=capped,
                    unique_histories=sum(p["unique_histories"] for p in protocols),
                    encoded_histories=sum(p["encoded_histories"] for p in protocols))
    protocol.pop("shard_id", None)
    result.update(requested=len(expected), skipped=len(dropped), protocol=protocol)
    os.makedirs(os.path.join(directory, "metrics"), exist_ok=True)
    np.savez(os.path.join(directory, "predictions.npz"), **arrays)
    write_text(os.path.join(directory, "metrics/metrics.json"), json.dumps(result, indent=2))
    files = {}
    for name in ["predictions.npz", "metrics/metrics.json"]:
        path = os.path.join(directory, name)
        stat = os.stat(path)
        files[name] = dict(size=stat.st_size, stamp=[stat.st_size, stat.st_mtime_ns])
    return result, files


def verify(root, folder, shard_count, cache_root=None, model_suffix=""):
    import fcntl

    cache_root = os.fspath(cache_root) if cache_root is not None else os.path.join(root, "input/cache/lab_evaluation")
    index = pd.read_csv(os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu/sequence_index.csv"),
                        dtype=str, keep_default_na=False)
    weights = os.path.join(root, "outputs/posttraining/60M-State")
    checkpoints = {"Best": os.path.join(weights, "checkpoint_best.pt"), "Final": os.path.join(weights, "model.safetensors")}
    identities = {key: file_signature(path) for key, path in checkpoints.items()}
    results, entries = {}, []
    for branch in ["medication", "observation"]:
        cache_path = os.path.join(cache_root, branch, "downstream.pt")
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        cache_signature = file_signature(cache_path)
        columns = cache["test"]["columns"]
        if not (index.iloc[np.asarray(columns["sequence_index"])] .split == "test").all():
            raise ValueError("Evaluation includes non-test patients")
        if not (np.asarray(columns["target_time_ns"]) > np.asarray(columns["anchor_time_ns"])).all():
            raise ValueError("Evaluation target is not strictly future")
        validation_subjects = set(index.iloc[np.asarray(cache["validation"]["columns"]["sequence_index"])].subject_id)
        if validation_subjects.intersection(index.iloc[np.asarray(columns["sequence_index"])].subject_id):
            raise ValueError("Validation and test patients overlap")
        for version in checkpoints:
            model_name = "EHR-State-State-" + version + model_suffix
            summary = {}
            for task_id, original in enumerate(cache["metadata"]["task_specs"]):
                name = original["name"].replace("lab_", "lab_"+branch+"_", 1)
                directory = os.path.join(root, "outputs/mimic_iv", model_name, "42", name)
                result, files = merge_task(directory, columns, task_id, original, shard_count,
                                           identities[version], cache_signature,
                                           checkpoint_path=checkpoints[version], cache_path=cache_path)
                summary[name] = {key: value for key, value in result.items() if key != "protocol"}
                entries.append(dict(benchmark="mimic_iv", model=model_name, display_model=model_name,
                    seed=42, task=name, kind="current_result", status="verified", source=str(directory),
                    target=str(directory), metrics_file=str(os.path.join(directory, "metrics/metrics.json")), files=files,
                    protocol="frozen_source_projection_heldout_labs_no_target_training"))
            results[branch+"_"+version] = summary
    os.makedirs(folder, exist_ok=True)
    report = dict(checkpoint_signature=identities, tasks_per_branch=154,
                  verified_task_evaluations=len(entries), results=results)
    write_text(os.path.join(folder, "verified_results.json"), json.dumps(report, indent=2))
    lock = os.path.join(root, "outputs/.layout/publisher.lock")
    os.makedirs((os.path.dirname(lock) or "."), exist_ok=True)
    with open(lock, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        path = os.path.join(root, "outputs/index.json")
        output_index = json.loads(read_text(path))
        keys = {(e["benchmark"], e["model"], e["seed"], e["task"]) for e in entries}
        output_index["entries"] = [e for e in output_index["entries"]
            if (e.get("benchmark"), e.get("model"), e.get("seed"), e.get("task")) not in keys] + entries
        write_text(path, json.dumps(output_index, indent=2))
    print(json.dumps(dict(verified_task_evaluations=len(entries))), flush=True)
    return report


def merge_labs_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard-count", type=int, default=2)
    parser.add_argument("--cache-root")
    parser.add_argument("--model-suffix", default="")
    args = parser.parse_args(argv)
    verify(args.root, args.output, args.shard_count, args.cache_root, args.model_suffix)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    commands = {"evaluate": evaluate_main, "merge-labs": merge_labs_main}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    command = parser.parse_args(args[:1]).command
    commands[command](args[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
