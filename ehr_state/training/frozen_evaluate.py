"""Frozen source-trained semantic scoring with shared histories and packed inference."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from ehr_state.training.direct_cosine import digest, exact_history, frozen_bundle, stratified_indices
from ehr_state.training.ntp import collate_sequences
from ehr_state.training.supervised import collate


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


def run(args):
    if args.dataset == "pds" and args.cache_directory is None:
        raise ValueError("PDS requires an explicit trial-specific SAE classification cache")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    started = time.monotonic()
    cache, semantic, model, mapping, checkpoint, appended = frozen_bundle(
        args.root, args.weights, args.dataset, args.max_events,
        checkpoint_override=args.checkpoint, cache_directory=getattr(args, "cache_directory", None))
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected a fully frozen semantic model")
    split = getattr(args, "split", "test")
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
        replacements = json.loads(args.label_overrides.read_text())
        if set(replacements) - {s["name"] for _, s in tasks}:
            raise ValueError("Label override names a task outside this evaluation")
        resolved = json.loads((args.weights / "resolved_config.json").read_text())
        source_specs = json.loads((Path(resolved["sampled_cache"]) / "task_specs.json").read_text())
        if checkpoint.suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
                bank = handle.get_tensor("task_prototypes")
        else:
            bank = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]["task_prototypes"]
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
    skipped = {}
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
        record = {key: values[index] for key, values in columns.items()}
        sequence_id = int(record["sequence_index"])
        if sequence_id < 0:
            skipped[history_id] = "No matching hospital admission in the fixed test split"
            continue
        sequences = cache["sequences"]
        if hasattr(sequences, "index") and not callable(sequences.index):
            if str(sequences.index.iloc[sequence_id].split) != ("val" if split == "validation" else split):
                raise ValueError("Evaluation history belongs to a different patient split")
        try:
            sample = exact_history(sequences[sequence_id], record, args.max_events)
        except ValueError as error:
            if "Empty history" not in str(error):
                raise
            skipped[history_id] = "Empty history before the permitted prediction boundary"
            continue
        for key in ("item_ids", "unit_ids", "value_text_ids"):
            sample[key] = mapping[np.asarray(sample[key], dtype=np.int64)]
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
    report = dict(dataset=args.dataset, pretrained_sha256=digest(checkpoint),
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
                      label_overrides_sha256=digest(args.label_overrides))
    if getattr(args, "cache_directory", None) is not None:
        report.update(evaluation_cache=str(args.cache_directory),
                      evaluation_cache_sha256=digest(args.cache_directory / "downstream.pt"),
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
        directory = args.root / "outputs" / args.dataset / args.model_name / str(args.seed) / task_name
        if args.shard_count > 1:
            directory = directory / "attempts" / f"shard_{args.shard_id}_of_{args.shard_count}"
        (directory / "metrics").mkdir(parents=True, exist_ok=True)
        np.savez(directory / "predictions.npz", source_test_record_indices=kept, labels=truth,
                 cosine=cosine, probabilities=probabilities, skipped_record_indices=dropped, **binary)
        protocol = {key: value for key, value in report.items() if key != "results"}
        (directory / "metrics/metrics.json").write_text(json.dumps(dict(result, protocol=protocol), indent=2))
        report["results"][spec["name"]] = result
        print(json.dumps(dict(task=spec["name"], **result)), flush=True)
    report["elapsed_seconds"] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(completed=True, dataset=args.dataset, output=str(args.output))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=["mimic_iv", "eicu", "ehrshot", "renji", "pds"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--cache-directory", type=Path)
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--label-overrides", type=Path,
                        help="JSON mapping target tasks to binary MIMIC-IV task names; keeps original labels as paired controls")
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--max-events", type=int, default=32768)
    parser.add_argument("--tokens-per-batch", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.max_events > args.tokens_per_batch or args.max_events < 1:
        raise ValueError("Invalid event/token budget")
    if not 0 <= args.shard_id < args.shard_count:
        raise ValueError("Invalid inference shard")
    run(args)


if __name__ == "__main__":
    main()
