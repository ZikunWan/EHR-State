"""Frozen semantic evaluation, optionally reusing a source-trained projection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score, roc_auc_score

from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import PrecomputedEmbeddingAdapter
from ehr_state.training.ntp import SEQUENCE_FIELDS, collate_sequences


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def exact_history(sequence, record, max_events):
    times = np.asarray(sequence["times"], dtype=float)
    keep = np.isfinite(times) & (times >= 0)
    if "cutoff_time_ns" in record and int(record["cutoff_time_ns"]) >= 0:
        start = int(np.datetime64(sequence["start_time"], "ns").astype(np.int64))
        hours = (int(record["cutoff_time_ns"]) - start) / 3_600_000_000_000
        if "_cutoff_times_hours" in sequence:
            keep &= np.asarray(sequence["_cutoff_times_hours"]) <= hours
        else:
            keep &= times <= float(sequence.get("time_origin_days", 0.0)) + hours / 24.0
    elif "cutoff" in record:
        keep &= np.arange(len(times)) < int(record["cutoff"])
    elif "cutoff_age" in record:
        keep &= times <= float(record["cutoff_age"])
    else:
        raise ValueError("No explicit prediction boundary")
    if "input_idx_ranges" in record or "event_ranges" in record:
        if "source_indices" not in sequence:
            raise ValueError("Range-indexed inputs require the original source indices")
        source = np.asarray(sequence["source_indices"], dtype=np.int64)
        selected = source == -1
        if "event_ranges" in record:
            ranges = json.loads(str(record["event_ranges"]))
        else:
            ranges = []
            for part in str(record["input_idx_ranges"]).split(";"):
                if part.strip():
                    pair = part.strip().split("-", 1)
                    ranges.append((int(pair[0]), int(pair[-1])))
        for left, right in ranges:
            if left < 0 or right < left:
                raise ValueError("Invalid source row range")
            selected |= (source >= left) & (source <= right)
        keep &= selected
    positions = np.flatnonzero(keep)
    if not len(positions):
        raise ValueError("Empty history at the permitted prediction boundary")
    positions = positions[-max_events:]
    return {key: np.asarray(sequence[key])[positions] for key in SEQUENCE_FIELDS}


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
        from ehr_state.datasets.sharded_timeline import ShardedTimelineSequences
        from ehr_state.datasets.longitudinal_timeline import LongitudinalTimelineSequences
        directory = Path(cache_directory) if cache_directory is not None else root / "input/cache" / ("ehr_bench" if dataset == "mimic_iv" else "genhpf")
        cache = torch.load(directory / ("downstream.pt" if cache_directory is not None else "downstream_age_days.pt"), map_location="cpu", weights_only=False)
        canonical = cache["metadata"].get("sequence_cache") == "v5_diagnoses"
        components = source_payload if canonical or dataset == "eicu" else native
        metadata, target_matrix = components["metadata"], components["embedding_matrix"]
        if canonical:
            sequences = LongitudinalTimelineSequences(source_directory, split=None)
        elif dataset == "mimic_iv":
            sequences = ShardedTimelineSequences(root / "input/cache/ehr_bench/patient/adapter_age_days", split=None)
        else:
            sequences = LongitudinalTimelineSequences(source_directory, split=None)
            parent = dict(zip(sequences.index.sequence_id, sequences.index.index))
            stays = {r.source_sequence_id.split(":")[-1]: (parent[r.sequence_id], float(r.base_days))
                     for r in sequences.segments.itertuples() if r.source_sequence_id.startswith("eicu:stay:")
                     and sequences.index.iloc[parent[r.sequence_id]].split == "test"}
            index_path = root / "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/legacy_eicu/sequence_index.csv"
            if not index_path.exists():
                index_path = root / "input/cache/timeline_mimic_iv_eicu/v2/ntp_adapter_age_days/sequence_index.csv"
            old = pd.read_csv(index_path,
                              dtype=str, keep_default_na=False)
            pairs = [stays.get(stay, (-1, np.nan)) for stay in old.stay_id]
            old_ids = np.asarray(cache["test"]["columns"]["sequence_index"], dtype=np.int64)
            cache["test"]["columns"] = dict(cache["test"]["columns"])
            columns = cache["test"]["columns"]
            columns["sequence_index"] = np.asarray([p[0] for p in pairs], dtype=np.int64)[old_ids]
            columns["cutoff_age"] = np.asarray([p[1] for p in pairs])[old_ids] + columns["cutoff_hours"] / 24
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
    expected = model.state_dict()
    encoder_state = {key: value for key, value in state.items() if key.startswith("encoder.")}
    if set(encoder_state) != {key for key in expected if key.startswith("encoder.")}:
        raise ValueError("Encoder state keys differ from the checkpoint")
    for key, value in encoder_state.items():
        if value.shape != expected[key].shape:
            raise ValueError(f"Encoder shape mismatch: {key}")
    missing = model.load_state_dict(encoder_state, strict=False).missing_keys
    if missing != ["component_embedding.weight"]:
        raise ValueError(f"Unexpected unloaded weights: {missing}")
    if "state_projection.weight" in state:
        projection = torch.nn.Linear(values["dim"], values["text_dim"])
        projection.load_state_dict({key: state["state_projection." + key] for key in ("weight", "bias")}, strict=True)
        model.state_projection = projection
    model.requires_grad_(False)
    model.eval()
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Direct evaluation must have zero trainable parameters")
    device = torch.device("cuda:0")
    model.to(device)
    del state, matrix, target_matrix, expected, encoder_state
    return cache, semantic, model, mapping, checkpoint, appended


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    root = args.root
    cache, semantic, model, mapping, checkpoint, appended = frozen_bundle(root, args.weights, args.dataset, args.max_events, getattr(args,"cache_directory",None))
    device = next(model.parameters()).device
    columns = cache["test"]["columns"]
    labels = np.asarray(columns["label"], dtype=np.int64)
    tasks = cache["metadata"]["task_specs"]
    report = dict(dataset=args.dataset, pretrained_sha256=digest(checkpoint), seed=args.seed,
        split="test", optimizer_steps=0, trainable_parameters=0, projection=hasattr(model,"state_projection"),
        scoring="cosine(source-trained projection(final valid patient state), fixed target label embedding)" if hasattr(model,"state_projection") else "cosine(final valid patient state, fixed cached label embedding)",
        sample_protocol="All eligible test records; no target fitting" if args.samples==0 else "Proportional label-stratified test subset; at least one per available class; no fitting",
        temperature=0.07, max_events=args.max_events, recent_fraction=1.0,
        source_component_ids_preserved=True, unseen_component_texts_appended=appended,
        unknown_numeric_features="Unseen code-unit pairs use the pretrained unknown-feature row unchanged",
        full_benchmark=args.samples==0, task_protocol=cache["metadata"].get("task_protocol","legacy"), results={})
    for task_name in args.tasks:
        task_id = next(i for i, spec in enumerate(tasks) if spec["name"] == task_name)
        spec = tasks[task_id]
        if spec["type"] != "classification":
            raise ValueError("Only classification smoke evaluation is supported")
        available = np.flatnonzero(np.asarray(columns["task_id"]) == task_id)
        selected = available if args.samples==0 else stratified_indices(available, labels, args.samples, rng)
        prototypes = F.normalize(torch.stack([semantic[key] for key in spec["prototype_keys"]]).to(device).float(), dim=-1)
        scores, kept, skipped, lengths = [], [], [], []
        for start in range(0, len(selected), args.batch_size):
            samples, indices = [], []
            for index in selected[start:start + args.batch_size]:
                record = {key: values[int(index)] for key, values in columns.items()}
                sequence = cache["sequences"][int(record["sequence_index"])]
                try:
                    sample = exact_history(sequence, record, args.max_events)
                except ValueError as error:
                    if "Empty history" not in str(error):
                        raise
                    skipped.append(int(index))
                    continue
                for key in ["item_ids", "unit_ids", "value_text_ids"]:
                    sample[key] = mapping[np.asarray(sample[key], dtype=np.int64)]
                lengths.append(len(sample["event_ids"]))
                samples.append(sample)
                indices.append(int(index))
            if not samples:
                continue
            batch = {key: value.to(device) for key, value in collate_sequences(samples).items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                states = model.pooled(batch)
                if hasattr(model,"state_projection"):
                    states = model.state_projection(states)
            with torch.inference_mode():
                # Keep close semantic similarities in FP32; autocast would
                # otherwise round the dot products back to BF16.
                similarities = F.normalize(states.float(), dim=-1) @ prototypes.T
            if not torch.isfinite(similarities).all():
                raise ValueError("Non-finite cosine scores")
            scores.append(similarities.cpu().numpy())
            kept.extend(indices)
        cosine = np.concatenate(scores)
        truth = labels[kept]
        probabilities = torch.softmax(torch.from_numpy(cosine) / 0.07, dim=-1).numpy()
        values, counts = np.unique(truth, return_counts=True)
        auc = None
        if spec.get("binary") and len(values) == 2:
            auc = float(roc_auc_score(truth, probabilities[:, 1]))
        elif len(values) == cosine.shape[1]:
            auc = float(roc_auc_score(truth, probabilities, average="macro", multi_class="ovr", labels=np.arange(cosine.shape[1])))
        result = dict(n=len(truth), requested=len(selected), empty_histories_skipped=len(skipped),
            class_counts={str(k): int(v) for k, v in zip(values, counts)},
            metric="AUROC" if spec.get("binary") else "macro AUROC", auroc=auc,
            accuracy=float(accuracy_score(truth, cosine.argmax(-1))),
            mean_input_events=float(np.mean(lengths)), input_tokens=int(sum(lengths)),
            mean_cosine=cosine.mean(axis=0).tolist(),
            predicted_class_counts={str(i): int((cosine.argmax(-1) == i).sum()) for i in range(cosine.shape[1])})
        out = root / "outputs" / args.dataset / args.model_name / str(args.seed) / task_name
        (out / "metrics").mkdir(parents=True, exist_ok=True)
        np.savez(out / "predictions.npz", source_test_record_indices=np.asarray(kept), labels=truth, cosine=cosine, probabilities=probabilities)
        (out / "metrics/metrics.json").write_text(json.dumps(dict(result, protocol=report), indent=2))
        report["results"][task_name] = result
        print(json.dumps(dict(task=task_name, **result)), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(completed=True, dataset=args.dataset, output=str(args.output))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", choices=["ehrshot", "renji"], required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-events", type=int, default=16384)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--model-name", default="EHR-State-100M-ZeroShot")
    parser.add_argument("--cache-directory", type=Path, help="Explicit cache override for historical task protocols")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
