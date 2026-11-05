"""Merge disjoint frozen-inference shards and verify against the held-out cache."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ehr_state.training.direct_cosine import digest
from ehr_state.training.frozen_evaluate import classification_metrics


def merge_task(directory, columns, task_id, spec, shard_count, checkpoint_sha, cache_sha):
    pieces, skipped, protocols = [], [], []
    for shard in range(shard_count):
        source = directory / "attempts" / f"shard_{shard}_of_{shard_count}"
        metrics = json.loads((source / "metrics/metrics.json").read_text())
        protocol = metrics["protocol"]
        if (protocol["pretrained_sha256"] != checkpoint_sha or protocol["evaluation_cache_sha256"] != cache_sha
                or protocol["optimizer_steps"] != 0 or protocol["trainable_parameters"] != 0):
            raise ValueError("Inconsistent checkpoint/cache or non-frozen inference")
        protocols.append(protocol)
        with np.load(source / "predictions.npz") as saved:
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
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Non-finite or unnormalized saved probabilities")
    logits = arrays["cosine"] / .07
    logits -= logits.max(1, keepdims=True)
    exp = np.exp(logits)
    np.testing.assert_allclose(p, exp / exp.sum(1, keepdims=True), atol=2e-6)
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
    (directory / "metrics").mkdir(exist_ok=True)
    np.savez(directory / "predictions.npz", **arrays)
    (directory / "metrics/metrics.json").write_text(json.dumps(result, indent=2))
    files = {}
    for name in ["predictions.npz", "metrics/metrics.json"]:
        path = directory / name
        stat = path.stat()
        files[name] = dict(size=stat.st_size, stamp=[stat.st_size, stat.st_mtime_ns], sha256=digest(path))
    return result, files


def verify(root, folder, shard_count, cache_root=None, model_suffix=""):
    cache_root = Path(cache_root) if cache_root is not None else root / "input/cache/lab_evaluation"
    index = pd.read_csv(root / "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu/sequence_index.csv",
                        dtype=str, keep_default_na=False)
    weights = root / "outputs/posttraining/60M-State"
    checkpoints = {"Best": weights / "checkpoint_best.pt", "Final": weights / "model.safetensors"}
    identities = {key: digest(path) for key, path in checkpoints.items()}
    results, entries = {}, []
    for branch in ["medication", "observation"]:
        cache_path = cache_root / branch / "downstream.pt"
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        cache_sha = digest(cache_path)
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
                directory = root / "outputs/mimic_iv" / model_name / "42" / name
                result, files = merge_task(directory, columns, task_id, original, shard_count,
                                           identities[version], cache_sha)
                summary[name] = {key: value for key, value in result.items() if key != "protocol"}
                entries.append(dict(benchmark="mimic_iv", model=model_name, display_model=model_name,
                    seed=42, task=name, kind="current_result", status="verified", source=str(directory),
                    target=str(directory), metrics_file=str(directory / "metrics/metrics.json"), files=files,
                    protocol="frozen_source_projection_heldout_labs_no_target_training"))
            results[branch+"_"+version] = summary
    folder.mkdir(parents=True, exist_ok=True)
    report = dict(checkpoint_sha256=identities, tasks_per_branch=154,
                  verified_task_evaluations=len(entries), results=results)
    (folder / "verified_results.json").write_text(json.dumps(report, indent=2))
    lock = root / "outputs/.layout/publisher.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        path = root / "outputs/index.json"
        output_index = json.loads(path.read_text())
        keys = {(e["benchmark"], e["model"], e["seed"], e["task"]) for e in entries}
        output_index["entries"] = [e for e in output_index["entries"]
            if (e.get("benchmark"), e.get("model"), e.get("seed"), e.get("task")) not in keys] + entries
        path.write_text(json.dumps(output_index, indent=2))
    print(json.dumps(dict(verified_task_evaluations=len(entries))), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shard-count", type=int, default=2)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--model-suffix", default="")
    args = parser.parse_args()
    verify(args.root, args.output, args.shard_count, args.cache_root, args.model_suffix)


if __name__ == "__main__":
    main()
