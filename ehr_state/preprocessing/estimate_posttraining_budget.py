"""Sample post-training histories, estimate the token budget, and optionally export."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from ehr_state.datasets.eicu.task_info import TASK_INFO as EICU
from ehr_state.datasets.mimic_iv.task_info import TASK_INFO as MIMIC
from ehr_state.preprocessing.build_posttraining_cache import write_json
from ehr_state.utils import file_signature, read_text, write_text


def balanced_counts(available, total):
    """Keep small tasks in full and allocate the exact remaining count evenly."""
    available = np.asarray(available, dtype=np.int64)
    if total <= 0 or total > int(available.sum()):
        raise ValueError("Requested labels exceed the available training records")
    left, right = 0, int(available.max())
    while left < right:
        middle = (left + right + 1) // 2
        if int(np.minimum(available, middle).sum()) <= total:
            left = middle
        else:
            right = middle - 1
    counts = np.minimum(available, left)
    extra = total - int(counts.sum())
    counts[np.flatnonzero(available > left)[:extra]] += 1
    return counts


def length_summary(lengths, limit):
    lengths = np.asarray(lengths, dtype=np.int64)
    effective = np.minimum(lengths, limit)
    return dict(inputs=len(lengths), raw_tokens=int(lengths.sum()), input_tokens=int(effective.sum()),
        mean_tokens=float(effective.mean()) if len(lengths) else 0,
        truncated_inputs=int((lengths > limit).sum()))


def packed_steps(lengths, *, seed, token_budget, sample_budget, world_size, accumulation):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    batches, used, count = 0, 0, 0
    for length in lengths[order]:
        length = int(length)
        if length > token_budget or length <= 0:
            raise ValueError("Invalid packed input length")
        if count and (used + length > token_budget or count == sample_budget):
            batches += 1
            used, count = 0, 0
        used += length
        count += 1
    batches += bool(count)
    steps = math.ceil(batches / (world_size * accumulation))
    return dict(gpu_microbatches=batches, optimizer_steps=steps,
        token_utilization=float(lengths.sum()) / (steps * world_size * accumulation * token_budget))


def estimate(args):
    root, cache = args.root, args.cache
    clinical = json.loads(read_text(os.path.join(cache, "clinical_complete.json")))
    targets = json.loads(read_text(os.path.join(cache, "measurement_targets.json")))
    files = json.loads(read_text(os.path.join(cache, "measurement_files.json")))
    rng = np.random.default_rng(args.seed)
    clinical_rows, task_reports = [], []
    native = torch.load(os.path.join(root, "input/cache/ehr_bench/downstream_age_days.pt"), map_location="cpu", weights_only=False)
    native_lengths = native["train"]["columns"]["sample_length"]
    for task, report in zip(clinical["tasks"], clinical["files"]):
        frame = pq.read_table(os.path.join(cache, report["file"])).to_pandas()
        # eICU must first be checked on its new hospital-age timeline: the
        # original stay cache's relative clock does not guarantee a nonempty
        # prefix at the new absolute observation boundary.
        selected = (np.sort(rng.choice(len(frame), min(args.cap, len(frame)), replace=False))
                    if task["dataset"] == "mimic_iv" and not args.total_labels else np.arange(len(frame)))
        rows = frame.iloc[selected].copy()
        rows["budget_task_id"] = task["task_id"]
        rows["length"] = native_lengths[rows.source_record_index.to_numpy()] if task["dataset"] == "mimic_iv" else 0
        clinical_rows.append(rows)
        task_reports.append(dict(group="classification", dataset=task["dataset"], task_id=task["task_id"], name=task["name"], selected_labels=len(rows)))
    clinical_rows = pd.concat(clinical_rows, ignore_index=True)
    # eICU histories combine ICU stays only within the same hospital admission.
    # Count the events before each requested age directly in immutable segments.
    eicu_mask = clinical_rows.sequence_source.eq(0)
    eicu = clinical_rows.loc[eicu_mask, ["sequence_index", "cutoff_age_days"]]
    queries = eicu.drop_duplicates().reset_index(drop=True)
    query_ids = queries.groupby("sequence_index", sort=False).indices
    adapter = os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu")
    index = pd.read_csv(os.path.join(adapter, "sequence_index.csv"), dtype=str, keep_default_na=False)
    segments = pd.read_csv(os.path.join(adapter, "segments.csv"), dtype=str, keep_default_na=False)
    work = defaultdict(list)
    for sequence_index, qids in query_ids.items():
        row = index.iloc[int(sequence_index)]
        if row.dataset != "eicu" or row.split != "train":
            raise ValueError("eICU query outside source training cohort")
        start, count = int(row.segment_start), int(row.segment_count)
        for part in segments.iloc[start:start + count].itertuples():
            work[part.file].append((int(part.row_start), int(part.row_count), float(part.base_days), qids))
    query_lengths = np.zeros(len(queries), dtype=np.int64)
    cutoffs = queries.cutoff_age_days.to_numpy()
    for count, (filename, jobs) in enumerate(work.items(), 1):
        offsets = pq.read_table(os.path.join((os.path.dirname(adapter) or "."), "layer2", filename), columns=["time_offset_minutes"])["time_offset_minutes"].to_numpy()
        for start, length, base, qids in jobs:
            ages = base + offsets[start:start + length] / 1440.0
            query_lengths[qids] += np.searchsorted(ages, cutoffs[qids], side="right")
        if count % 250 == 0:
            print(json.dumps(dict(stage="clinical_lengths", shards=count, total=len(work))), flush=True)
    queries["length"] = query_lengths
    merged = eicu.merge(queries, on=["sequence_index", "cutoff_age_days"], how="left", validate="many_to_one")
    clinical_rows.loc[eicu_mask, "length"] = merged.length.to_numpy()
    quotas = None
    if args.total_labels:
        available = [int(((clinical_rows.budget_task_id == report["task_id"]) & (clinical_rows.length > 0)).sum()) for report in task_reports]
        available += [sum(target["label_counts"].values()) for target in targets]
        quotas = balanced_counts(available, args.total_labels)
        args.cap = int(quotas.max())
    excluded_empty, keep_rows = {}, []
    for report in task_reports:
        task_rows = clinical_rows.loc[clinical_rows.budget_task_id.eq(report["task_id"])]
        excluded_empty[report["name"]] = int((task_rows.length <= 0).sum())
        valid_indices = task_rows.index[task_rows.length > 0].to_numpy()
        cap = int(quotas[report["task_id"]]) if quotas is not None else args.cap
        selected = (np.sort(rng.choice(valid_indices, min(cap, len(valid_indices)), replace=False))
                    if report["dataset"] == "eicu" or quotas is not None else valid_indices)
        keep_rows.extend(selected)
        report["selected_labels"] = len(selected)
        report["empty_histories_excluded_before_sampling"] = excluded_empty[report["name"]]
    clinical_rows = clinical_rows.loc[keep_rows].reset_index(drop=True)
    for report in task_reports:
        lengths = clinical_rows.loc[clinical_rows.budget_task_id.eq(report["task_id"]), "length"].to_numpy()
        report["lengths"] = {str(limit): length_summary(lengths, limit) for limit in args.context_limits}
    print(json.dumps(dict(stage="clinical_complete", selected=len(clinical_rows))), flush=True)
    selections, seen, expected = [], np.zeros(len(targets), dtype=np.int64), []
    for target_id, target in enumerate(targets):
        total = sum(target["label_counts"].values())
        cap = int(quotas[len(clinical["tasks"]) + target_id]) if quotas is not None else args.cap
        selected = np.sort(rng.choice(total, min(cap, total), replace=False))
        selections.append(selected)
        expected.append(len(selected))
    selected_rows = []
    for file_id, report in enumerate(files):
        available = np.zeros(len(targets), dtype=np.int64)
        for key, n in report["counts"].items():
            target, _ = map(int, key.split(":"))
            available[target] += n
        requested = []
        for target in np.flatnonzero(available):
            selected = selections[target]
            left = np.searchsorted(selected, seen[target], side="left")
            right = np.searchsorted(selected, seen[target] + available[target], side="left")
            if right > left:
                requested.append((target, selected[left:right] - seen[target]))
        if requested:
            table = pq.read_table(os.path.join(cache, report["file"]), columns=["sequence_index", "cutoff", "target_id", "label"])
            tids = table["target_id"].to_numpy()
            actual = np.bincount(tids, minlength=len(targets))
            if not np.array_equal(actual, available):
                raise ValueError("Target counts differ from verified metadata")
            order = np.argsort(tids, kind="stable")
            offsets = np.r_[0, available.cumsum()]
            rows = np.concatenate([order[offsets[target] + positions] for target, positions in requested])
            selected_rows.append(np.column_stack([table["sequence_index"].to_numpy()[rows], table["cutoff"].to_numpy()[rows], tids[rows], table["label"].to_numpy()[rows]]))
        seen += available
        if (file_id + 1) % 500 == 0:
            print(json.dumps(dict(stage="measurement_sampling_dry_run", shards=file_id + 1, total=len(files))), flush=True)
    measurement = np.concatenate(selected_rows)
    if args.total_labels and len(clinical_rows) + len(measurement) != args.total_labels:
        raise ValueError("Exact training-label budget not satisfied")
    selected_counts = np.bincount(measurement[:, 2], minlength=len(targets))
    if selected_counts.tolist() != expected:
        raise ValueError("Per-task sample cap not satisfied")
    histories = np.unique(measurement[:, :2], axis=0)
    for i, target in enumerate(targets):
        lengths = measurement[measurement[:, 2] == i, 1]
        task_reports.append(dict(group="medication_response", source=target["source"], name=target["name"],
            code=target["code"], task_id=i, selected_labels=len(lengths),
            lengths={str(limit): length_summary(lengths, limit) for limit in args.context_limits}))
    configurations = []
    clinical_lengths = clinical_rows.length.to_numpy(dtype=np.int64)
    for limit in args.context_limits:
        lengths = np.r_[np.minimum(clinical_lengths, limit), np.minimum(histories[:, 1], limit)]
        configurations.append(dict(context_events=limit,
            classification=length_summary(clinical_lengths, limit),
            medication_response_shared=length_summary(histories[:, 1], limit),
            medication_response_separate=length_summary(measurement[:, 1], limit),
            input_tokens=int(lengths.sum()), encoder_inputs=len(lengths),
            packed=packed_steps(lengths, seed=args.seed, token_budget=args.tokens_per_gpu,
                sample_budget=args.samples_per_gpu, world_size=args.gpus, accumulation=args.accumulation)))
    output = dict(sampling="Uniform within each task, without replacement; keep smaller tasks in full",
        seed=args.seed, cap_per_task=args.cap, classification_labels=len(clinical_rows),
        requested_total_labels=args.total_labels,
        measurement_labels=len(measurement), measurement_histories=len(histories),
        total_labels=len(clinical_rows) + len(measurement),
        empty_clinical_histories_excluded=excluded_empty,
        assumptions=dict(gpus=args.gpus, tokens_per_gpu=args.tokens_per_gpu, samples_per_gpu=args.samples_per_gpu,
            gradient_accumulation=args.accumulation, sharing="Merge medication-response labels with identical (sequence_index, cutoff); keep clinical records separate",
            steps="Simulation with one shuffled pass over selected input histories; actual post-training trainer/config has not been launched"),
        configurations=configurations, tasks=task_reports)
    os.makedirs((os.path.dirname(args.output) or "."), exist_ok=True)
    write_text(args.output, json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    if args.export:
        export_samples(args, clinical_rows, measurement, clinical["tasks"], targets, output)
    print(json.dumps({key: value for key, value in output.items() if key != "tasks"}, ensure_ascii=False), flush=True)


def export_samples(args, clinical, measurement, clinical_tasks, targets, budget):
    out = args.export
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "complete.json")):
        raise FileExistsError("Sampled cache is already complete")
    texts, specs = {}, []
    for task in clinical_tasks:
        info = (MIMIC if task["dataset"] == "mimic_iv" else EICU)[task["name"]]
        prompts = info["candidate_prompts"]
        if task["name"] in {"final_acuity", "imminent_discharge"}:
            # GenHPF uses pandas' lexicographic categorical encoding, rather
            # than the display order of candidate prompts.
            keys = sorted(prompts)
            if task["name"] == "imminent_discharge":
                keys = sorted(keys, key=lambda x: "No Discharge" if x == "No discharge" else x)
            labels = [prompts[key] for key in keys]
        else:
            labels = list(prompts.values())
        if len(labels) != len(task["prototype_keys"]):
            raise ValueError(f"Label semantics differ from numeric classes: {task['name']}")
        task_id = len(specs)
        keys = [f"posttraining:{task_id}:{i}" for i in range(len(labels))]
        texts.update(zip(keys, labels))
        specs.append(dict(task, task_id=task_id, prototype_keys=keys, label_texts=labels))
    offset = len(specs)
    label_lookup = np.full((len(targets), 3), -1, dtype=np.int8)
    for i, target in enumerate(targets):
        labels = target["label_values"]
        label_lookup[i, labels] = np.arange(len(labels))
        keys = [f"posttraining:{offset+i}:{j}" for j in range(len(labels))]
        texts.update(zip(keys, target["prototype_texts"]))
        specs.append(dict(name=target["key"], type="classification", task_id=offset+i,
            group="medication_response", prototype_keys=keys, label_values=labels,
            label_texts=target["prototype_texts"], binary=len(labels) == 2))
    order = np.lexsort((measurement[:, 2], measurement[:, 1], measurement[:, 0]))
    med = measurement[order]
    starts = np.r_[0, np.flatnonzero(np.any(med[1:, :2] != med[:-1, :2], axis=1)) + 1]
    counts = np.diff(np.r_[starts, len(med)])
    n = len(clinical)
    np.savez(os.path.join(out, "inputs.npz"),
        sequence_source=np.r_[clinical.sequence_source.to_numpy(), np.zeros(len(starts))].astype(np.uint8),
        sequence_index=np.r_[clinical.sequence_index.to_numpy(), med[starts, 0]].astype(np.int32),
        cutoff=np.r_[clinical.length.to_numpy(), med[starts, 1]].astype(np.int32),
        label_start=np.r_[np.arange(n), n + starts].astype(np.int32),
        label_count=np.r_[np.ones(n), counts].astype(np.int16))
    mapped = label_lookup[med[:, 2], med[:, 3]]
    if (mapped < 0).any():
        raise ValueError("Selected label is absent from the training class set")
    np.savez(os.path.join(out, "labels.npz"),
        task_id=np.r_[clinical.budget_task_id.to_numpy(), offset + med[:, 2]].astype(np.int16),
        label=np.r_[clinical.label.to_numpy(), mapped].astype(np.int8))
    write_json(os.path.join(out, "task_specs.json"), specs)
    write_json(os.path.join(out, "prototype_texts.json"), texts)
    write_json(os.path.join(out, "budget.json"), budget)
    write_json(os.path.join(out, "complete.json"), dict(format="ehr_state.supervised_histories.v1", split="train",
        cap_per_task=args.cap, seed=args.seed, inputs=n+len(starts), labels=n+len(med), tasks=len(specs),
        signature={os.path.basename(p): file_signature(p) for p in (os.path.join(out, name) for name in os.listdir(out)) if os.path.isfile(p)},
        source_cache=str(args.cache), empty_histories_excluded=budget["empty_clinical_histories_excluded"]))
    print(json.dumps(dict(stage="sampled_cache_exported", inputs=n+len(starts), labels=n+len(med))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cap", type=int, default=10000)
    parser.add_argument("--total-labels", type=int, help="Exact balanced total instead of a fixed per-task cap")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-limits", nargs="+", type=int, default=[4096, 8192, 16384])
    parser.add_argument("--tokens-per-gpu", type=int, default=65536)
    parser.add_argument("--samples-per-gpu", type=int, default=256)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--export")
    estimate(parser.parse_args())


if __name__ == "__main__":
    main()
