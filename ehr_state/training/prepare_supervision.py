"""Prepare post-training supervision and held-out validation from dataset outputs."""

import argparse
import os
import shutil
from importlib import import_module

import numpy as np
import torch
from tqdm.auto import tqdm

from ehr_state.config import (
    DATA_CONFIGS,
    TRAIN_CONFIG,
    load_paths,
    load_yaml,
    resolve_paths,
)
from ehr_state.datasets.eicu.task_info import TASK_INFO as EICU_TASKS
from ehr_state.datasets.mimic_iv.dataset import ParquetSequenceStore, exact_history
from ehr_state.datasets.mimic_iv.task_info import TASK_INFO as MIMIC_TASKS
from ehr_state.preprocessing.mimic_iv.build_lab_evaluation_cache import (
    SPLITS,
    read_candidates,
    sample_rows,
)
from ehr_state.preprocessing.mimic_iv.lab_cache_inputs import read_json, write_json
from ehr_state.training.prepare_cache import write_cache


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
    return np.sort(
        np.concatenate(
            [
                rng.choice(available[labels[available] == value], int(quota), replace=False)
                for value, quota in zip(classes, quotas, strict=True)
            ]
        )
    )


def task_spec(spec: dict, labels: list[str], task_id: int) -> dict:
    """Assign the prototype IDs used by both the training and validation caches."""
    return dict(
        spec,
        task_id=task_id,
        prototype_keys=[f"posttraining:{task_id}:{i}" for i in range(len(labels))],
        label_texts=labels,
    )


def clinical_specs(payload: dict, dataset: str, offset: int) -> list[dict]:
    info = MIMIC_TASKS if dataset == "mimic_iv" else EICU_TASKS
    specs = []
    for i, original in enumerate(payload["metadata"]["task_specs"]):
        name = original["name"]
        prompts = {key.casefold(): value for key, value in info[name]["candidate_prompts"].items()}
        names = original.get("label_names", ["no", "yes"])
        labels = [prompts[label.casefold()] for label in names]
        if len(labels) != len(original["label_values"]):
            raise ValueError(f"Clinical label semantics do not match numeric classes for {name}")
        specs.append(task_spec(dict(original, dataset=dataset), labels, offset + i))
    if {spec["name"] for spec in specs} != set(info):
        raise ValueError(f"Expected the configured clinical task panel for {dataset}")
    return specs


def clinical_rows(
    payload: dict,
    store: ParquetSequenceStore,
    dataset: str,
    split: str,
    offset: int,
    *,
    rng: np.random.Generator,
    cap: int,
) -> list[dict]:
    """Keep the native MIMIC ranges and the joint age cutoff used by eICU."""
    native = dataset == "mimic_iv"
    columns = payload["train" if split == "train" else "validation"]["columns"]
    sequences = columns["sequence_index"]
    tasks = columns["task_id"]
    labels = columns["label"].astype(np.int64)
    available = np.arange(len(labels))
    if not payload["metadata"]["global_sequence_index"]:
        raise ValueError(f"Expected global sequence IDs for {dataset}")
    if cap:
        available = np.concatenate(
            [
                stratified_indices(np.flatnonzero(tasks == i), labels, cap, rng)
                for i in range(len(payload["metadata"]["task_specs"]))
            ]
        )
    available = available[np.argsort(sequences[available], kind="stable")]
    patients = store.index
    selected = patients.iloc[sequences[available]]
    if not (selected["split"].eq(split) & selected["dataset"].eq(dataset)).all():
        raise ValueError(f"Sequence IDs do not match the {dataset} {split} split")
    rows = []
    for i in tqdm(available, desc=f"{dataset} {split}", unit="sample"):
        sequence_index = int(sequences[i])
        row = {
            "sequence_source": int(native),
            "sequence_index": sequence_index,
            "task_id": offset + int(tasks[i]),
            "label": int(labels[i]),
        }
        if native:
            row.update(
                cutoff_time_ns=int(columns["cutoff_time_ns"][i]),
                input_idx_ranges=str(columns["input_idx_ranges"][i]),
            )
            if split == "train":
                # The dataset producer counted the same explicit positions.
                row["history_length"] = int(columns["sample_length"][i])
        else:
            age = float(columns["cutoff_age"][i])
            if not np.isfinite(age):
                raise ValueError("Expected a finite eICU prediction age")
            times = store[sequence_index]["times"]
            cutoff = int(np.searchsorted(times, age, side="right"))
            if cutoff == 0 or times[cutoff - 1] < 0:
                continue
            row["cutoff"] = cutoff
        rows.append(row)
    return rows


def add_clinical(rows: list[dict]) -> tuple[dict, dict, list[dict]]:
    # Native records are written first so native_records.pt is indexed by history row.
    rows.sort(key=lambda row: -row["sequence_source"])
    native = [
        {key: row[key] for key in ("cutoff_time_ns", "input_idx_ranges")}
        for row in rows
        if row["sequence_source"]
    ]
    inputs = {
        "sequence_source": np.asarray([row["sequence_source"] for row in rows], dtype=np.uint8),
        "sequence_index": np.asarray([row["sequence_index"] for row in rows], dtype=np.int32),
        # For native records this is the allowed length, used only for batch planning.
        "cutoff": np.asarray(
            [row.get("history_length", row.get("cutoff")) for row in rows], dtype=np.int32
        ),
        "label_count": np.ones(len(rows), dtype=np.int16),
    }
    labels = {
        "task_id": np.asarray([row["task_id"] for row in rows], dtype=np.int16),
        "label": np.asarray([row["label"] for row in rows], dtype=np.int8),
    }
    return inputs, labels, native


def lab_rows(frame, split: str, index, label_map: np.ndarray, offset: int):
    """Take only supported training classes and keep the first-future label separate."""
    target_ids = frame["target_id"].to_numpy()
    labels = label_map[target_ids, frame["raw_label"].to_numpy()]
    frame = frame.loc[labels >= 0].assign(
        task_id=(offset + target_ids[labels >= 0]).astype(np.int16),
        label=labels[labels >= 0],
    )
    ids = frame["sequence_index"].to_numpy()
    if not (
        np.all(index["split"][ids] == split)
        and np.all(index["dataset"][ids] == "mimic_iv")
        and (frame["target_time_ns"] > frame["anchor_time_ns"]).all()
    ):
        raise ValueError("Laboratory targets must be future observations in the requested split")
    return frame


def add_lab(frame) -> tuple[dict, dict]:
    """Pack multiple laboratory labels that share the same allowed history."""
    frame = frame.sort_values(["sequence_index", "cutoff", "task_id"], kind="stable")
    starts = np.flatnonzero(~frame.duplicated(["sequence_index", "cutoff"]))
    counts = np.diff(np.r_[starts, len(frame)])
    inputs = {
        "sequence_source": np.zeros(len(starts), dtype=np.uint8),
        "sequence_index": frame["sequence_index"].to_numpy(dtype=np.int32)[starts],
        "cutoff": frame["cutoff"].to_numpy(dtype=np.int32)[starts],
        "label_count": counts.astype(np.int16),
    }
    return inputs, {key: frame[key].to_numpy() for key in ("task_id", "label")}


def validation_payload(rows: list[dict], specs: list[dict], stores: tuple) -> dict:
    groups = {}
    classes = [set() for _ in specs]
    for row in rows:
        history = {
            key: row[key]
            for key in (
                "sequence_source",
                "sequence_index",
                "cutoff",
                "cutoff_time_ns",
                "input_idx_ranges",
            )
            if key in row
        }
        identity = tuple(history.items())
        if identity not in groups:
            source = stores[history["sequence_source"]]
            try:
                exact_history(source[history["sequence_index"]], history, max_events=1)
            except ValueError as error:
                if str(error) != "Empty history at the permitted prediction boundary":
                    raise
                continue
            groups[identity] = dict(history, task_ids=[], labels=[])
        group = groups[identity]
        group["task_ids"].append(row["task_id"])
        group["labels"].append(row["label"])
        classes[row["task_id"]].add(row["label"])
    for spec, actual in zip(specs, classes, strict=True):
        if actual != set(range(len(spec["prototype_keys"]))):
            raise ValueError(f"Validation lacks a class for {spec['name']}")
    return {"task_specs": specs, "rows": list(groups.values())}


@torch.inference_mode()
def build(config: dict[str, str], mimic: dict, eicu: dict, lab: dict, device: str) -> None:
    output, validation_path = config["sampled_cache"], config["validation_cache"]
    if os.path.exists(output) or os.path.exists(validation_path):
        raise FileExistsError(f"Choose a new post-training cache destination: {output}")
    stores = (
        ParquetSequenceStore(config["sequence_cache"], split=None, cached_shards=8),
        ParquetSequenceStore(config["native_sequence_cache"], split=None, cached_shards=8),
    )
    specs, training, validation = [], [], []
    seed, validation_cap = config["seed"], config["validation_cap_per_task"]
    rng = np.random.default_rng(seed)
    for dataset, directory, store in (
        ("mimic_iv", mimic["downstream"], stores[1]),
        ("eicu", eicu["downstream"], stores[0]),
    ):
        payload = torch.load(
            os.path.join(directory, "task_samples.pt"), map_location="cpu", weights_only=False
        )
        offset = len(specs)
        specs.extend(clinical_specs(payload, dataset, offset))
        training.extend(clinical_rows(payload, store, dataset, "train", offset, rng=rng, cap=0))
        validation.extend(
            clinical_rows(payload, store, dataset, "val", offset, rng=rng, cap=validation_cap)
        )
        del payload
    inputs, labels, native = add_clinical(training)
    input_parts, label_parts = [inputs], [labels]
    del training
    offset = len(specs)
    targets = [
        spec for spec in read_json(lab["task_specs"]) if spec["name"].startswith(("hosp:", "icu:"))
    ]
    if len(targets) != 154:
        raise ValueError("Expected the confirmed 154 laboratory targets")
    label_map = np.full((len(targets), 3), -1, dtype=np.int8)
    for i, spec in enumerate(targets):
        label_map[i, spec["label_values"]] = np.arange(len(spec["label_values"]))
        specs.append(task_spec(spec, spec["label_texts"], offset + i))
    lab_root = lab["output"]
    candidates = os.path.join(lab_root, "candidates")
    manifest = read_json(os.path.join(lab_root, "manifest.json"))
    source_signatures = manifest["source_signature"]
    for name, identity in stores[0].cache_identity.items():
        if source_signatures.get(os.path.join(config["sequence_cache"], name)) != identity:
            raise ValueError("Laboratory candidates were built with a different joint adapter")
    reports = read_json(os.path.join(lab_root, "candidate_files.json"))
    index = {key: stores[0].index[key].to_numpy() for key in ("split", "dataset")}
    train_id, val_id = SPLITS.index("train"), SPLITS.index("val")
    for branch in (0, 1):
        for report in tqdm(reports, desc=f"Laboratory branch {branch} train", unit="shard"):
            if not np.any(report["counts"][train_id][branch]):
                continue
            frame = read_candidates(candidates, [report], train_id, branch)
            frame = lab_rows(frame, "train", index, label_map, offset)
            inputs, labels = add_lab(frame)
            input_parts.append(inputs)
            label_parts.append(labels)
        frame = read_candidates(candidates, reports, val_id, branch)
        frame = lab_rows(frame, "val", index, label_map, offset)
        keys = frame["target_id"].to_numpy(dtype=np.int64) * 3 + frame["raw_label"].to_numpy()
        counts = np.bincount(keys, minlength=label_map.size).reshape(label_map.shape)
        picked = sample_rows(frame, counts, validation_cap, seed)
        validation.extend(
            dict(
                sequence_source=0,
                sequence_index=int(row.sequence_index),
                cutoff=int(row.cutoff),
                task_id=int(row.task_id),
                label=int(row.label),
            )
            for row in picked.itertuples(index=False)
        )
        del frame
    validation = validation_payload(validation, specs, stores)
    inputs = {key: np.concatenate([part[key] for part in input_parts]) for key in input_parts[0]}
    labels = {key: np.concatenate([part[key] for part in label_parts]) for key in label_parts[0]}
    starts = np.r_[0, np.cumsum(inputs["label_count"], dtype=np.int64)]
    inputs["label_start"] = starts[:-1]
    if starts[-1] != len(labels["label"]):
        raise ValueError("History and label offsets are misaligned")
    inputs["native_record_count"] = np.asarray(len(native), dtype=np.int32)
    width = max(len(spec["prototype_keys"]) for spec in specs)
    training_counts = np.zeros((len(specs), width), dtype=np.int64)
    for part in label_parts:
        packed = part["task_id"].astype(np.int64) * width + part["label"]
        training_counts += np.bincount(packed, minlength=training_counts.size).reshape(
            training_counts.shape
        )
    for spec, counts in zip(specs, training_counts, strict=True):
        if np.flatnonzero(counts).tolist() != list(range(len(spec["prototype_keys"]))):
            raise ValueError(f"Training classes differ from the definitions for {spec['name']}")
    identity = {"joint": stores[0].cache_identity, "native": stores[1].cache_identity}
    validation["source_cache_identity"] = identity
    texts = {
        key: value
        for spec in specs
        for key, value in zip(spec["prototype_keys"], spec["label_texts"], strict=True)
    }
    # Preserve the original frozen BioLORD label projection.
    encoder = import_module("ehr_state.preprocessing.eicu.5_generate_text_embeddings").encode_texts
    distinct = sorted(set(texts.values()))
    vectors = encoder(distinct, config["biolord"], device=torch.device(device))
    semantic = dict(zip(distinct, vectors, strict=True))
    os.makedirs(output)
    try:
        np.savez(os.path.join(output, "inputs.npz"), **inputs)
        np.savez(os.path.join(output, "labels.npz"), **labels)
        write_json(os.path.join(output, "task_specs.json"), specs)
        write_cache(os.path.join(output, "native_records.pt"), {"rows": native})
        write_cache(
            os.path.join(output, "semantic_embeddings.pt"),
            {"embeddings": {key: semantic[value].clone() for key, value in texts.items()}},
        )
        write_json(
            os.path.join(output, "complete.json"),
            {
                "format": "ehr_state.supervised_histories.v2",
                "inputs": len(inputs["cutoff"]),
                "labels": len(labels["label"]),
                "tasks": len(specs),
                "validation_histories": len(validation["rows"]),
                "source_cache_identity": identity,
            },
        )
        write_cache(validation_path, validation)
    except BaseException:
        shutil.rmtree(output)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=TRAIN_CONFIG)
    parser.add_argument("--mimic-config", default=DATA_CONFIGS["mimic_iv"])
    parser.add_argument("--eicu-config", default=DATA_CONFIGS["eicu"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    train = load_yaml(args.config)
    stage = train["post_training"]
    paths = resolve_paths(args.config, stage["paths"])
    assets = resolve_paths(args.config, train["training_assets"])
    config = paths | assets | stage["settings"]
    build(
        config,
        load_paths(args.mimic_config, "mimic_iv"),
        load_paths(args.eicu_config, "eicu"),
        load_paths(args.mimic_config, "laboratory"),
        args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
