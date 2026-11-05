from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from ehr_state.datasets.sharded_timeline import ShardedTimelineSequences
from ehr_state.datasets.meds_timeline import MedsTimelineSequences, open_downstream_sequences
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.objectives import (
    TASK_CANDIDATE_DIAGNOSIS,
    TASK_CLASSIFICATION,
    TASK_MULTILABEL,
    TASK_TTE,
)
from ehr_state.models.predictor import EHRStateForPrediction
from ehr_state.training.finetune import _data_loader, _move, _task_subset
from ehr_state.training.mts import MTSDataset, build_candidate_bank, build_prototype_bank
from ehr_state.training.metrics import concordance_index
from ehr_state.training.pretrain import (
    _distributed_context,
    _required,
    load_component_embeddings,
    load_config,
    load_semantic_embeddings,
)
from ehr_state.utils.checkpoint import load_state_dict

logger = logging.getLogger(__name__)


def _safe_binary_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    probabilities = 1.0 / (1.0 + np.exp(-scores))
    has_both_classes = np.unique(labels).size == 2
    return {
        "auroc": float(roc_auc_score(labels, probabilities)) if has_both_classes else None,
        "auprc": (
            float(average_precision_score(labels, probabilities)) if has_both_classes else None
        ),
        "accuracy": float(accuracy_score(labels, scores >= 0)),
        "macro_f1": float(
            f1_score(labels, scores >= 0, average="macro", zero_division=0)
        ),
    }


def compute_task_metrics(task_spec: dict, records: list[dict]) -> dict[str, float | None]:
    task_type = task_spec["type"]
    if task_type == "classification":
        labels = np.asarray([record["label"] for record in records], dtype=np.int64)
        scores = np.asarray([record["scores"] for record in records])
        if scores.shape[1] == 1:
            return _safe_binary_metrics(labels, scores[:, 0])
        if task_spec.get("binary"):
            return _safe_binary_metrics(labels, scores[:, 1] - scores[:, 0])
        predictions = scores.argmax(axis=1)
        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "macro_auroc": float(
                roc_auc_score(labels, torch.softmax(torch.from_numpy(scores), dim=1).numpy(), multi_class="ovr", average="macro")
            ),
        }
    if task_type == "multilabel":
        labels = np.asarray([record["labels"] for record in records])
        scores = np.asarray([record["scores"] for record in records])
        valid = [index for index in range(labels.shape[1]) if np.unique(labels[:, index]).size == 2]
        return {
            "micro_auroc": float(roc_auc_score(labels, scores, average="micro")),
            "macro_auroc": (
                float(roc_auc_score(labels[:, valid], scores[:, valid], average="macro"))
                if valid
                else None
            ),
            "micro_auprc": float(average_precision_score(labels, scores, average="micro")),
            "macro_auprc": float(average_precision_score(labels, scores, average="macro")),
        }
    if task_type == "tte":
        times = np.asarray([record["time"] for record in records])
        observed = np.asarray([record["observed"] for record in records])
        risks = np.asarray([record["risk"] for record in records])
        return {"c_index": concordance_index(times, observed, risks)}
    if task_type == "candidate_diagnosis":
        reciprocal_ranks = []
        recall_at_five = []
        for record in records:
            labels = np.asarray(record["labels"])
            scores = np.asarray(record["scores"])
            order = np.argsort(-scores)
            positive_ranks = np.flatnonzero(labels[order] > 0) + 1
            if positive_ranks.size:
                reciprocal_ranks.append(1.0 / positive_ranks.min())
                recall_at_five.append(float(labels[order[:5]].sum() / labels.sum()))
        return {
            "mrr": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else None,
            "recall_at_5": float(np.mean(recall_at_five)) if recall_at_five else None,
        }
    raise ValueError(f"Unknown task type: {task_type}")


def _build_model(config: dict, cache: dict) -> tuple[EHRStateForPrediction, list[dict]]:
    metadata = cache["metadata"]
    task_specs = metadata["task_specs"]
    component_embeddings = load_component_embeddings(
        _required(config, "data", "component_embedding_cache"), metadata
    )
    semantic_embeddings = load_semantic_embeddings(
        _required(config, "data", "semantic_embedding_cache")
    )
    prototypes, prototype_mask, task_types, output_counts = build_prototype_bank(
        task_specs, semantic_embeddings
    )
    candidate_prototypes = build_candidate_bank(
        metadata.get("candidate_vocab", {}), semantic_embeddings
    )
    state_dict, checkpoint = load_state_dict(_required(config, "model", "checkpoint"))
    values = dict(checkpoint.get("model_config", {}))
    values.update(
        text_dim=int(component_embeddings.size(1)),
        max_sequence_length=int(config.get("data", {}).get("max_events", 4096)),
        numeric_feature_keys=list(metadata.get("numeric_feature_keys", [])),
    )
    prediction_values = checkpoint.get(
        "prediction_config",
        checkpoint.get("pretraining_config", checkpoint.get("model_config", {})),
    )
    model = EHRStateForPrediction(
        EHREncoderConfig(**values),
        component_embeddings,
        prototypes,
        prototype_mask,
        task_types,
        output_counts,
        candidate_prototypes,
        semantic_temperature=float(prediction_values.get("semantic_temperature", 0.07)),
        max_tte_bins=int(prediction_values.get("max_tte_bins", 365)),
        classification_head=str(prediction_values.get("classification_head", "semantic")),
    )
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    return model, task_specs


def run(config: dict, *, tqdm_position: int = 0) -> dict:
    device, rank, world_size = _distributed_context()
    cache = torch.load(
        _required(config, "data", "downstream_cache"),
        map_location="cpu",
        weights_only=False,
    )
    expected_time_unit = config.get("data", {}).get("expected_time_unit")
    if expected_time_unit and cache.get("metadata", {}).get("time_unit") != expected_time_unit:
        raise ValueError("Downstream cache time unit does not match evaluation configuration")
    split = str(config.get("data", {}).get("split", "test"))
    if split not in cache:
        raise KeyError(f"Downstream cache does not contain split {split!r}")
    model, task_specs = _build_model(config, cache)
    model.to(device).eval()
    runtime = config.get("runtime", {})
    task_name = config.get("data", {}).get("task")
    task_id = None
    if task_name:
        task_id = next(
            index for index, spec in enumerate(task_specs) if spec.get("name") == task_name
        )
    split_records = cache[split] if task_id is None else _task_subset(cache[split], task_id)
    sequences = cache.get("sequences")
    if sequences is None and config.get("data", {}).get("sequence_cache"):
        sequence_split = None if cache.get("metadata", {}).get("global_sequence_index") else (
            "val" if split == "validation" else split
        )
        sequences = open_downstream_sequences(
            config["data"]["sequence_cache"], split=sequence_split
        )
    dataset = MTSDataset(
        split_records,
        int(config.get("data", {}).get("max_events", 4096)),
        sequences=sequences,
        training=False,
        prepare_lengths=not isinstance(sequences, (ShardedTimelineSequences, MedsTimelineSequences)),
        recent_fraction=float(config.get("data", {}).get("recent_fraction", 1.0)),
        seed=int(runtime.get("seed", 42)),
        time_unit=str(cache.get("metadata", {}).get("time_unit", "hours")),
    )
    loader: DataLoader = _data_loader(
        dataset,
        batch_size=int(runtime.get("batch_size", 64)),
        workers=int(runtime.get("workers", 4)),
        rank=rank,
        world_size=world_size,
        training=False,
        seed=int(runtime.get("seed", 42)),
        max_tokens=int(runtime.get("max_tokens_per_gpu", 0)),
        max_samples=int(runtime.get("max_samples_per_gpu", 256)),
    )
    records: dict[int, list[dict]] = {index: [] for index in range(len(task_specs))}
    use_bf16 = device.type == "cuda" and str(runtime.get("precision", "bf16")) == "bf16"
    with torch.inference_mode():
        progress = tqdm(
            loader,
            desc=f"Testing {config.get('data', {}).get('task', 'all tasks')}",
            unit="batch",
            dynamic_ncols=True,
            disable=rank != 0,
            position=tqdm_position,
        )
        for batch in progress:
            device_batch = _move(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                output = model(device_batch)
            for task_id, logits in output["task_logits"].items():
                rows = batch["task_ids"].eq(task_id)
                task_type = int(model.prediction_head.task_types[task_id])
                logits = logits.float().cpu()
                if task_type == TASK_CLASSIFICATION:
                    for label, scores in zip(batch["labels"][rows], logits, strict=True):
                        records[task_id].append({"label": int(label), "scores": scores.tolist()})
                elif task_type == TASK_MULTILABEL:
                    targets = batch["multilabel_targets"][rows, : logits.size(1)]
                    for labels, scores in zip(targets, logits, strict=True):
                        records[task_id].append(
                            {"labels": labels.tolist(), "scores": scores.tolist()}
                        )
                elif task_type == TASK_TTE:
                    risks = -torch.nn.functional.logsigmoid(-logits).sum(dim=1)
                    for time, observed, risk in zip(
                        batch["labels"][rows], batch["event_observed"][rows], risks, strict=True
                    ):
                        records[task_id].append(
                            {"time": float(time), "observed": int(observed), "risk": float(risk)}
                        )
                elif task_type == TASK_CANDIDATE_DIAGNOSIS:
                    masks = batch["candidate_mask"][rows]
                    targets = batch["candidate_labels"][rows]
                    for mask, labels, scores in zip(masks, targets, logits, strict=True):
                        records[task_id].append(
                            {"labels": labels[mask].tolist(), "scores": scores[mask].tolist()}
                        )
    if world_size > 1:
        gathered = [None] * world_size
        torch.distributed.all_gather_object(gathered, records)
        records = {
            task_id: [row for worker_records in gathered for row in worker_records[task_id]]
            for task_id in records
        }
    results = {
        spec.get("name", str(task_id)): compute_task_metrics(spec, records[task_id])
        for task_id, spec in enumerate(task_specs)
        if records[task_id]
    }
    if rank == 0:
        output_path = Path(_required(config, "output", "results_path"))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, sort_keys=True)
        logger.info("Wrote evaluation metrics to %s", output_path)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an EHR-State semantic checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--task")
    parser.add_argument("--checkpoint")
    parser.add_argument("--results-path")
    parser.add_argument("--downstream-cache")
    parser.add_argument("--component-embedding-cache")
    parser.add_argument("--semantic-embedding-cache")
    parser.add_argument("--sequence-cache")
    parser.add_argument("--tqdm-position", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    if args.seed is not None:
        config["runtime"]["seed"] = args.seed
    if args.task:
        config["data"]["task"] = args.task
    if args.checkpoint:
        config["model"]["checkpoint"] = str(Path(args.checkpoint).resolve())
    if args.results_path:
        config["output"]["results_path"] = str(Path(args.results_path).resolve())
    if args.downstream_cache:
        config["data"]["downstream_cache"] = str(Path(args.downstream_cache).resolve())
    if args.component_embedding_cache:
        config["data"]["component_embedding_cache"] = str(
            Path(args.component_embedding_cache).resolve()
        )
    if args.semantic_embedding_cache:
        config["data"]["semantic_embedding_cache"] = str(
            Path(args.semantic_embedding_cache).resolve()
        )
    if args.sequence_cache:
        config["data"]["sequence_cache"] = str(Path(args.sequence_cache).resolve())
    run(config, tqdm_position=args.tqdm_position)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
