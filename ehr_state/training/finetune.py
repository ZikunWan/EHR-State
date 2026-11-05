from __future__ import annotations

import argparse
import json
import logging
import math
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from ehr_state.datasets.sharded_timeline import ShardedTimelineSequences
from ehr_state.datasets.meds_timeline import MedsTimelineSequences, open_downstream_sequences
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.predictor import EHRStateForPrediction
from ehr_state.training.metrics import concordance_index
from ehr_state.training.mts import (
    MTSDataset,
    build_candidate_bank,
    build_prototype_bank,
    collate_mts,
    collate_packed_mts,
)
from ehr_state.training.pretrain import (
    _distributed_context,
    _required,
    load_component_embeddings,
    load_config,
    load_semantic_embeddings,
)
from ehr_state.training.pretrain_config import deepspeed_config
from ehr_state.utils.checkpoint import (
    apply_fine_tune_mode,
    load_prediction_checkpoint,
    load_state_dict,
)

logger = logging.getLogger(__name__)


def _task_subset(records: dict, task_id: int) -> dict:
    columns = records["columns"]
    selected = np.flatnonzero(np.asarray(columns["task_id"]) == task_id)
    return {
        **records,
        "columns": {name: np.asarray(values)[selected] for name, values in columns.items()},
    }


def _stratified_subset(
    records: dict, max_per_task: int, seed: int, task_specs: list[dict]
) -> dict:
    if max_per_task <= 0:
        return records
    columns = records["columns"]
    task_ids = np.asarray(columns["task_id"])
    labels = np.asarray(columns["label"])
    generator = np.random.default_rng(seed)
    selected: list[int] = []
    for task_id in np.unique(task_ids):
        task_indices = np.flatnonzero(task_ids == task_id)
        if len(task_indices) <= max_per_task:
            selected.extend(task_indices.tolist())
            continue
        if task_specs[int(task_id)]["type"] != "classification":
            selected.extend(
                generator.choice(task_indices, max_per_task, replace=False).tolist()
            )
            continue
        task_labels = labels[task_indices]
        values, counts = np.unique(task_labels, return_counts=True)
        expected = counts * (max_per_task / len(task_indices))
        quotas = np.floor(expected).astype(int)
        for index in np.argsort(-(expected - quotas))[: max_per_task - quotas.sum()]:
            quotas[index] += 1
        for value, quota in zip(values, quotas, strict=True):
            candidates = task_indices[task_labels == value]
            selected.extend(generator.choice(candidates, int(quota), replace=False).tolist())
    selected_array = np.asarray(sorted(selected), dtype=np.int64)
    return {
        **records,
        "columns": {
            name: np.asarray(values)[selected_array] for name, values in columns.items()
        },
    }


def _cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_fraction: float,
    minimum_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = round(total_steps * warmup_fraction)

    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _linear_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_fraction: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = round(total_steps * warmup_fraction)

    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


class PackedBatchSampler(Sampler[list[int]]):
    """Shuffle samples and pack them by their true event count without padding."""

    def __init__(
        self,
        dataset,
        max_tokens: int,
        max_samples: int,
        seed: int,
        shuffle: bool,
        rank: int,
        world_size: int,
    ):
        self.dataset = dataset
        self.max_tokens = int(max_tokens)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.epoch = 0
        self._planned_epoch = None
        self._batches: list[list[int]] = []
        self._lengths: np.ndarray | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _prepare(self) -> None:
        if self._planned_epoch == self.epoch:
            return
        indices = np.arange(len(self.dataset))
        if self._lengths is None:
            self._lengths = np.fromiter(
                (self.dataset.sample_length(index) for index in indices),
                dtype=np.int32,
                count=len(indices),
            )
        if self.shuffle:
            indices = np.random.default_rng([self.seed, self.epoch]).permutation(indices)
        batches, current, tokens = [], [], 0
        for index in indices:
            length = int(self._lengths[index])
            if current and (
                tokens + length > self.max_tokens or len(current) == self.max_samples
            ):
                batches.append(current)
                current, tokens = [], 0
            current.append(int(index))
            tokens += length
        if current:
            batches.append(current)
        if self.shuffle and batches:
            batches.extend(batches[: (-len(batches)) % self.world_size])
        self._batches = batches[self.rank :: self.world_size]
        self._planned_epoch = self.epoch

    def __iter__(self):
        self._prepare()
        yield from self._batches

    def __len__(self) -> int:
        self._prepare()
        return len(self._batches)


def _move(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _data_loader(
    dataset,
    *,
    batch_size: int,
    workers: int,
    rank: int,
    world_size: int,
    training: bool,
    seed: int,
    max_tokens: int = 0,
    max_samples: int = 256,
) -> DataLoader:
    if max_tokens:
        batch_sampler = PackedBatchSampler(
            dataset, max_tokens, max_samples, seed, training, rank, world_size
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=workers,
            collate_fn=collate_packed_mts,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0,
        )
    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=training,
            seed=seed,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=workers,
        collate_fn=collate_mts,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    use_bf16: bool,
    task_specs: list[dict],
) -> tuple[float, dict[str, float]]:
    model.eval()
    total = torch.zeros(2, device=device)
    predictions: dict[int, list[dict]] = {
        task_id: [] for task_id in range(len(task_specs))
    }
    progress = tqdm(
        loader,
        desc="Validation",
        unit="batch",
        dynamic_ncols=True,
        disable=torch.distributed.is_initialized() and torch.distributed.get_rank() != 0,
    )
    for batch in progress:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            output = model(_move(batch, device))
        batch_size = batch["labels"].numel()
        total[0] += output["loss"].detach() * batch_size
        total[1] += batch_size
        for task_id, logits in output["task_logits"].items():
            task_id = int(task_id)
            rows = batch["task_ids"].eq(task_id)
            logits = logits.detach().float().cpu()
            task_type = task_specs[task_id]["type"]
            if task_type == "classification":
                for label, scores in zip(batch["labels"][rows], logits, strict=True):
                    predictions[task_id].append(
                        {"label": int(label), "scores": scores.tolist()}
                    )
            elif task_type == "multilabel":
                targets = batch["multilabel_targets"][rows, : logits.size(1)]
                for labels, scores in zip(targets, logits, strict=True):
                    predictions[task_id].append(
                        {"labels": labels.tolist(), "scores": scores.tolist()}
                    )
            elif task_type == "tte":
                risks = -torch.nn.functional.logsigmoid(-logits).sum(dim=1)
                for time, observed, risk in zip(
                    batch["labels"][rows], batch["event_observed"][rows], risks, strict=True
                ):
                    predictions[task_id].append(
                        {"time": float(time), "observed": int(observed), "risk": float(risk)}
                    )
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(total)
        gathered = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, predictions)
        predictions = {
            task_id: [row for worker in gathered for row in worker[task_id]]
            for task_id in predictions
        }
    metrics = {}
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        for task_id, spec in enumerate(task_specs):
            records = predictions[task_id]
            if not records:
                continue
            if spec["type"] == "classification":
                labels = np.asarray([row["label"] for row in records], dtype=np.int64)
                scores = np.asarray([row["scores"] for row in records], dtype=np.float32)
                if spec.get("binary"):
                    metric = roc_auc_score(labels, scores[:, 1] - scores[:, 0])
                else:
                    probabilities = torch.softmax(torch.from_numpy(scores), dim=1).numpy()
                    metric = roc_auc_score(
                        labels, probabilities, multi_class="ovr", average="macro"
                    )
            elif spec["type"] == "multilabel":
                labels = np.asarray([row["labels"] for row in records])
                scores = np.asarray([row["scores"] for row in records])
                valid = [
                    index
                    for index in range(labels.shape[1])
                    if np.unique(labels[:, index]).size == 2
                ]
                metric = roc_auc_score(labels[:, valid], scores[:, valid], average="macro")
            elif spec["type"] == "tte":
                metric = concordance_index(
                    np.asarray([row["time"] for row in records]),
                    np.asarray([row["observed"] for row in records]),
                    np.asarray([row["risk"] for row in records]),
                )
            else:
                continue
            if metric is not None:
                metrics[spec["name"]] = float(metric)
    model.train()
    return float(total[0] / total[1].clamp_min(1)), metrics


def _save(
    path: Path,
    model: torch.nn.Module,
    *,
    epoch: int,
    validation_loss: float,
    validation_metrics: dict[str, float],
) -> None:
    raw_model = model.module if hasattr(model, "module") else model
    torch.save(
        {
            "epoch": epoch,
            "validation_loss": validation_loss,
            "validation_metrics": validation_metrics,
            "model": raw_model.state_dict(),
            "model_config": raw_model.config.to_dict(),
            "prediction_config": raw_model.prediction_config,
        },
        path,
    )


def run(config: dict, *, tqdm_position: int = 0) -> None:
    device, rank, world_size = _distributed_context()
    data = config.get("data", {})
    training = config.get("training", {})
    data_seed = int(training.get("seed", 42))
    process_seed = data_seed + rank
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)
    cache = torch.load(
        _required(config, "data", "downstream_cache"),
        map_location="cpu",
        weights_only=False,
    )
    metadata = cache.get("metadata", {})
    expected_time_unit = data.get("expected_time_unit")
    if expected_time_unit and metadata.get("time_unit") != expected_time_unit:
        raise ValueError("Downstream cache time unit does not match fine-tuning configuration")
    task_specs = metadata.get("task_specs")
    if not task_specs or "train" not in cache or "validation" not in cache:
        raise ValueError("Downstream cache needs metadata.task_specs, train, and validation")
    task_name = data.get("task")
    task_id = None
    if task_name:
        task_id = next(
            index for index, spec in enumerate(task_specs) if spec.get("name") == task_name
        )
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
    pretrained = _required(config, "model", "pretrained_checkpoint")
    _, checkpoint = load_state_dict(pretrained)
    model_values = dict(checkpoint.get("model_config", {}))
    model_values.update(config.get("model", {}).get("overrides", {}))
    model_values.update(
        text_dim=int(component_embeddings.size(1)),
        max_sequence_length=int(data.get("max_events", 4096)),
        numeric_feature_keys=list(metadata.get("numeric_feature_keys", [])),
    )
    prediction_values = checkpoint.get(
        "prediction_config",
        checkpoint.get("pretraining_config", checkpoint.get("model_config", {})),
    )
    model_config = EHREncoderConfig(**model_values)
    model = EHRStateForPrediction(
        model_config,
        component_embeddings,
        prototypes,
        prototype_mask,
        task_types,
        output_counts,
        candidate_prototypes,
        semantic_temperature=float(prediction_values.get("semantic_temperature", 0.07)),
        max_tte_bins=max([int(prediction_values.get("max_tte_bins", 365))] + [int(output_counts[i]) for i, spec in enumerate(task_specs) if spec["type"] == "tte"]),
        classification_head=str(config.get("model", {}).get("classification_head", "semantic")),
    )
    model.encoder.activation_checkpointing = bool(training.get("activation_checkpointing", False))
    missing, unexpected = load_prediction_checkpoint(model, pretrained)
    logger.info("Loaded checkpoint; missing=%d unexpected=%d", len(missing), len(unexpected))
    if (
        model.classification_head == "learned"
        and str(config.get("model", {}).get("classification_head_init", "random"))
        == "semantic"
    ):
        model.initialize_classification_heads_from_semantics()
        logger.info("Initialized learned classification heads from semantic prototypes")
    apply_fine_tune_mode(model, str(config.get("model", {}).get("fine_tune_mode", "full")))
    model.to(device)
    using_deepspeed = str(training.get("backend", "deepspeed")) == "deepspeed"
    if world_size > 1 and not using_deepspeed:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )

    max_events = int(data.get("max_events", 4096))
    sequences = cache.get("sequences")
    train_sequences = sequences
    validation_sequences = sequences
    if sequences is None and data.get("sequence_cache"):
        global_sequence_index = bool(cache.get("metadata", {}).get("global_sequence_index"))
        train_sequences = open_downstream_sequences(
            data["sequence_cache"], split=None if global_sequence_index else "train"
        )
        validation_sequences = open_downstream_sequences(
            data["sequence_cache"], split=None if global_sequence_index else "val"
        )
    train_records = cache["train"] if task_id is None else _task_subset(cache["train"], task_id)
    validation_source = (
        cache["validation"]
        if task_id is None
        else _task_subset(cache["validation"], task_id)
    )
    train_dataset = MTSDataset(
        train_records,
        max_events,
        sequences=train_sequences,
        prepare_lengths=not isinstance(train_sequences, (ShardedTimelineSequences, MedsTimelineSequences)),
        recent_fraction=float(data.get("recent_fraction", 1.0)),
        seed=data_seed,
        time_unit=str(cache.get("metadata", {}).get("time_unit", "hours")),
    )
    validation_records = _stratified_subset(
        validation_source,
        int(training.get("validation_max_samples_per_task", 0)),
        int(training.get("validation_seed", 2026)),
        task_specs,
    )
    validation_dataset = MTSDataset(
        validation_records,
        max_events,
        sequences=validation_sequences,
        training=False,
        prepare_lengths=not isinstance(validation_sequences, (ShardedTimelineSequences, MedsTimelineSequences)),
        recent_fraction=float(data.get("recent_fraction", 1.0)),
        seed=data_seed,
        time_unit=str(cache.get("metadata", {}).get("time_unit", "hours")),
    )
    loader_options = {
        "batch_size": int(training.get("batch_size", 32)),
        "workers": int(training.get("workers", 4)),
        "rank": rank,
        "world_size": world_size,
        "seed": data_seed,
        "max_tokens": int(training.get("max_tokens_per_gpu", 0)),
        "max_samples": int(training.get("max_samples_per_gpu", 256)),
    }
    train_loader = _data_loader(train_dataset, training=True, **loader_options)
    validation_loader = _data_loader(validation_dataset, training=False, **loader_options)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(training.get("learning_rate", 1e-5)),
        weight_decay=float(training.get("weight_decay", 0.01)),
    )
    epochs = int(training.get("epochs", 20))
    accumulation_steps = int(training.get("gradient_accumulation_steps", 1))
    total_steps = epochs * math.ceil(len(train_loader) / accumulation_steps)
    scheduler = None
    schedule_name = str(training.get("learning_rate_schedule", "cosine"))
    if schedule_name == "cosine":
        base_learning_rate = float(training.get("learning_rate", 1e-5))
        scheduler = _cosine_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_fraction=float(training.get("learning_rate_warmup_fraction", 0.02)),
            minimum_ratio=float(training.get("minimum_learning_rate", 1e-6))
            / base_learning_rate,
        )
    elif schedule_name == "linear":
        scheduler = _linear_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_fraction=float(training.get("learning_rate_warmup_fraction", 0.02)),
        )
    elif schedule_name != "constant":
        raise ValueError("training.learning_rate_schedule must be cosine, linear, or constant")
    if using_deepspeed:
        import deepspeed

        engine_config = deepspeed_config(training, world_size)
        engine_config["gradient_accumulation_steps"] = accumulation_steps
        engine_config["train_batch_size"] = world_size * accumulation_steps
        model, optimizer, _, scheduler = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            config=engine_config,
        )
    run_dir = Path(_required(config, "output", "run_dir"))
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "resolved_config.json").open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
        logger.info(
            "task=%s training samples=%d validation samples=%d schedule=%s",
            task_name or "all",
            len(train_dataset),
            len(validation_dataset),
            schedule_name,
        )
    best_metric = float("-inf")
    stale_epochs = 0
    patience = int(training.get("early_stopping_patience", 8))
    minimum_delta = float(training.get("early_stopping_min_delta", 1e-4))
    max_grad_norm = float(training.get("max_grad_norm", 0.0))
    use_bf16 = device.type == "cuda" and str(training.get("precision", "bf16")) == "bf16"
    for epoch in range(1, epochs + 1):
        train_dataset.set_epoch(epoch)
        if isinstance(train_loader.batch_sampler, PackedBatchSampler):
            train_loader.batch_sampler.set_epoch(epoch)
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        progress = tqdm(
            train_loader,
            desc=f"Fine-tuning epoch {epoch}/{epochs}",
            unit="batch",
            dynamic_ncols=True,
            disable=rank != 0,
            position=tqdm_position,
        )
        for batch in progress:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(_move(batch, device))["loss"]
            if using_deepspeed:
                model.backward(loss)
                model.step()
            else:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            if rank == 0:
                progress.set_postfix(
                    loss=f"{float(loss.detach()):.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )
        validation_loss, validation_metrics = evaluate(
            model,
            validation_loader,
            device,
            use_bf16=use_bf16,
            task_specs=task_specs,
        )
        if rank == 0:
            mean_metric = float(np.mean(list(validation_metrics.values())))
            logger.info(
                "epoch=%d validation_loss=%.6f validation_mean_metric=%.6f validation_metrics=%s",
                epoch,
                validation_loss,
                mean_metric,
                json.dumps(validation_metrics, sort_keys=True),
            )
            if mean_metric > best_metric + minimum_delta:
                best_metric = mean_metric
                stale_epochs = 0
                _save(
                    run_dir / "checkpoint_best.pt",
                    model,
                    epoch=epoch,
                    validation_loss=validation_loss,
                    validation_metrics=validation_metrics,
                )
            else:
                stale_epochs += 1
        if world_size > 1:
            stop = torch.tensor(int(stale_epochs >= patience), dtype=torch.int32, device=device)
            torch.distributed.broadcast(stop, src=0)
            should_stop = bool(stop.item())
        else:
            should_stop = stale_epochs >= patience
        if patience and should_stop:
            break
    if rank == 0:
        with (run_dir / "complete.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {"epoch": epoch, "best_validation_metric": best_metric}, handle, indent=2
            )
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune the shared EHR-State semantic head")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--task")
    parser.add_argument("--run-dir")
    parser.add_argument("--downstream-cache")
    parser.add_argument("--component-embedding-cache")
    parser.add_argument("--semantic-embedding-cache")
    parser.add_argument("--sequence-cache")
    parser.add_argument("--pretrained-checkpoint")
    parser.add_argument("--tqdm-position", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    if args.task:
        config["data"]["task"] = args.task
    if args.run_dir:
        config["output"]["run_dir"] = str(Path(args.run_dir).resolve())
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
    if args.pretrained_checkpoint:
        config["model"]["pretrained_checkpoint"] = str(
            Path(args.pretrained_checkpoint).resolve()
        )
    run(config, tqdm_position=args.tqdm_position)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
