"""Train the EHR encoder with token, time, value-ranking, and value-unit losses."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shutil
from collections.abc import Sequence
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, DistributedSampler

from ehr_state.datasets.mimic_iv.dataset import IndexedTimelineWindows, ParquetSequenceStore
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.objectives import ranking_kl_loss
from ehr_state.models.pretraining_model import EHRStateForPretraining
from ehr_state.training.pretraining.ntp import (
    CausalWindowDataset,
    NTPSubset,
    collate_packed_sequences,
)
from ehr_state.training.pretraining.value_ranking import (
    ContinuousRankingDataset,
    collate_packed_ranking,
)
from ehr_state.training.pretraining.value_unit import ValueUnitDataset, collate_value_unit
from ehr_state.utils import glob_paths, read_text, write_text
from ehr_state.utils.checkpoint import (
    load_checkpoint_weights,
    resolved_model_config,
    save_model_safetensors,
)
from ehr_state.utils.token_budget import BatchPlan, PackedWindowBatchSampler, PlannedDataset

logger = logging.getLogger(__name__)
LOSSES = ("next_token", "time", "value_ranking", "value_unit")


def load_component_embeddings(path: str | os.PathLike[str], metadata: dict) -> torch.Tensor:
    """Read either an ID-indexed matrix or a cache of named component vectors."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, torch.Tensor):
        return payload.float()
    for key in ("embedding_matrix", "component_embeddings"):
        if key in payload:
            return torch.as_tensor(payload[key]).float()
    vectors = payload["embeddings"]
    vocabulary = metadata["component_vocab"]
    dim = next(iter(vectors.values())).numel()
    matrix = torch.zeros(max(map(int, vocabulary.values())) + 1, dim)
    for text, index in vocabulary.items():
        matrix[int(index)] = vectors[text]
    return matrix


def load_config(path: str, model_path: str | None) -> dict:
    config = yaml.safe_load(read_text(path))
    directory = os.path.dirname(path)
    reference = model_path or config.get("model_config")
    if reference:
        if not model_path:
            reference = os.path.join(directory, reference)
        config["model"] = yaml.safe_load(read_text(reference))
    config["model"].setdefault("position_encoding", "age_rope")
    data = config["data"]
    for key in (
        "sequence_cache",
        "component_embedding_cache",
        "ranking_cache",
        "ranking_sequence_cache",
        "ranking_validation_cache",
        "value_unit_cache",
        "value_unit_validation_cache",
    ):
        if data.get(key):
            data[key] = os.path.realpath(os.path.join(directory, data[key]))
    output = config["output"]
    for key in ("run_dir", "initialize_from"):
        if output.get(key):
            output[key] = os.path.realpath(os.path.join(directory, output[key]))
    return config


def ntp_loader(dataset, training: dict, rank: int, world: int, *, validation: bool) -> DataLoader:
    sampler = PackedWindowBatchSampler(
        dataset,
        max_tokens=int(training.get("max_tokens_per_gpu", 8192)),
        max_samples=int(training.get("max_samples_per_gpu", 32)),
        accumulation_steps=1 if validation else int(training.get("gradient_accumulation_steps", 1)),
        rank=rank,
        world_size=world,
        seed=int(training.get("seed", 42)),
        block_size=int(training.get("shuffle_block_size", 4096)),
    )
    return DataLoader(
        PlannedDataset(dataset),
        batch_sampler=sampler,
        collate_fn=collate_packed_sequences,
        num_workers=int(training.get("workers", 0)),
    )


def build_loaders(config: dict, weights: dict, rank: int, world: int):
    data, training = config["data"], config.get("training", {})
    settings = config.get("pretraining", {})
    path = os.fspath(data["sequence_cache"])
    if os.path.isdir(path):
        train_sequences = ParquetSequenceStore(path, split="train")
        val_sequences = ParquetSequenceStore(path, split="val")
        metadata = train_sequences.metadata
        embeddings = load_component_embeddings(os.path.join(path, "adapter.pt"), metadata)
    else:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        train_sequences, val_sequences = payload["train"], payload["val"]
        metadata = payload["metadata"]
        embeddings = load_component_embeddings(data["component_embedding_cache"], metadata)

    seed = int(training.get("seed", 42))
    context = int(settings.get("context_events", 4096))
    time_unit = metadata.get("time_unit", "days")
    train = CausalWindowDataset(train_sequences, context, time_unit=time_unit)
    validation = CausalWindowDataset(val_sequences, context, time_unit=time_unit)
    validation_settings = config.get("validation", {})
    limit = validation_settings.get("max_windows")
    if limit is not None and limit < len(validation):
        rng = np.random.default_rng(validation_settings.get("seed", seed))
        indices = rng.choice(len(validation), size=limit, replace=False)
        validation = NTPSubset(validation, indices.tolist())
    loaders = {
        "train": {"ntp": ntp_loader(train, training, rank, world, validation=False)},
        "validation": {"ntp": ntp_loader(validation, training, rank, world, validation=True)},
    }
    for split in loaders:
        is_train = split == "train"
        ranking_path = data.get("ranking_cache" if is_train else "ranking_validation_cache")
        unit_path = data.get("value_unit_cache" if is_train else "value_unit_validation_cache")
        if weights["value_ranking"] and (is_train or ranking_path):
            ranking_sequences = train_sequences if is_train else val_sequences
            if is_train and data.get("ranking_sequence_cache"):
                ranking_sequences = IndexedTimelineWindows(
                    data["ranking_sequence_cache"],
                    source_directory=path,
                    expected_identity=train_sequences.cache_identity,
                )
            ranking = ContinuousRankingDataset.from_cache(
                ranking_sequences,
                torch.load(ranking_path, map_location="cpu", weights_only=False),
                int(settings.get("ranking_context_events", context)),
                seed=seed,
            )
            loaders[split]["value_ranking"] = auxiliary_loader(
                ranking, collate_packed_ranking, training, rank, world, split, "ranking"
            )
        if weights["value_unit"] and (is_train or unit_path):
            records = torch.load(unit_path, map_location="cpu", weights_only=False)
            if isinstance(records, dict):
                records = records["train"] if "train" in records else records["records"]
            loaders[split]["value_unit"] = auxiliary_loader(
                ValueUnitDataset(records, seed=seed),
                collate_value_unit,
                training,
                rank,
                world,
                split,
                "value_unit",
            )
    return loaders, metadata, embeddings


def auxiliary_loader(
    dataset, collate, training: dict, rank: int, world: int, split: str, name: str
):
    sampler = (
        DistributedSampler(
            dataset, num_replicas=world, rank=rank, seed=int(training.get("seed", 42))
        )
        if split == "train"
        else None
    )
    return DataLoader(
        dataset,
        sampler=sampler,
        collate_fn=collate,
        batch_size=int(training.get(f"{name}_groups_per_batch", 1)),
        num_workers=int(training.get("auxiliary_workers", 0)),
    )


def move(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def next_batch(loader: DataLoader, iterator):
    batch = next(iterator, None)
    if batch is None:
        iterator = iter(loader)
        batch = next(iterator)
    return batch, iterator


def ranking_loss(
    model, batch: dict, width: int, forward, backward=None, *, set_boundary=None
) -> torch.Tensor:
    if not width:
        return forward("value_ranking", batch)["loss"]
    lengths = batch["sequence_lengths"]
    offsets = batch["cu_seqlens"].tolist()
    parts = []
    for start in range(0, len(lengths), width):
        stop = min(start + width, len(lengths))
        left, right = offsets[start], offsets[stop]
        part = {
            key: batch[key][:, left:right]
            for key in (
                "item_ids",
                "unit_ids",
                "value_text_ids",
                "times",
                "numeric_values",
                "numeric_mask",
                "type_ids",
                "seq_mask",
            )
        }
        part["cu_seqlens"] = batch["cu_seqlens"][start : stop + 1] - left
        part["packed_max_seqlen"] = lengths[start:stop].max().to(torch.int32)
        part["packed_query_positions"] = part["cu_seqlens"][1:].long() - 1
        parts.append(part)

    # Fit the encoder activations in memory while keeping each 32-patient KL intact.
    with torch.no_grad():
        features = [forward("value_ranking_features", part)["features"] for part in parts]
    vectors = torch.cat(features).requires_grad_(backward is not None)
    head = (model.module if hasattr(model, "module") else model).value_ranking
    loss = ranking_kl_loss(
        vectors.view(batch["group_count"], 32, -1),
        batch["bin_labels"].view(batch["group_count"], 32),
        student_temperature=head.student_temperature,
        target_temperature=head.target_temperature,
    )
    if backward is not None:
        (gradient,) = torch.autograd.grad(loss, vectors)
        for index, (part, grad) in enumerate(
            zip(parts, gradient.split([len(x) for x in features]), strict=True)
        ):
            last = index + 1 == len(parts)
            if set_boundary is not None:
                set_boundary(last)
            value = forward("value_ranking_features", part)["features"]
            backward((value * grad).sum())
    return loss.detach()


def run_epoch(
    model,
    loaders: dict,
    weights: dict,
    device: torch.device,
    *,
    epoch: int,
    optimizer=None,
    engine=None,
    precision: str,
    ranking_width: int = 0,
) -> dict:
    training = optimizer is not None
    world = dist.get_world_size() if dist.is_initialized() else 1
    model.train(training)

    def forward(objective, batch):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            return model(objective, batch)

    def set_boundary(boundary):
        if engine is not None:
            engine.set_gradient_accumulation_boundary(boundary)

    def backward(loss):
        if engine is None:
            loss.backward()
        else:
            engine.backward(loss, scale_wrt_gas=False)

    totals = torch.zeros((len(LOSSES), 2), dtype=torch.float64, device=device)
    ntp = loaders["ntp"]
    if training:
        for name, loader in loaders.items():
            if name != "ntp":
                loader.sampler.set_epoch(epoch)
                loader.dataset.set_epoch(epoch)
    auxiliary = {name: iter(loader) for name, loader in loaders.items() if name != "ntp"}
    updates = ntp.batch_sampler.updates_per_epoch
    finite = {
        name: min(len(loaders[name]), updates)
        for name in auxiliary
        if getattr(loaders[name].dataset, "finite", False)
    }
    if training and engine is None:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for batch in ntp:
            plan = BatchPlan(*batch.pop("batch_plan").tolist())
            boundary = plan.micro + 1 == plan.micros
            active = [
                name
                for name in auxiliary
                if name not in finite
                or (plan.update + 1) * finite[name] // updates
                > plan.update * finite[name] // updates
            ]
            set_boundary(boundary and not active)
            result = forward("ntp", move(batch, device))
            loss = (
                weights["next_token"] * result["event_loss_sum"]
                + weights["time"] * result["time_loss_sum"]
            )
            for index, key in enumerate(("event_loss_sum", "time_loss_sum")):
                totals[index, 0] += result[key].detach()
                totals[index, 1] += result["target_count"]
            if not training:
                continue
            loss = loss * world / plan.global_targets
            backward(loss)
            if not boundary:
                continue
            for index, name in enumerate(active):
                aux_batch, auxiliary[name] = next_batch(loaders[name], auxiliary[name])
                aux_batch = move(aux_batch, device)
                last = index + 1 == len(active)
                if name == "value_ranking" and ranking_width:
                    value = ranking_loss(
                        model,
                        aux_batch,
                        ranking_width,
                        forward,
                        lambda loss: backward(weights["value_ranking"] * loss),
                        set_boundary=lambda final_chunk, last=last: set_boundary(
                            last and final_chunk
                        ),
                    )
                else:
                    set_boundary(last)
                    value = forward(name, aux_batch)["loss"]
                    backward(weights[name] * value)
                metric = LOSSES.index(name)
                totals[metric, 0] += value.detach() * aux_batch["group_count"]
                totals[metric, 1] += aux_batch["group_count"]
            if engine is None:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            else:
                engine.step()
            ntp.batch_sampler.commit(plan)
        if not training:
            for name in auxiliary:
                index = LOSSES.index(name)
                for batch in loaders[name]:
                    batch = move(batch, device)
                    value = (
                        ranking_loss(model, batch, ranking_width, forward)
                        if name == "value_ranking"
                        else forward(name, batch)["loss"]
                    )
                    totals[index, 0] += value * batch["group_count"]
                    totals[index, 1] += batch["group_count"]
    if dist.is_initialized():
        dist.all_reduce(totals)
    metrics = {
        name: float(total / count)
        for name, (total, count) in zip(LOSSES, totals.tolist(), strict=True)
        if count
    }
    metrics["loss"] = sum(weights[name] * value for name, value in metrics.items())
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError(f"Non-finite {'training' if training else 'validation'} loss")
    return metrics


def run(config: dict, *, resume: bool) -> None:
    training = config.get("training", {})
    settings = config.get("pretraining", {})
    output = os.fspath(config["output"]["run_dir"])
    objectives = config.get("objectives", {})
    weights = dict(
        next_token=float(objectives.get("ntp", 1.0)),
        time=float(settings.get("ntp_time_loss_weight", 1.0)),
        value_ranking=0.1,
        value_unit=0.01,
    )
    weights.update({key: float(objectives[key]) for key in weights if key in objectives})
    backend = training.get("backend", "deepspeed")
    precision = training.get("precision", "bf16" if backend == "deepspeed" else "fp32")
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    engine = None
    if backend not in {"torch", "deepspeed"}:
        raise ValueError("training.backend must be torch or deepspeed")
    if backend == "torch" and int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Use DeepSpeed for multi-GPU pretraining")
    if backend == "deepspeed":
        import deepspeed

        torch.cuda.set_device(device)
        deepspeed.init_distributed()
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    seed = int(training.get("seed", 42)) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loaders, metadata, embeddings = build_loaders(config, weights, rank, world)
    values = dict(
        config["model"],
        text_dim=embeddings.shape[1],
        numeric_feature_keys=metadata.get("numeric_feature_keys", []),
    )
    model = EHRStateForPretraining(
        EHREncoderConfig(**values),
        embeddings,
        event_vocab_size=metadata["event_vocab_size"],
        ntp_time_scale_days=float(settings.get("ntp_time_scale_days", 1 / 1440)),
        **{
            key: settings[key]
            for key in (
                "ranking_dim",
                "ranking_student_temperature",
                "ranking_target_temperature",
                "value_unit_dim",
                "value_unit_embedding_temperature",
                "value_unit_target_temperature",
                "value_unit_cross_family_penalty",
            )
            if key in settings
        },
    )
    if backend == "torch":
        model.to(device)
    if config["output"].get("initialize_from") and not resume:
        source = os.fspath(config["output"]["initialize_from"])
        if resolved_model_config(source)["position_encoding"] != model.config.position_encoding:
            raise ValueError("Initialization position encoding differs")
        state = load_checkpoint_weights(source)
        loaded = model.state_dict()
        loaded.update({key: value for key, value in state.items() if key in loaded})
        model.load_state_dict(loaded, strict=True)
    model.encoder.activation_checkpointing = bool(training.get("activation_checkpointing", False))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 0.01)),
    )
    if backend == "deepspeed":
        ds_config = dict(training.get("deepspeed", {"zero_optimization": {"stage": 2}}))
        ds_config.update(
            train_micro_batch_size_per_gpu=1,
            train_batch_size=world,
            gradient_accumulation_steps=1,
            torch_autocast={"enabled": precision == "bf16", "dtype": "bfloat16"},
        )
        engine, optimizer, _, _ = deepspeed.initialize(
            model=model, optimizer=optimizer, config=ds_config
        )
    checkpoints = os.path.join(output, "checkpoints")
    if not resume and os.path.exists(output) and os.listdir(output):
        raise FileExistsError(f"Use --resume or a new run directory: {output}")
    if rank == 0:
        os.makedirs(checkpoints, exist_ok=True)
    saved = None
    if resume:
        tag = read_text(os.path.join(checkpoints, "latest")).strip()
        if engine is None:
            saved = torch.load(
                os.path.join(checkpoints, tag, "model.pt"), map_location="cpu", weights_only=False
            )
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
        else:
            _, saved = engine.load_checkpoint(str(checkpoints), tag=tag)
        if saved["model_config"] != model.config.to_dict() or saved["weights"] != weights:
            raise ValueError("Checkpoint architecture or objective weights differ")
        loaders["train"]["ntp"].batch_sampler.load_state_dict(saved["sampler"])
    elif rank == 0:
        write_text(
            os.path.join(output, "resolved_config.json"),
            json.dumps({**config, "model": model.config.to_dict()}, indent=2),
        )
    first = saved["epoch"] + 1 if saved else 0
    best_loss = saved["best_loss"] if saved else float("inf")
    best_tag = saved["best_tag"] if saved else None
    if resume and rank == 0:
        write_text(os.path.join(checkpoints, "best"), best_tag + "\n")
    for epoch in range(first, int(training.get("epochs", 1))):
        torch.manual_seed(seed + epoch)
        options = dict(
            epoch=epoch,
            precision=precision,
            ranking_width=int(training.get("ranking_microbatch_samples", 0)),
        )
        train = run_epoch(
            engine or model,
            loaders["train"],
            weights,
            device,
            optimizer=optimizer,
            engine=engine,
            **options,
        )
        validation = run_epoch(engine or model, loaders["validation"], weights, device, **options)
        tag = f"epoch_{epoch + 1:06d}"
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            best_tag = tag
        state = dict(
            epoch=epoch,
            best_loss=best_loss,
            best_tag=best_tag,
            model_config=model.config.to_dict(),
            weights=weights,
            sampler=loaders["train"]["ntp"].batch_sampler.state_dict(),
        )
        target = os.path.join(checkpoints, tag)
        if rank == 0 and os.path.exists(target):
            shutil.rmtree(target)
        if engine is not None:
            dist.barrier()
            engine.save_checkpoint(str(checkpoints), tag=tag, client_state=state, save_latest=False)
        elif rank == 0:
            os.mkdir(target)
            torch.save(
                dict(state, model=model.state_dict(), optimizer=optimizer.state_dict()),
                os.path.join(target, "model.pt"),
            )
        # All ZeRO-3 ranks gather the two generation heads before rank 0 writes them.
        gather_heads = (
            deepspeed.zero.GatheredParameters(model.ntp.parameters(), modifier_rank=0)
            if engine is not None and engine.zero_optimization_partition_weights()
            else nullcontext()
        )
        with gather_heads:
            if rank == 0:
                save_model_safetensors(
                    model.ntp.state_dict(prefix="ntp."),
                    os.path.join(target, "generation_heads.safetensors"),
                )
        if rank == 0:
            write_text(os.path.join(checkpoints, "latest"), tag + "\n")
            write_text(os.path.join(checkpoints, "best"), best_tag + "\n")
            for previous in glob_paths(checkpoints, "epoch_*"):
                if os.path.basename(previous) not in {tag, best_tag}:
                    shutil.rmtree(previous)
            with open(os.path.join(output, "metrics.jsonl"), "a") as handle:
                handle.write(
                    json.dumps(dict(epoch=epoch + 1, train=train, validation=validation)) + "\n"
                )
            logger.info("Epoch %d train=%s validation=%s", epoch + 1, train, validation)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-config")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        run(load_config(os.path.realpath(args.config), args.model_config), resume=args.resume)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0
