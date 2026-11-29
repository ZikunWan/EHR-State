"""Pretrain EHR-State on causal events with exact global target batches."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.resources
import json
import logging
import math
import os
import random
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist

from ehr_state.config import TRAIN_CONFIG, load_yaml, resolve_paths
from ehr_state.datasets.mimic_iv.dataset import ParquetSequenceStore
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.pretraining_model import EHRStateForPretraining
from ehr_state.training.optimizers import grouped_adamw
from ehr_state.training.pretraining.ntp import (
    CausalWindowDataset,
    collate_packed_sequences,
)
from ehr_state.training.pretraining.value_ranking import (
    ContinuousRankingDataset,
    collate_packed_ranking,
)
from ehr_state.training.pretraining.value_unit import (
    ValueUnitDataset,
    collate_value_unit,
)
from ehr_state.utils.checkpoint import save_model_safetensors
from ehr_state.utils.input_text import load_standard_embeddings
from ehr_state.utils.token_budget import BatchPlan, ExactTargetSampler, PlannedDataset

logger = logging.getLogger(__name__)


def _json_write(path: str, value: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _json_read(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _file_identity(path: str) -> list[int]:
    stat = os.stat(path)
    return [stat.st_size, stat.st_mtime_ns]


def _move(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def _barrier(world: int) -> None:
    if world > 1:
        dist.barrier()


def _rng_state() -> dict:
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def _runtime_metadata() -> dict:
    result = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "accelerate", "numpy", "pyarrow")
    }
    result["cuda"] = torch.version.cuda
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    if commit.returncode == 0:
        result["git_commit"] = commit.stdout.strip()
        result["git_dirty"] = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
            ).stdout
        )
    elif os.path.isfile("SOURCE_COMMIT"):
        with open("SOURCE_COMMIT", encoding="utf-8") as handle:
            result["git_commit"] = handle.read().strip()
    return result


def _code_signature() -> dict[str, str]:
    """Identify the source by contents, including in namespace packages."""
    files = {}
    pending = [("", importlib.resources.files("ehr_state"))]
    while pending:
        prefix, directory = pending.pop()
        for entry in directory.iterdir():
            name = prefix + entry.name
            if entry.is_dir():
                pending.append((name + "/", entry))
            elif entry.name.endswith(".py"):
                files[name] = hashlib.sha256(entry.read_bytes()).hexdigest()
    return files


def _validation_windows(store: ParquetSequenceStore, context: int, count: int, seed: int) -> dict:
    windows = CausalWindowDataset(store, context, time_unit="days")
    result = {}
    for source in sorted(store.index["dataset"].unique()):
        rows = store.index.loc[store.index["dataset"] == source]
        rows = rows.loc[rows["row_count"].astype(int) > 1].drop_duplicates("subject_id")
        rng = np.random.default_rng([seed, len(result)])
        sequence_ids = rng.permutation(rows.index.to_numpy())[:count]
        selected = []
        for sequence in sequence_ids:
            candidates = np.flatnonzero(windows.rows == sequence)
            selected.append(int(rng.choice(candidates)))
        if not selected:
            raise ValueError(f"No validation windows for source {source}")
        result[str(source)] = (windows, selected)
    return result


def _build_data(config: dict) -> tuple[dict, dict, torch.Tensor]:
    data, settings, training = config["data"], config["pretraining"], config["training"]
    path = data["sequence_cache"]
    stores = {
        split: ParquetSequenceStore(
            path, split=split, cached_shards=training.get("cached_shards", 8)
        )
        for split in ("train", "val")
    }
    train = stores["train"]
    if train.metadata["time_unit"] != "days":
        raise ValueError("Scaling runs require the prepared age-days cache")
    dataset = CausalWindowDataset(train, settings["context_events"], time_unit="days")
    loaders = dict(
        ntp=dataset,
        validation=_validation_windows(
            stores["val"],
            settings["context_events"],
            config["validation"]["windows_per_source"],
            config["validation"]["seed"],
        ),
    )
    objectives = config["objectives"]
    if objectives["value_ranking"]:
        payload = torch.load(data["ranking_cache"], map_location="cpu", weights_only=False)
        if payload.get("source_cache_identity", train.cache_identity) != train.cache_identity:
            raise ValueError("Value Ranking cache belongs to a different sequence adapter")
        loaders["ranking"] = ContinuousRankingDataset.from_cache(
            train,
            payload,
            settings["ranking_context_events"],
            seed=training["seed"],
        )
    if objectives["value_unit"]:
        records = torch.load(data["value_unit_cache"], map_location="cpu", weights_only=False)
        if isinstance(records, dict):
            identity = records.get("metadata", {}).get("source_cache_identity")
            if identity and all(isinstance(value, list) for value in identity.values()):
                if identity != train.cache_identity:
                    raise ValueError("Value Unit cache belongs to a different sequence adapter")
            records = records["train"] if "train" in records else records["records"]
        unit = ValueUnitDataset(records, seed=training["seed"])
        if not unit.finite:
            raise ValueError("Scaling runs require a finite, prepared value-unit pool")
        loaders["unit"] = unit
    embeddings = load_standard_embeddings(
        data["component_embedding_cache"], os.path.join(path, "adapter.pt"), train.metadata
    )
    return loaders, train.metadata, embeddings


def _ranking_sync_padding() -> dict:
    """Zero-weight queries that keep inactive ranks on the VR backward graph.

    These contain no patient history and never contribute to the effective batch.
    Switching inactive ranks to NTP instead changes ZeRO-2's gradient collectives.
    """
    empty = {
        name: []
        for name in (
            "event_ids",
            "item_ids",
            "unit_ids",
            "value_text_ids",
            "type_ids",
            "times",
            "numeric_values",
            "numeric_mask",
        )
    }
    return collate_packed_ranking(
        [
            {
                "samples": [
                    dict(empty, query_item_id=0, query_unit_id=0, query_time=0.0, bin_label=i // 4)
                    for i in range(32)
                ]
            }
        ]
    )


def _auxiliary(
    loaders: dict,
    training: dict,
    *,
    step: int,
    total_steps: int,
    rank: int,
    world: int,
) -> tuple[list[tuple[str, dict, float]], dict]:
    inputs, counts = [], {}
    if "ranking" in loaders:
        dataset = loaders["ranking"]
        dataset.set_epoch(step)
        count = training["global_ranking_groups_per_update"]
        indices = range(rank, count, world)
        groups = [dataset[(step * count + i) % len(dataset)] for i in indices]
        counts["value_ranking"] = (len(groups), count)
        batch = collate_packed_ranking(groups) if groups else _ranking_sync_padding()
        inputs.append(("value_ranking", batch, len(groups) / count))
    if "unit" in loaders:
        dataset = loaders["unit"]
        size = training["global_value_unit_groups_per_batch"]
        batches = (len(dataset) + size - 1) // size
        if batches > total_steps:
            raise ValueError("Finite VU batches exceed optimizer steps; increase its global batch")
        before, after = step * batches // total_steps, (step + 1) * batches // total_steps
        if after > before:
            # One immutable permutation across the whole run, including epoch boundaries.
            order = np.random.default_rng(training["seed"]).permutation(len(dataset))
            indices = order[before * size : min(after * size, len(dataset))]
            dataset.set_epoch(0)
            group_size = training.get("value_unit_items_per_loss", 8)
            groups = [indices[i : i + group_size] for i in range(0, len(indices), group_size)]
            local_groups = groups[rank::world]
            local = [int(i) for group in local_groups for i in group]
            counts["value_unit"] = (len(local), len(indices))
            # Every rank must enter the same objective, including ranks with no
            # assigned items. A repeated item with weight zero only supplies hooks.
            batch = collate_value_unit(
                [dataset[i] for i in local] if local else [dataset[int(indices[0])]]
            )
            rows_per_item = dataset.quantities_per_family * dataset.renderings_per_quantity
            batch["loss_group_lengths"] = (
                [len(group) * rows_per_item for group in local_groups] if local else [rows_per_item]
            )
            inputs.append(("value_unit", batch, len(local) / len(indices)))
    return inputs, counts


def _evaluate(model, data: dict, device: torch.device, rank: int, world: int) -> dict:
    model.eval()
    result = {}
    with torch.no_grad():
        for source, (dataset, indices) in data.items():
            totals = torch.zeros(3, dtype=torch.float64, device=device)
            for index in indices[rank::world]:
                sample = dataset[index]
                sample["target_weight"] = 1.0
                sample["batch_plan"] = BatchPlan(0, 0, 0, 1, len(sample["event_ids"]))
                batch = _move(collate_packed_sequences([sample]), device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = model("ntp", batch)
                totals += torch.stack(
                    (
                        output["event_loss_sum"].double(),
                        output["time_loss_sum"].double(),
                        output["target_count"].double(),
                    )
                )
            if world > 1:
                dist.all_reduce(totals)
            event, temporal, count = totals.tolist()
            result[source] = dict(
                event_nll=event / count,
                time_loss=temporal / count,
                targets=int(count),
                windows=len(indices),
            )
    score = sum(row["event_nll"] for row in result.values()) / len(result)
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite validation NLL")
    model.train()
    return dict(event_nll_mean=score, sources=result)


def _save_checkpoint(
    engine,
    model,
    state: dict,
    output: str,
    *,
    signature: dict,
    rank: int,
    world: int,
    export: bool,
) -> None:
    tag = f"step_{state['step']:09d}"
    directory = os.path.join(output, "checkpoints", tag)
    os.makedirs(directory, exist_ok=True)
    client = dict(version=1, signature=signature, world_size=world, state=state)
    engine.save_checkpoint(
        os.path.join(output, "checkpoints"), tag=tag, client_state=client, save_latest=False
    )
    torch.save(_rng_state(), os.path.join(directory, f"rng_rank_{rank}.pt"))
    _barrier(world)
    if rank == 0:
        _json_write(
            os.path.join(directory, "config.json"), _json_read(os.path.join(output, "config.json"))
        )
        if export:
            save_model_safetensors(model.state_dict(), os.path.join(directory, "model.safetensors"))
        _json_write(os.path.join(directory, "complete.json"), client)
        with open(os.path.join(output, "latest"), "w", encoding="utf-8") as handle:
            handle.write(os.path.join("checkpoints", tag) + "\n")
        if export:
            with open(os.path.join(output, "best"), "w", encoding="utf-8") as handle:
                handle.write(os.path.join("checkpoints", tag) + "\n")
    _barrier(world)


def _restore_checkpoint(
    engine,
    directory: str,
    *,
    signature: dict,
    rank: int,
    world: int,
) -> dict:
    saved = _json_read(os.path.join(directory, "complete.json"))
    if saved["version"] != 1 or saved["signature"] != signature or saved["world_size"] != world:
        raise ValueError("Checkpoint differs in code/configuration, data identity, or topology")
    loaded, _ = engine.load_checkpoint(
        os.path.dirname(directory), tag=os.path.basename(directory), load_module_strict=True
    )
    if loaded is None:
        raise ValueError("DeepSpeed could not load the complete checkpoint")
    _restore_rng(
        torch.load(
            os.path.join(directory, f"rng_rank_{rank}.pt"), map_location="cpu", weights_only=False
        )
    )
    return saved["state"]


def _lr_factor(step: int, total: int, warmup: int, decay: float, minimum: float) -> float:
    if step < warmup:
        return minimum + (1 - minimum) * step / max(warmup, 1)
    decay_start = total * (1 - decay)
    if step <= decay_start:
        return 1.0
    return max(minimum, 1 - (1 - minimum) * (step - decay_start) / max(total - decay_start, 1))


def train(config: dict, *, resume: bool) -> None:
    """Train complete causal windows with exact global target batches and ZeRO-2."""
    import deepspeed

    training = config["training"]
    logger.info("activation_checkpointing=%s", training["activation_checkpointing"])
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Pretraining requires CUDA with DeepSpeed ZeRO-2")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    random.seed(training["seed"])
    np.random.seed(training["seed"])
    torch.manual_seed(training["seed"])
    output = config["output"]["run_dir"]
    if not resume and os.path.isdir(output) and os.listdir(output):
        raise FileExistsError(f"Use --resume or a new output directory: {output}")
    if rank == 0:
        os.makedirs(output, exist_ok=True)
    _barrier(world)
    data, metadata, embeddings = _build_data(config)
    sampler = ExactTargetSampler(
        data["ntp"],
        global_targets=training["global_targets_per_update"],
        max_tokens=training["max_tokens_per_gpu"],
        max_samples=training["max_samples_per_gpu"],
        world_size=world,
        rank=rank,
        seed=training["seed"],
    )
    total_steps = sampler.updates_per_epoch * training["epochs"]
    values = {
        **config["model"],
        "text_dim": embeddings.shape[1],
        "numeric_feature_keys": metadata["numeric_feature_keys"],
    }
    model = EHRStateForPretraining(
        EHREncoderConfig(**values),
        embeddings,
        event_vocab_size=metadata["event_vocab_size"],
        ranking_microbatch_samples=training["ranking_microbatch_samples"],
        ntp_time_scale_days=config["pretraining"]["ntp_time_scale_days"],
    )
    model.encoder.activation_checkpointing = training["activation_checkpointing"]
    optimizer, groups = grouped_adamw(model, training)
    schedule = training["schedule"]
    warmup = schedule.get(
        "warmup_steps", max(1, math.ceil(total_steps * schedule["warmup_fraction"]))
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _lr_factor(
            step,
            total_steps,
            warmup,
            schedule["decay_fraction"],
            schedule["minimum_factor"],
        ),
    )
    runtime = _runtime_metadata()
    runtime["code_files"] = _code_signature()
    identity = {
        name: _file_identity(os.path.join(config["data"]["sequence_cache"], name))
        for name in ("adapter.pt", "sequence_index.csv", "segments.csv")
    }
    for key in ("ranking_cache", "value_unit_cache"):
        if key in config["data"]:
            identity[key] = _file_identity(config["data"][key])
    identity["input_text_mode"] = config["data"]["input_text_mode"]
    identity["formatted_embeddings"] = _file_identity(config["data"]["component_embedding_cache"])
    invariant_training = {
        key: value
        for key, value in training.items()
        if key not in ("max_hours", "stop_after_updates")
    }
    signature = dict(
        model=values,
        training=invariant_training,
        data=identity,
        objectives=config["objectives"],
        validation=config["validation"],
        pretraining=config["pretraining"],
        source=runtime["code_files"],
    )
    engine, optimizer, _, scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config={
            "bf16": {"enabled": True},
            "torch_autocast": {"enabled": True, "dtype": "bfloat16"},
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 1,
            "train_batch_size": world,
            "gradient_clipping": training.get("max_grad_norm", 1.0),
            "zero_optimization": {
                "stage": 2,
                "overlap_comm": True,
                "contiguous_gradients": True,
            },
        },
        dist_init_required=not dist.is_initialized(),
    )
    model = engine.module
    if rank == 0 and not resume:
        _json_write(os.path.join(output, "config.json"), {**model.config.to_dict(), "run": config})
        _json_write(
            os.path.join(output, "run_manifest.json"),
            dict(
                signature=signature,
                runtime=runtime,
                optimizer_groups=groups,
                world_size=world,
                targets_per_epoch=sampler.targets_per_epoch,
                total_steps=total_steps,
                total_targets=sampler.targets_per_epoch * training["epochs"],
                validation_windows={
                    key: indices for key, (_, indices) in data["validation"].items()
                },
            ),
        )
    state = dict(
        epoch=0,
        update=0,
        step=0,
        total_targets=0,
        value_unit_items_consumed=0,
        best_loss=None,
        elapsed_seconds=0.0,
    )
    if resume:
        with open(os.path.join(output, "latest"), encoding="utf-8") as handle:
            checkpoint = os.path.join(output, handle.read().strip())
        state = _restore_checkpoint(
            engine,
            checkpoint,
            signature=signature,
            rank=rank,
            world=world,
        )
    start_time, elapsed_before = time.monotonic(), state["elapsed_seconds"]
    initial_step = state["step"]
    model.train()
    planned = PlannedDataset(data["ntp"])
    max_hours = float(training.get("max_hours", float("inf")))
    stopped = False
    for epoch in range(state["epoch"], training["epochs"]):
        first_update = state["update"] if epoch == state["epoch"] else 0
        for microbatches in sampler.updates(epoch, first_update):
            step_start = time.monotonic()
            count = microbatches[0][0].plan.global_targets
            auxiliary, aux_counts = _auxiliary(
                data, training, step=state["step"], total_steps=total_steps, rank=rank, world=world
            )
            losses = torch.zeros(5, dtype=torch.float64, device=device)
            # Each auxiliary objective contributes one backward over its full local group,
            # including Value Ranking when its encoder forward is chunked.
            rounds = torch.tensor(len(auxiliary), device=device)
            if world > 1:
                dist.all_reduce(rounds, op=dist.ReduceOp.MAX)
            if int(rounds.item()) != len(auxiliary):
                raise RuntimeError("All ranks must execute the same auxiliary objectives")
            total_micros = len(microbatches) + int(rounds.item())
            for micro in range(total_micros):
                last = micro + 1 == total_micros
                if micro < len(microbatches):
                    inputs = {
                        "ntp": collate_packed_sequences(
                            [planned[key] for key in microbatches[micro]]
                        )
                    }
                    auxiliary_weight = 0.0
                else:
                    name, batch, auxiliary_weight = auxiliary[micro - len(microbatches)]
                    inputs = {name: batch}
                if state["step"] == 0:
                    for objective, batch in inputs.items():
                        logger.info(
                            "first_update rank=%s objective=%s input_events=%s",
                            rank,
                            objective,
                            batch["item_ids"].numel(),
                        )
                inputs = _move(inputs, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outputs = engine("joint", inputs)
                    if "ntp" in outputs:
                        ntp = outputs["ntp"]
                        loss = (
                            (
                                config["objectives"]["ntp"] * ntp["event_loss_sum"]
                                + config["pretraining"]["ntp_time_loss_weight"]
                                * ntp["time_loss_sum"]
                            )
                            * world
                            / count
                        )
                        losses[0] += ntp["event_loss_sum"].detach().double()
                        losses[1] += ntp["time_loss_sum"].detach().double()
                        losses[2] += ntp["target_count"].detach().double()
                    else:
                        value = outputs[name]["loss"]
                        loss = config["objectives"][name] * value * world * auxiliary_weight
                        slot = 3 if name == "value_ranking" else 4
                        losses[slot] += value.detach().double() * auxiliary_weight
                finite = torch.tensor(int(torch.isfinite(loss)), device=device)
                if world > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError(f"Nonfinite loss at update {state['step']}")
                engine.set_gradient_accumulation_boundary(last)
                engine.backward(loss)
                engine.step()
            if world > 1:
                dist.all_reduce(losses)
            if int(losses[2].item()) != count:
                raise ValueError("Actual NTP target count differs from the global batch plan")
            plan = microbatches[-1][0].plan
            state.update(
                epoch=epoch,
                update=plan.update + 1,
                step=state["step"] + 1,
                total_targets=state["total_targets"] + count,
                elapsed_seconds=elapsed_before + time.monotonic() - start_time,
            )
            state["value_unit_items_consumed"] += aux_counts.get("value_unit", (0, 0))[1]
            epoch_done = state["update"] == sampler.updates_per_epoch
            if epoch_done:
                state.update(epoch=epoch + 1, update=0)
            stopped = state["elapsed_seconds"] >= max_hours * 3600 or state["step"] >= training.get(
                "stop_after_updates", total_steps
            )
            stop_flag = torch.tensor(int(stopped), device=device)
            if world > 1:
                dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
            stopped = bool(stop_flag.item())
            if rank == 0 and (
                state["step"] == 1
                or state["step"] % training["log_every"] == 0
                or stopped
                or epoch_done
            ):
                row = dict(
                    step=state["step"],
                    epoch=epoch,
                    total_targets=state["total_targets"],
                    event_nll=losses[0].item() / count,
                    time_loss=losses[1].item() / count,
                    value_ranking_loss=losses[3].item(),
                    value_unit_loss=losses[4].item(),
                    targets=count,
                    microbatches=total_micros,
                    ntp_microbatches=len(microbatches),
                    seconds=time.monotonic() - step_start,
                    targets_per_second=count / (time.monotonic() - step_start),
                    peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 1024**3,
                    ranking_groups=aux_counts.get("value_ranking", (0, 0))[1],
                    value_unit_items_consumed=state["value_unit_items_consumed"],
                    elapsed_seconds=state["elapsed_seconds"],
                    eta_seconds=(total_steps - state["step"])
                    * (time.monotonic() - start_time)
                    / max(state["step"] - initial_step, 1),
                    learning_rates={group["name"]: group["lr"] for group in optimizer.param_groups},
                )
                with open(os.path.join(output, "train.jsonl"), "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                logger.info(
                    "step=%s/%s targets=%s NLL=%.5f elapsed=%.0fs ETA=%.0fs",
                    state["step"],
                    total_steps,
                    state["total_targets"],
                    row["event_nll"],
                    row["elapsed_seconds"],
                    row["eta_seconds"],
                )
            evaluate = (
                epoch_done or stopped or state["step"] % config["validation"]["every_updates"] == 0
            )
            if evaluate:
                metrics = _evaluate(model, data["validation"], device, rank, world)
                improved = (
                    state["best_loss"] is None or metrics["event_nll_mean"] < state["best_loss"]
                )
                if improved:
                    state["best_loss"] = metrics["event_nll_mean"]
                state["elapsed_seconds"] = elapsed_before + time.monotonic() - start_time
                if rank == 0:
                    metrics.update(
                        step=state["step"],
                        total_targets=state["total_targets"],
                        elapsed_seconds=state["elapsed_seconds"],
                        gpu_hours=state["elapsed_seconds"] * world / 3600,
                    )
                    with open(
                        os.path.join(output, "validation.jsonl"), "a", encoding="utf-8"
                    ) as handle:
                        handle.write(json.dumps(metrics, allow_nan=False) + "\n")
                    logger.info(
                        "validation step=%s NLL=%.5f", state["step"], metrics["event_nll_mean"]
                    )
                _save_checkpoint(
                    engine,
                    model,
                    state,
                    output,
                    signature=signature,
                    rank=rank,
                    world=world,
                    export=improved,
                )
            if stopped:
                break
        if stopped:
            break
    if rank == 0:
        _json_write(
            os.path.join(output, "summary.json"),
            dict(
                **state,
                total_steps=total_steps,
                completed=state["step"] == total_steps,
                stop_reason="complete" if state["step"] == total_steps else "runtime_budget",
            ),
        )
    _barrier(world)
    if dist.is_initialized():
        dist.destroy_process_group()


def _unset_settings(settings: dict, prefix: str = "") -> list[str]:
    fields = []
    for key, value in settings.items():
        name = prefix + key
        if value is None:
            fields.append(name)
        elif isinstance(value, dict):
            fields.extend(_unset_settings(value, name + "."))
    return fields


def load_config(config_path: str) -> dict:
    """Read the supplied training recipe and check it against the released architecture."""
    stage = load_yaml(config_path)["pretraining"]
    config = stage["settings"]
    paths = resolve_paths(config_path, stage["paths"])
    with open(paths["model_config"], encoding="utf-8") as handle:
        expected = json.load(handle)
    if "model" in config:
        model = config["model"]
    elif "model_config" in config:
        original_model_path = os.path.join(os.path.dirname(config_path), config["model_config"])
        model = load_yaml(original_model_path)
    else:
        unset = _unset_settings(config)
        if unset:
            raise ValueError(
                f"Fill the missing pretraining settings in {config_path}: {', '.join(unset)}"
            )
        model = {**expected, "max_sequence_length": config["pretraining"]["context_events"]}
    architecture = EHREncoderConfig(**model)
    for key in (
        "dim",
        "depth",
        "heads",
        "kv_heads",
        "mlp_dim",
        "text_dim",
        "position_encoding",
        "rope_base",
        "patient_embedding_dim",
        "label_projection",
    ):
        if getattr(architecture, key, None) != expected[key]:
            raise ValueError(f"Pretraining architecture differs from the released model at {key}")
    config["model"] = {**model, "architectures": ["EHRStateForPretraining"]}
    training = config["training"]
    if training.get("zero_stage", 2) != 2:
        raise ValueError("Pretraining uses DeepSpeed ZeRO-2")
    chunk_size = training["ranking_microbatch_samples"]
    if type(chunk_size) is not int or chunk_size < 0:
        raise ValueError("training.ranking_microbatch_samples must be a nonnegative integer")
    config["data"] = {
        key: paths[key]
        for key in (
            "sequence_cache",
            "component_embedding_cache",
            "ranking_cache",
            "value_unit_cache",
        )
    }
    # Keep the input embedding provenance for post-training checkpoint validation.
    config["data"]["input_text_mode"] = "standard_code"
    config["output"] = {"run_dir": paths["output"]}
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=TRAIN_CONFIG, help="Training YAML")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    train(load_config(args.config), resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
