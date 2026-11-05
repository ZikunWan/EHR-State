# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from collections.abc import Sequence
from pathlib import Path

import yaml


def _setup_cli_wandb() -> None:
    """Start the W&B service on rank zero before importing the CUDA stack."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path)
    args, _ = parser.parse_known_args()
    if args.config is None:
        return

    config = yaml.safe_load(args.config.expanduser().read_text(encoding="utf-8")) or {}
    tracking = config.get("wandb", {})
    if tracking.get("mode"):
        os.environ["WANDB_MODE"] = str(tracking["mode"])
    project = tracking.get("project") or os.environ.get("WANDB_PROJECT")
    if int(os.environ.get("RANK", "0")) == 0 and tracking.get("enabled", bool(project)):
        import wandb

        wandb.setup()


# Imported callers can use the training functions without starting a W&B service.
if __name__ == "__main__":
    _setup_cli_wandb()


import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ehr_state.datasets.indexed_timeline import IndexedTimelineWindows
from ehr_state.datasets.longitudinal_timeline import LongitudinalTimelineSequences
from ehr_state.datasets.sharded_timeline import (
    BlockShuffleSampler,
    ShardedTimelineSequences,
    file_digest,
)
from ehr_state.datasets.token_budget import (
    FixedWindowBatchSampler,
    PackedWindowBatchSampler,
    PlannedDataset,
    TokenBudgetSampler,
    WindowTokenBudgetSampler,
)
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.pretraining_model import EHRStateForPretraining
from ehr_state.training.generative import GenerativeCollator, GenerativeDataset
from ehr_state.training.joint import JointTrainer, ObjectiveSchedule, cosine_learning_rate
from ehr_state.training.mts import (
    MTSDataset,
    TaskBalancedBatchSampler,
    build_candidate_bank,
    build_prototype_bank,
    collate_packed_mts,
)
from ehr_state.training.ntp import (
    CausalWindowDataset,
    NextTimePointDataset,
    NTPSubset,
    ShardedNextTimePointDataset,
    collate_packed_sequences,
    collate_sequences,
)
from ehr_state.training.pretrain_config import deepspeed_config, resolve_runtime_config
from ehr_state.training.value_ranking import (
    ContinuousRankingDataset,
    collate_packed_ranking,
)
from ehr_state.training.value_unit import ValueUnitDataset, collate_value_unit
from ehr_state.training.zero_ntp import run_zero_ntp
from ehr_state.utils.checkpoint import restore_deepspeed_buffers, save_model_safetensors

logger = logging.getLogger(__name__)


def open_sharded_sequences(directory, *, split):
    complete = json.loads((Path(directory) / "complete.json").read_text())
    sequence_type = (
        LongitudinalTimelineSequences
        if complete.get("sequence_granularity") in {"patient", "mixed"}
        else ShardedTimelineSequences
    )
    return sequence_type(directory, split=split)


PATH_KEYS = {
    "sequence_cache",
    "downstream_cache",
    "component_embedding_cache",
    "semantic_embedding_cache",
    "mts_cache",
    "mts_eicu_sequence_cache",
    "mts_sequence_cache",
    "ranking_cache",
    "ranking_sequence_cache",
    "value_unit_cache",
    "generative_cache",
    "run_dir",
    "resume_from",
    "initialize_from",
    "pretrained_checkpoint",
    "checkpoint",
    "results_path",
}


def _resolve_paths(value, base_dir: Path, key: str | None = None):
    if isinstance(value, dict):
        return {name: _resolve_paths(item, base_dir, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_resolve_paths(item, base_dir) for item in value]
    if key in PATH_KEYS and value:
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else (base_dir / path).resolve())
    return value


def load_config(path: str | Path, model_config: str | Path | None = None) -> dict:
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("The pretraining configuration root must be a mapping")
    model_reference = model_config or config.get("model_config")
    if model_reference:
        model_path = Path(model_reference).expanduser()
        if not model_path.is_absolute():
            model_path = (
                model_path.resolve()
                if model_config
                else (config_path.parent / model_path).resolve()
            )
        with model_path.open(encoding="utf-8") as handle:
            config["model"] = yaml.safe_load(handle) or {}
        config["model_config"] = str(model_path)
    if "model_config" in config and not config.get("model"):
        raise ValueError("Provide a model definition in model_config or pass --model-config.")
    return resolve_runtime_config(_resolve_paths(config, config_path.parent))


def _required(config: dict, section: str, key: str):
    value = config.get(section, {}).get(key)
    if value in {None, ""}:
        raise ValueError(f"Missing required setting `{section}.{key}`")
    return value


def _load_torch(path: str | Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_component_embeddings(path: str | Path, metadata: dict) -> torch.Tensor:
    payload = _load_torch(path)
    if isinstance(payload, torch.Tensor):
        return payload.float()
    for key in ("embedding_matrix", "component_embeddings"):
        if key in payload:
            return torch.as_tensor(payload[key]).float()
    if "embeddings" not in payload or "component_vocab" not in metadata:
        raise ValueError(
            "Component embedding cache needs a matrix, or `embeddings` plus "
            "metadata.component_vocab"
        )
    embeddings = payload["embeddings"]
    vocabulary = metadata["component_vocab"]
    dimension = int(payload.get("text_dim", next(iter(embeddings.values())).numel()))
    matrix = torch.zeros(max(map(int, vocabulary.values()), default=1) + 1, dimension)
    missing = []
    for text, token_id in vocabulary.items():
        if text in embeddings:
            matrix[int(token_id)] = embeddings[text]
        else:
            missing.append(text)
    if missing:
        raise ValueError(f"Component embedding cache is missing {len(missing)} vocabulary entries")
    return matrix


def load_semantic_embeddings(path: str | Path) -> dict[str, torch.Tensor]:
    payload = _load_torch(path)
    embeddings = payload.get("embeddings", payload)
    if not isinstance(embeddings, dict) or not embeddings:
        raise ValueError("Semantic embedding cache must contain a non-empty embedding mapping")
    return {str(key): torch.as_tensor(value).float() for key, value in embeddings.items()}


def _distributed_context() -> tuple[torch.device, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world_size > 1 and not dist.is_initialized():
        if device.type == "cuda":
            dist.init_process_group(backend="nccl", device_id=device)
        else:
            dist.init_process_group(backend="gloo")
    return device, rank, world_size


def _loader(
    dataset,
    collate_fn,
    *,
    batch_size: int,
    workers: int,
    world_size: int,
    rank: int,
    seed: int,
) -> DataLoader:
    sampler = None
    if isinstance(dataset, ShardedNextTimePointDataset):
        sampler = BlockShuffleSampler(dataset, seed=seed, rank=rank, world_size=world_size)
    elif world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=True,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=world_size > 1,
        generator=(torch.Generator().manual_seed(seed) if getattr(dataset, "finite", False) else None),
        # Recreate sharded workers each epoch so epoch-dependent history sampling
        # receives the dataset's updated seed state.
        persistent_workers=workers > 0 and not isinstance(dataset, ShardedNextTimePointDataset),
    )


def _mts_loader(dataset, training: dict, rank: int, world_size: int) -> DataLoader:
    sampler = TaskBalancedBatchSampler(
        dataset,
        max_tokens=int(training["max_tokens_per_gpu"]),
        max_samples=int(training["max_samples_per_gpu"]),
        sample_fraction=float(training["epochs"]),
        rank=rank,
        world_size=world_size,
        seed=int(training["seed"]),
    )
    workers = int(training["workers"])
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        collate_fn=collate_packed_mts,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        multiprocessing_context="spawn" if workers else None,
        generator=torch.Generator().manual_seed(int(training["seed"]) + rank),
    )


def _token_budget_loader(dataset, training: dict, rank: int, world_size: int) -> DataLoader:
    sampler_type = (
        WindowTokenBudgetSampler
        if training["global_targets_per_step"] is None
        else TokenBudgetSampler
    )
    if training["batch_sampler"] == "fixed":
        sampler_type = FixedWindowBatchSampler
    elif training["batch_sampler"] == "packed":
        sampler_type = PackedWindowBatchSampler
    sampler = sampler_type(
        dataset,
        max_tokens=training["max_tokens_per_gpu"],
        max_samples=(
            training["batch_size"]
            if training["batch_sampler"] == "fixed"
            else training["max_samples_per_gpu"]
        ),
        global_targets=training["global_targets_per_step"],
        block_size=training["shuffle_block_size"],
        rank=rank,
        world_size=world_size,
        seed=training["seed"],
        accumulation_steps=training["gradient_accumulation_steps"],
    )
    workers = training["workers"]
    return DataLoader(
        PlannedDataset(dataset),
        batch_sampler=sampler,
        collate_fn=(
            collate_packed_sequences
            if training["batch_sampler"] == "packed"
            else collate_sequences
        ),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        multiprocessing_context="spawn" if workers else None,
        generator=torch.Generator().manual_seed(training["seed"] + rank),
    )


def build_training_components(config: dict, rank: int, world_size: int):
    config = resolve_runtime_config(config)
    data_config = config.get("data", {})
    model_config = config.get("model", {})
    pretraining_config = config.get("pretraining", {})
    training_config = config.get("training", {})
    schedule = ObjectiveSchedule(**config.get("objectives", {}))
    cache_format = data_config.get("sequence_cache_format", "torch")
    if cache_format not in {"torch", "sharded_parquet"}:
        raise ValueError("data.sequence_cache_format must be torch or sharded_parquet")
    if cache_format == "sharded_parquet":
        sequences = open_sharded_sequences(
            _required(config, "data", "sequence_cache"), split="train"
        )
        cache = {"metadata": sequences.metadata, "train": sequences}
    else:
        cache = _load_torch(_required(config, "data", "sequence_cache"))
    if "metadata" not in cache or "train" not in cache:
        raise ValueError("Sequence cache must contain `metadata` and `train`")
    metadata = cache["metadata"]
    sequences = cache["train"]
    if metadata.get("sequence_granularity") in {"patient", "mixed"}:
        for objective, cache_key in ((schedule.mts, "mts_cache"), (schedule.value_ranking, "ranking_cache")):
            if objective and data_config.get(cache_key):
                auxiliary = _load_torch(data_config[cache_key])
                auxiliary_metadata = auxiliary.get("metadata", {})
                if (auxiliary_metadata.get("source_cache_identity") is not None and
                        auxiliary_metadata["source_cache_identity"] != sequences.cache_identity):
                    raise ValueError(f"{cache_key} was built for a different NTP cache")
                expected_granularity = {"patient", "mixed"} if cache_key == "mts_cache" else {metadata["sequence_granularity"]}
                if (auxiliary_metadata.get("time_unit") != "days" or
                        auxiliary_metadata.get("sequence_granularity") not in expected_granularity):
                    raise ValueError(f"{cache_key} must match the age-days sequence sources")
                if cache_key == "mts_cache" and auxiliary_metadata.get("sequence_granularity") == "mixed" and not data_config.get("mts_eicu_sequence_cache"):
                    raise ValueError("Mixed MTS cache requires data.mts_eicu_sequence_cache")
    context_events = int(pretraining_config.get("context_events", 4096))
    seed = int(training_config.get("seed", 42))
    workers = int(training_config.get("workers", 4))
    embedding_path = data_config.get("component_embedding_cache")
    if cache_format == "sharded_parquet":
        expected = Path(data_config["sequence_cache"]) / "adapter.pt"
        if embedding_path and Path(embedding_path).resolve() != expected.resolve():
            raise ValueError("Sharded embeddings must come from the matching adapter.pt")
        embedding_path = expected
    component_embeddings = load_component_embeddings(
        embedding_path or _required(config, "data", "component_embedding_cache"), metadata
    )
    generative_metadata = None
    if schedule.generative:
        generative_path = Path(_required(config, "data", "generative_cache"))
        generative_metadata = json.loads((generative_path / "complete.json").read_text())
        if generative_metadata["ntp_source_cache_identity"] != sequences.cache_identity:
            raise ValueError("Generative histories were prepared for a different NTP vocabulary")

    task_prototypes = prototype_mask = task_types = output_counts = None
    candidate_prototypes = None
    mts_cache = cache
    mts_sequences = sequences
    if schedule.mts:
        if data_config.get("mts_cache"):
            mts_cache = _load_torch(data_config["mts_cache"])
        if data_config.get("mts_sequence_cache"):
            mts_sequences = {
                0: open_sharded_sequences(data_config["mts_eicu_sequence_cache"], split="train")
                if data_config.get("mts_eicu_sequence_cache") else sequences,
                1: open_sharded_sequences(data_config["mts_sequence_cache"], split=None),
            }
            if any(source.metadata.get("time_unit") != metadata.get("time_unit") for source in mts_sequences.values()):
                raise ValueError("MTS sequence cache time unit differs from the NTP cache")
        task_specs = mts_cache.get("metadata", {}).get("task_specs")
        if not task_specs or "train" not in mts_cache:
            raise ValueError("MTS is enabled but its cache lacks metadata.task_specs or train")
        semantic_embeddings = load_semantic_embeddings(
            _required(config, "data", "semantic_embedding_cache")
        )
        task_prototypes, prototype_mask, task_types, output_counts = build_prototype_bank(
            task_specs, semantic_embeddings
        )
        candidate_prototypes = build_candidate_bank(
            mts_cache.get("metadata", {}).get("candidate_vocab", {}),
            semantic_embeddings,
        )

    encoder_config = EHREncoderConfig(
        text_dim=int(component_embeddings.size(1)),
        dim=int(model_config.get("dim", 768)),
        depth=int(model_config.get("depth", 6)),
        heads=int(model_config.get("heads", 12)),
        kv_heads=int(model_config.get("kv_heads", model_config.get("heads", 12))),
        mlp_dim=int(model_config.get("mlp_dim", 3072)),
        dropout=float(model_config.get("dropout", 0.0)),
        max_sequence_length=int(model_config.get("max_sequence_length", context_events)),
        position_encoding=str(model_config.get("position_encoding", "time_sinusoidal")),
        rope_base=float(model_config.get("rope_base", 10000.0)),
        numeric_feature_keys=list(metadata.get("numeric_feature_keys", [])),
        numeric_embedding_dim=int(model_config.get("numeric_embedding_dim", 24)),
        numeric_n_frequencies=int(model_config.get("numeric_n_frequencies", 48)),
        numeric_frequency_init_scale=float(model_config.get("numeric_frequency_init_scale", 0.01)),
    )
    model = EHRStateForPretraining(
        encoder_config,
        component_embeddings,
        event_vocab_size=int(metadata["event_vocab_size"]),
        generative_token_count=(generative_metadata["token_count"] if generative_metadata else 0),
        ntp_time_loss_weight=float(pretraining_config.get("ntp_time_loss_weight", 0.0)),
        ntp_time_scale_days=float(pretraining_config.get("ntp_time_scale_days", 1.0 / 1440.0)),
        ranking_dim=int(pretraining_config.get("ranking_dim", 256)),
        ranking_student_temperature=float(
            pretraining_config.get("ranking_student_temperature", 0.1)
        ),
        ranking_target_temperature=float(pretraining_config.get("ranking_target_temperature", 1.0)),
        semantic_temperature=float(pretraining_config.get("semantic_temperature", 0.07)),
        max_tte_bins=int(pretraining_config.get("max_tte_bins", 365)),
        value_unit_dim=int(pretraining_config.get("value_unit_dim", 256)),
        value_unit_embedding_temperature=float(
            pretraining_config.get("value_unit_embedding_temperature", 0.1)
        ),
        value_unit_target_temperature=float(
            pretraining_config.get("value_unit_target_temperature", 1.0)
        ),
        value_unit_cross_family_penalty=float(
            pretraining_config.get("value_unit_cross_family_penalty", 20.0)
        ),
        task_prototypes=task_prototypes,
        prototype_mask=prototype_mask,
        task_types=task_types,
        task_output_counts=output_counts,
        candidate_prototypes=candidate_prototypes,
    )
    model.encoder.activation_checkpointing = (
        training_config.get("activation_checkpointing", False) is True
    )

    common = {
        "workers": workers,
        "world_size": world_size,
        "rank": rank,
        "seed": seed,
    }
    dataset_type = (
        ShardedNextTimePointDataset if cache_format == "sharded_parquet" else NextTimePointDataset
    )
    if pretraining_config.get("ntp_mode") == "causal_window":
        if encoder_config.max_sequence_length < context_events:
            raise ValueError("Model length limit cannot truncate causal input/label alignment")
        dataset_type = CausalWindowDataset
    ntp_dataset = dataset_type(
        sequences,
        context_events,
        recent_events=pretraining_config.get("recent_events"),
        seed=seed,
        **({"time_unit": str(metadata.get("time_unit", "hours"))}
           if dataset_type is CausalWindowDataset else {}),
    )
    if training_config["backend"] == "deepspeed" or dataset_type is CausalWindowDataset:
        ntp_loader = _token_budget_loader(ntp_dataset, training_config, rank, world_size)
    else:
        ntp_loader = _loader(
            ntp_dataset,
            collate_sequences,
            batch_size=int(training_config.get("batch_size", 32)),
            **common,
        )
    loaders = {"ntp": ntp_loader}
    if schedule.generative:
        directory = data_config["generative_cache"]
        for split, name in (("train", "generative"), ("val", "generative_val")):
            dataset = GenerativeDataset(
                directory, split=split,
                max_events=int(pretraining_config.get("generative_context_events", 4095)),
                balanced=split == "train", seed=seed,
            )
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                         shuffle=split == "train", seed=seed, drop_last=False)
            loaders[name] = DataLoader(
                dataset, batch_size=int(training_config.get("generative_batch_size", 4)),
                sampler=sampler, collate_fn=GenerativeCollator(directory), num_workers=0,
                pin_memory=torch.cuda.is_available(),
            )
    validation = config["validation"]
    if training_config["backend"] == "deepspeed" and validation["enabled"]:
        val_sequences = (
            open_sharded_sequences(data_config["sequence_cache"], split="val")
            if cache_format == "sharded_parquet"
            else cache.get("val")
        )
        if val_sequences is None or not len(val_sequences):
            raise ValueError("Validation is enabled but the cache has no val split")
        val_dataset = dataset_type(
            val_sequences,
            context_events,
            recent_events=pretraining_config.get("recent_events"),
            seed=validation["seed"],
            **({"time_unit": str(metadata.get("time_unit", "hours"))}
               if dataset_type is CausalWindowDataset else {}),
        )
        maximum = validation[
            "max_windows" if dataset_type is CausalWindowDataset else "max_targets"
        ]
        if maximum is not None and maximum < len(val_dataset):
            indices = np.random.default_rng(validation["seed"]).choice(
                len(val_dataset), size=maximum, replace=False
            )
            val_dataset = NTPSubset(val_dataset, indices.tolist())
        # Hold validation batching fixed across the sampler ablation.
        validation_sampler = (
            "packed" if training_config["batch_sampler"] == "packed" else "token_budget"
        )
        loaders["val"] = _token_budget_loader(
            val_dataset,
            {
                **training_config,
                "batch_sampler": validation_sampler,
                "gradient_accumulation_steps": 1,
            },
            rank,
            world_size,
        )
    if schedule.value_ranking:
        ranking_context_events = int(
            pretraining_config.get("ranking_context_events", context_events)
        )
        allowed = metadata.get("ranking_queries")
        allowed_queries = None if allowed is None else {tuple(map(int, row)) for row in allowed}
        ranking_cache = data_config.get("ranking_cache")
        ranking_sequences = sequences
        if data_config.get("ranking_sequence_cache"):
            ranking_sequences = IndexedTimelineWindows(
                data_config["ranking_sequence_cache"],
                source_directory=data_config["sequence_cache"],
                expected_identity=sequences.cache_identity,
            )
        ranking_dataset = (
            ContinuousRankingDataset.from_cache(
                ranking_sequences,
                _load_torch(ranking_cache),
                ranking_context_events,
                seed=seed,
            )
            if ranking_cache
            else ContinuousRankingDataset(
                ranking_sequences,
                ranking_context_events,
                allowed_queries=allowed_queries,
                max_target_hours=float(pretraining_config.get("ranking_max_target_hours", 48.0)),
                time_unit=str(metadata.get("time_unit", "hours")),
                ranking_bins=int(pretraining_config.get("ranking_bins", 8)),
                groups_per_query=int(training_config.get("ranking_groups_per_query", 1)),
                seed=seed,
            )
        )
        loaders["value_ranking"] = _loader(
            ranking_dataset,
            collate_packed_ranking,
            batch_size=int(training_config.get("ranking_groups_per_batch", 2)),
            **{**common, "workers": int(training_config.get("auxiliary_workers", workers))},
        )
    if schedule.mts:
        loaders["mts"] = _mts_loader(
            MTSDataset(
                mts_cache["train"],
                context_events,
                sequences=mts_sequences if cache_format == "sharded_parquet" else None,
                prepare_lengths=False,
                recent_fraction=float(data_config.get("mts_recent_fraction", 1.0)),
                seed=seed,
                time_unit=str(metadata.get("time_unit", "hours")),
            ),
            training_config,
            rank,
            world_size,
        )
    if schedule.value_unit:
        records = cache.get("value_unit_train")
        if data_config.get("value_unit_cache"):
            records = _load_torch(data_config["value_unit_cache"])
            if isinstance(records, dict):
                auxiliary_metadata = records.get("metadata", {})
                if (auxiliary_metadata.get("source_cache_identity") is not None and
                        auxiliary_metadata["source_cache_identity"] != sequences.cache_identity):
                    raise ValueError("value_unit_cache was built for a different NTP cache")
                records = records.get("train", records.get("records"))
        if not records:
            raise ValueError("VU is enabled but no value-unit records were provided")
        loaders["value_unit"] = _loader(
            ValueUnitDataset(records, seed=seed),
            collate_value_unit,
            batch_size=int(training_config.get("value_unit_groups_per_batch", 2)),
            **{**common, "workers": int(training_config.get("auxiliary_workers", workers))},
        )
    return model, loaders, schedule


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Joint EHR-State pretraining")
    parser.add_argument("--config", required=True, help="Portable YAML configuration")
    parser.add_argument("--model-config", default=None, help="Override the model-size YAML")
    parser.add_argument("--run-dir", default=None, help="Override output.run_dir")
    parser.add_argument(
        "--initialize-from",
        default=None,
        help="Initialize encoder and NTP weights from a completed checkpoint",
    )
    parser.add_argument("--zero-stage", type=int, choices=(2, 3), default=None)
    parser.add_argument("--context-events", type=int, default=None)
    parser.add_argument("--ranking-context-events", type=int, default=None)
    parser.add_argument("--max-tokens-per-gpu", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument(
        "--activation-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--resume-from", default=None, help="Override output checkpoint to resume")
    return parser.parse_args(argv)


def _initialize_from_ntp(model: EHRStateForPretraining, checkpoint: str | Path) -> None:
    path = Path(checkpoint).resolve()
    if path.is_dir() and (path / "mp_rank_00_model_states.pt").exists():
        payload = _load_torch(path / "mp_rank_00_model_states.pt")
        state = payload.get("module", payload)
    elif path.is_dir() and next(path.glob("zero_pp_rank_*_model_states.pt"), None):
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

        state = get_fp32_state_dict_from_zero_checkpoint(
            str(path.parent), tag=path.name, exclude_frozen_parameters=False
        )
        restore_deepspeed_buffers(state, path)
    elif path.is_file() and path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        payload = _load_torch(path)
        state = payload.get("module", payload)
    ntp_state = {
        key: value
        for key, value in state.items()
        if key.startswith(("encoder.", "component_embedding.", "ntp."))
    }
    model.load_state_dict(ntp_state, strict=False)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config, args.model_config)
    if args.run_dir:
        config.setdefault("output", {})["run_dir"] = str(Path(args.run_dir).resolve())
    if args.initialize_from:
        config.setdefault("output", {})["initialize_from"] = str(
            Path(args.initialize_from).resolve()
        )
    if args.zero_stage is not None:
        config["training"]["deepspeed"].setdefault("zero_optimization", {})["stage"] = (
            args.zero_stage
        )
    if args.context_events is not None:
        config["pretraining"]["context_events"] = args.context_events
    if args.ranking_context_events is not None:
        config["pretraining"]["ranking_context_events"] = args.ranking_context_events
    if args.max_tokens_per_gpu is not None:
        config["training"]["max_tokens_per_gpu"] = args.max_tokens_per_gpu
    if args.gradient_accumulation_steps is not None:
        config["training"]["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    if args.checkpoint_every is not None:
        config["training"]["checkpoint_every"] = args.checkpoint_every
    if args.activation_checkpointing is not None:
        config["training"]["activation_checkpointing"] = args.activation_checkpointing
    device, rank, world_size = _distributed_context()
    seed = int(config.get("training", {}).get("seed", 42)) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    stage_started = time.perf_counter()
    if rank == 0:
        logger.info("Building model and training datasets")
    model, loaders, schedule = build_training_components(config, rank, world_size)
    if rank == 0:
        logger.info("Built model and training datasets in %.1f seconds", time.perf_counter() - stage_started)
    if config["training"]["backend"] == "deepspeed" and not schedule.mts:
        _required(config, "output", "run_dir")
        sequences = loaders["ntp"].dataset.dataset.sequences
        identity = getattr(sequences, "cache_identity", None)
        if identity is None:
            identity = {
                "sequence_cache": file_digest(Path(config["data"]["sequence_cache"])),
                "component_embeddings": file_digest(
                    Path(config["data"]["component_embedding_cache"])
                ),
            }
        try:
            run_zero_ntp(
                model,
                loaders["ntp"],
                config=config,
                device=device,
                rank=rank,
                world_size=world_size,
                data_identity=identity,
                val_loader=loaders.get("val"),
                generative_val_loader=loaders.get("generative_val"),
                auxiliary_loaders={
                    name: loader for name, loader in loaders.items()
                    if name in {"value_ranking", "value_unit", "generative"}
                },
                resume_from=args.resume_from or config.get("output", {}).get("resume_from"),
            )
        except BaseException:
            logger.exception("Pretraining failed on rank %d before distributed cleanup", rank)
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
        return 0
    initialize_from = config.get("output", {}).get("initialize_from")
    if initialize_from and rank == 0:
        stage_started = time.perf_counter()
        logger.info("Consolidating initialization checkpoint %s", initialize_from)
        _initialize_from_ntp(model, initialize_from)
        logger.info(
            "Initialized encoder and NTP parameters in %.1f seconds",
            time.perf_counter() - stage_started,
        )
    model.to(device)
    if initialize_from and dist.is_initialized():
        stage_started = time.perf_counter()
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)
        if rank == 0:
            logger.info("Broadcast initialization weights in %.1f seconds", time.perf_counter() - stage_started)
    training = config.get("training", {})
    using_deepspeed = training["backend"] == "deepspeed"
    if world_size > 1 and not using_deepspeed:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 0.01)),
    )
    total_steps = len(loaders["mts"])
    schedule_start = int(training.get("learning_rate_schedule_start_step", 0))
    if schedule_start >= total_steps:
        raise ValueError("Continuation schedule must begin before the final step")
    base_learning_rate = float(training.get("learning_rate", 1e-4))
    if base_learning_rate <= 0:
        raise ValueError("training.learning_rate must be positive")
    schedule_name = str(training.get("learning_rate_schedule", "constant"))
    if schedule_name == "cosine":
        learning_rate_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: (
                cosine_learning_rate(
                    step,
                    total_steps,
                    base_learning_rate,
                    warmup_steps=int(training.get("learning_rate_warmup_steps", 0)),
                    minimum_learning_rate=float(training.get("minimum_learning_rate", 0.0)),
                    start_step=schedule_start,
                    initial_learning_rate=float(training.get("learning_rate_warmup_start", 0.0)),
                )
                / base_learning_rate
            ),
        )
    elif schedule_name == "constant":
        learning_rate_scheduler = None
    else:
        raise ValueError("training.learning_rate_schedule must be 'cosine' or 'constant'")
    run_dir = Path(_required(config, "output", "run_dir"))
    resume_from = args.resume_from or config.get("output", {}).get("resume_from")
    if using_deepspeed:
        if run_dir.exists() and any(run_dir.iterdir()) and not resume_from:
            raise FileExistsError("Nonempty output.run_dir requires explicit --resume-from")
        import deepspeed

        stage_started = time.perf_counter()
        if rank == 0:
            logger.info("Initializing DeepSpeed ZeRO stage %s", training["deepspeed"]["zero_optimization"]["stage"])
        model, optimizer, _, learning_rate_scheduler = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            lr_scheduler=learning_rate_scheduler,
            config=deepspeed_config(training, world_size),
        )
        if rank == 0:
            logger.info("Initialized DeepSpeed in %.1f seconds", time.perf_counter() - stage_started)
    trainer = JointTrainer(
        model,
        loaders,
        optimizer,
        device=device,
        output_dir=run_dir,
        schedule=schedule,
        learning_rate_scheduler=learning_rate_scheduler,
        steps=total_steps,
        max_grad_norm=float(training.get("max_grad_norm", 0.0)),
        auxiliary_gradient_ratio_cap=float(training.get("auxiliary_gradient_ratio_cap", 0.5)),
        balance_every=int(training.get("balance_every", 20)),
        checkpoint_every=int(training.get("checkpoint_every", 500)),
        log_every=int(training.get("log_every", 20)),
        data_identity=getattr(
            getattr(loaders["ntp"].dataset, "dataset", loaders["ntp"].dataset).sequences,
            "cache_identity",
            None,
        ),
        precision=training["precision"],
        deepspeed=using_deepspeed,
        activation_checkpointing=training["activation_checkpointing"],
        ranking_microbatch_samples=int(training.get("ranking_microbatch_samples", 0)),
    )
    if resume_from:
        logger.info("Resuming from %s at step %d", resume_from, trainer.resume(resume_from))
    if schedule_start and trainer.start_step < schedule_start:
        raise ValueError("Continuation schedule requires its matching resume checkpoint")
    if schedule_start:
        if learning_rate_scheduler is None:
            raise ValueError("Continuation warmup requires a cosine scheduler")
        # LambdaLR restores the old base_lrs; only the continuation schedule changes.
        learning_rate_scheduler.base_lrs = [base_learning_rate] * len(optimizer.param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = base_learning_rate
        logger.info("Continuation LR schedule starts at step %d with peak %.3g", schedule_start, base_learning_rate)
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "resolved_config.json").open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
        with (run_dir / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {"format": "ehr_state.deepspeed_joint.v1", "config": config},
                handle,
                indent=2,
                sort_keys=True,
            )
        logger.info("Starting joint pretraining with objectives: %s", sorted(loaders))
    trainer.train()
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        if using_deepspeed:
            from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

            state_dict = get_fp32_state_dict_from_zero_checkpoint(
                str(run_dir / "checkpoints"),
                tag=f"step_{total_steps:09d}",
                exclude_frozen_parameters=False,
            )
            restore_deepspeed_buffers(
                state_dict, run_dir / "checkpoints" / f"step_{total_steps:09d}"
            )
        else:
            state_dict = trainer.raw_model.state_dict()
        save_model_safetensors(state_dict, run_dir / "model.safetensors")
        logger.info("Exported final model to %s", run_dir / "model.safetensors")
        with (run_dir / "complete.json").open("w", encoding="utf-8") as handle:
            json.dump({"step": total_steps}, handle, indent=2)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
