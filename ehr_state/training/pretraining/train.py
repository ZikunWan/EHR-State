"""Train the EHR encoder with token, time, value-ranking, and value-unit losses."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from collections.abc import Sequence
from itertools import zip_longest

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, DistributedSampler, IterableDataset
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from ehr_state.datasets.mimic_iv.dataset import IndexedTimelineWindows, ParquetSequenceStore
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.pretraining_model import EHRStateForPretraining
from ehr_state.training import deepspeed_config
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
    load_model_config,
    read_checkpoint_config,
    save_model_safetensors,
)
from ehr_state.utils.token_budget import BatchPlan, PlannedDataset, TrainerWindowBatchSampler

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
    if model_path is not None:
        config["model"] = yaml.safe_load(read_text(model_path))
    elif "model_config" in config:
        config["model"] = yaml.safe_load(read_text(os.path.join(directory, config["model_config"])))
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
        if key in data:
            data[key] = os.path.realpath(os.path.join(directory, data[key]))
    output = config["output"]
    for key in ("run_dir", "initialize_from"):
        if key in output:
            output[key] = os.path.realpath(os.path.join(directory, output[key]))
    return config


def ntp_loader(dataset, training: dict, rank: int, world: int, *, validation: bool) -> DataLoader:
    sampler = TrainerWindowBatchSampler(
        dataset,
        max_tokens=training["max_tokens_per_gpu"],
        max_samples=training["max_samples_per_gpu"],
        accumulation_steps=1 if validation else training["gradient_accumulation_steps"],
        rank=rank,
        world_size=world,
        seed=training["seed"],
        block_size=training["shuffle_block_size"],
    )
    return DataLoader(
        PlannedDataset(dataset),
        batch_sampler=sampler,
        collate_fn=collate_packed_sequences,
        num_workers=training["workers"],
    )


def build_loaders(config: dict, weights: dict, rank: int, world: int):
    data, training = config["data"], config["training"]
    settings = config["pretraining"]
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

    seed = training["seed"]
    context = settings["context_events"]
    time_unit = metadata["time_unit"]
    train = CausalWindowDataset(train_sequences, context, time_unit=time_unit)
    validation = CausalWindowDataset(val_sequences, context, time_unit=time_unit)
    if "validation" in config:
        validation_settings = config["validation"]
        limit = validation_settings["max_windows"]
        if limit is not None and limit < len(validation):
            rng = np.random.default_rng(validation_settings["seed"])
            indices = rng.choice(len(validation), size=limit, replace=False)
            validation = NTPSubset(validation, indices.tolist())
    loaders = {
        "train": {"ntp": ntp_loader(train, training, rank, world, validation=False)},
        "validation": {"ntp": ntp_loader(validation, training, rank, world, validation=True)},
    }
    for split in loaders:
        is_train = split == "train"
        ranking_key = "ranking_cache" if is_train else "ranking_validation_cache"
        unit_key = "value_unit_cache" if is_train else "value_unit_validation_cache"
        if weights["value_ranking"] and (is_train or ranking_key in data):
            ranking_sequences = train_sequences if is_train else val_sequences
            if is_train and "ranking_sequence_cache" in data:
                ranking_sequences = IndexedTimelineWindows(
                    data["ranking_sequence_cache"],
                    source_directory=path,
                    expected_identity=train_sequences.cache_identity,
                )
            ranking = ContinuousRankingDataset.from_cache(
                ranking_sequences,
                torch.load(data[ranking_key], map_location="cpu", weights_only=False),
                settings["ranking_context_events"],
                seed=seed,
            )
            loaders[split]["value_ranking"] = auxiliary_loader(
                ranking, collate_packed_ranking, training, rank, world, split, "ranking"
            )
        if weights["value_unit"] and (is_train or unit_key in data):
            records = torch.load(data[unit_key], map_location="cpu", weights_only=False)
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
        DistributedSampler(dataset, num_replicas=world, rank=rank, seed=training["seed"])
        if split == "train"
        else None
    )
    return DataLoader(
        dataset,
        sampler=sampler,
        collate_fn=collate,
        batch_size=training[f"{name}_groups_per_batch"],
        num_workers=training["auxiliary_workers"],
    )


class ObjectiveBatches(IterableDataset):
    """Join already packed NTP batches with the auxiliary batches for each update."""

    def __init__(self, loaders: dict[str, DataLoader], *, training: bool) -> None:
        self.loaders = loaders
        self.training = training

    def __len__(self) -> int:
        if self.training:
            return len(self.loaders["ntp"])
        return max(map(len, self.loaders.values()))

    def set_epoch(self, epoch: int) -> None:
        self.loaders["ntp"].batch_sampler.set_epoch(epoch)
        for name, loader in self.loaders.items():
            if name != "ntp":
                loader.sampler.set_epoch(epoch)
                loader.dataset.set_epoch(epoch)

    def __iter__(self):
        if not self.training:
            for values in zip_longest(*self.loaders.values()):
                yield {
                    name: value
                    for name, value in zip(self.loaders, values, strict=True)
                    if value is not None
                }
            return

        ntp = self.loaders["ntp"]
        auxiliary = {name: iter(loader) for name, loader in self.loaders.items() if name != "ntp"}
        updates = ntp.batch_sampler.updates_per_epoch
        finite = {
            name: min(len(self.loaders[name]), updates)
            for name in auxiliary
            if getattr(self.loaders[name].dataset, "finite", False)
        }
        for batch in ntp:
            plan = BatchPlan(*batch["batch_plan"].tolist())
            inputs = {"ntp": batch}
            if plan.micro + 1 == plan.micros:
                for name, iterator in auxiliary.items():
                    if name in finite and (
                        (plan.update + 1) * finite[name] // updates
                        == plan.update * finite[name] // updates
                    ):
                        continue
                    value = next(iterator, None)
                    if value is None:
                        iterator = auxiliary[name] = iter(self.loaders[name])
                        value = next(iterator)
                    inputs[name] = value
            yield inputs


class ObjectiveDataLoader(DataLoader):
    def set_epoch(self, epoch: int) -> None:
        self.dataset.set_epoch(epoch)


class CheckpointSelectors(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            latest = f"checkpoint-{state.global_step}"
            write_text(os.path.join(args.output_dir, "latest"), latest + "\n")
            if state.best_model_checkpoint:
                tag = os.path.basename(state.best_model_checkpoint)
                write_text(os.path.join(args.output_dir, "best"), tag + "\n")
                for directory in glob_paths(args.output_dir, "checkpoint-[0-9]*"):
                    if os.path.basename(directory) not in {latest, tag}:
                        shutil.rmtree(directory)


class PretrainingTrainer(Trainer):
    def __init__(self, *, weights: dict, **kwargs) -> None:
        super().__init__(**kwargs)
        self.weights = weights
        # The batch plan already normalizes across the entire accumulation window.
        self.model_accepts_loss_kwargs = True
        self.compute_metrics = self.validation_metrics

    def get_train_dataloader(self) -> DataLoader:
        return ObjectiveDataLoader(self.train_dataset, batch_size=None)

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        return DataLoader(
            self.eval_dataset if eval_dataset is None else eval_dataset, batch_size=None
        )

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
        targets = batches[0]["ntp"]["batch_plan"][-1].to(device) if batches else None
        return batches, targets

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model("joint", inputs)
        ntp = outputs["ntp"]
        loss = (
            (
                self.weights["next_token"] * ntp["event_loss_sum"]
                + self.weights["time"] * ntp["time_loss_sum"]
            )
            * self.args.world_size
            / num_items_in_batch
        )
        for name in ("value_ranking", "value_unit"):
            if name in outputs:
                loss = loss + self.weights[name] * outputs[name]["loss"]
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            outputs = model("joint", inputs)
        totals = torch.zeros((len(LOSSES), 2), dtype=torch.float64, device=self.args.device)
        if "ntp" in outputs:
            ntp = outputs["ntp"]
            totals[0, 0], totals[1, 0] = ntp["event_loss_sum"], ntp["time_loss_sum"]
            totals[:2, 1] = ntp["target_count"]
        for name in ("value_ranking", "value_unit"):
            if name in outputs:
                count = inputs[name]["group_count"]
                row = LOSSES.index(name)
                totals[row, 0] = outputs[name]["loss"] * count
                totals[row, 1] = count
        return None, totals[:, 0].unsqueeze(0), totals[:, 1].unsqueeze(0)

    def validation_metrics(self, prediction):
        sums = prediction.predictions.sum(axis=0)
        counts = prediction.label_ids.sum(axis=0)
        metrics = {
            name: float(total / count)
            for name, total, count in zip(LOSSES, sums, counts, strict=True)
            if count
        }
        metrics["loss"] = sum(self.weights[name] * value for name, value in metrics.items())
        if not np.isfinite(list(metrics.values())).all():
            raise FloatingPointError("Nonfinite pretraining validation loss")
        return metrics

    def _save(self, output_dir=None, state_dict=None):
        directory = output_dir or self.args.output_dir
        if state_dict is None:
            state_dict = self.model.state_dict()
        super()._save(directory, state_dict)
        heads = {
            key: value
            for key, value in state_dict.items()
            if key.startswith(("ntp.event_head.", "ntp.time_head."))
        }
        save_model_safetensors(heads, os.path.join(directory, "generation_heads.safetensors"))


def run(config: dict, *, resume: bool) -> None:
    training = config["training"]
    settings = config["pretraining"]
    output = os.fspath(config["output"]["run_dir"])
    if not resume and os.path.exists(output) and os.listdir(output):
        raise FileExistsError(f"Use --resume or a new run directory: {output}")
    checkpoints = os.path.join(output, "checkpoints")
    resume_path = (
        os.path.join(checkpoints, read_text(os.path.join(checkpoints, "latest")).strip())
        if resume
        else None
    )
    if resume_path and not os.path.isfile(os.path.join(resume_path, "trainer_state.json")):
        raise ValueError("Use output.initialize_from to start from a legacy checkpoint")
    objectives = config["objectives"]
    weights = dict(
        next_token=objectives["ntp"],
        time=settings["ntp_time_loss_weight"],
        value_ranking=objectives["value_ranking"],
        value_unit=objectives["value_unit"],
    )
    zero_stage = training["zero_stage"] if "zero_stage" in training else 2
    args = TrainingArguments(
        output_dir=checkpoints,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=training["gradient_accumulation_steps"],
        num_train_epochs=training["epochs"],
        learning_rate=training["learning_rate"],
        weight_decay=training["weight_decay"],
        max_grad_norm=0.0,
        lr_scheduler_type="constant",
        seed=training["seed"],
        bf16=True,
        deepspeed=deepspeed_config(zero_stage),
        ddp_find_unused_parameters=True,
        remove_unused_columns=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        report_to=training["report_to"] if "report_to" in training else "none",
    )
    set_seed(args.seed)
    loaders, metadata, embeddings = build_loaders(
        config, weights, args.process_index, args.world_size
    )
    values = dict(
        config["model"],
        text_dim=embeddings.shape[1],
        numeric_feature_keys=metadata["numeric_feature_keys"],
    )
    model = EHRStateForPretraining(
        EHREncoderConfig(**values),
        embeddings,
        event_vocab_size=metadata["event_vocab_size"],
        ranking_microbatch_samples=training["ranking_microbatch_samples"],
        **{
            key: settings[key]
            for key in (
                "ntp_time_scale_days",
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
    if not resume and "initialize_from" in config["output"]:
        source = os.fspath(config["output"]["initialize_from"])
        if load_model_config(source)["position_encoding"] != model.config.position_encoding:
            raise ValueError("Initialization position encoding differs")
        state = load_checkpoint_weights(source)
        loaded = model.state_dict()
        loaded.update({key: value for key, value in state.items() if key in loaded})
        model.load_state_dict(loaded, strict=True)
    model.encoder.activation_checkpointing = training["activation_checkpointing"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    trainer = PretrainingTrainer(
        model=model,
        args=args,
        weights=weights,
        train_dataset=ObjectiveBatches(loaders["train"], training=True),
        eval_dataset=ObjectiveBatches(loaders["validation"], training=False),
        optimizers=(optimizer, None),
        callbacks=[CheckpointSelectors()],
    )
    config_path = os.path.join(output, "config.json")
    run_config = {key: value for key, value in config.items() if key != "model"}
    run_config.update(
        training={
            **{
                key: value
                for key, value in training.items()
                if key not in {"backend", "precision", "deepspeed"}
            },
            "zero_stage": zero_stage,
        },
        objective_weights=weights,
        batch_settings=loaders["train"]["ntp"].batch_sampler.settings,
    )
    model_config = model.config.to_dict()
    if resume:
        previous = read_checkpoint_config(output)
        if previous["training"]["zero_stage"] != zero_stage:
            raise ValueError("Cannot resume after changing zero_stage")
        current = json.loads(json.dumps({**run_config, "model": model_config}))
        for key in ("data", "model", "objective_weights", "batch_settings", "pretraining"):
            if previous[key] != current[key]:
                raise ValueError(f"Cannot resume after changing {key}")
    elif args.should_save:
        write_text(config_path, json.dumps({**model_config, "run": run_config}, indent=2))
    trainer.train(resume_from_checkpoint=resume_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-config")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    run(load_config(os.path.realpath(args.config), args.model_config), resume=args.resume)
    return 0
