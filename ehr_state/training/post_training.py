"""Train the supervised EHR encoder and select a checkpoint on validation data."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from ehr_state.config import TRAIN_CONFIG, load_yaml, resolve_paths
from ehr_state.datasets.mimic_iv.dataset import (
    IndexedTimelineWindows,
    ParquetSequenceStore,
    exact_history,
)
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import (
    FIXED_BIOLORD,
    supervised_component_metadata,
    union_components,
    validate_label_projection_checkpoint,
)
from ehr_state.models.predictor import SemanticSFT
from ehr_state.training.optimizers import grouped_adamw
from ehr_state.utils.checkpoint import (
    export_best_model,
    load_checkpoint_weights,
    read_checkpoint_config,
)
from ehr_state.utils.input_text import load_standard_embeddings


def deepspeed_config(zero_stage: int, zero_options: dict | None = None) -> dict:
    if zero_stage not in (2, 3):
        raise ValueError("zero_stage must be 2 or 3")
    if zero_options is None:
        zero_options = {}
    if not isinstance(zero_options, dict):
        raise ValueError("zero_options must be a dictionary")
    for key, value in zero_options.items():
        if key == "stage":
            raise ValueError("zero_options cannot override stage; use zero_stage")
        if key in {"overlap_comm", "contiguous_gradients", "reduce_scatter"}:
            if type(value) is not bool:
                raise ValueError(f"zero_options.{key} must be a boolean")
        elif key in {"reduce_bucket_size", "allgather_bucket_size"}:
            if type(value) is not int or value <= 0:
                raise ValueError(f"zero_options.{key} must be a positive integer")
        else:
            raise ValueError(f"Unsupported zero_options key: {key!r}")
    return {
        "bf16": {"enabled": True},
        "train_micro_batch_size_per_gpu": "auto",
        "train_batch_size": "auto",
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "zero_optimization": {
            "stage": zero_stage,
            "stage3_gather_16bit_weights_on_model_save": zero_stage == 3,
            **zero_options,
        },
    }


def collate(samples):
    lengths = torch.tensor([len(s["event_ids"]) for s in samples], dtype=torch.long)
    result = {}
    for key in ["event_ids", "item_ids", "unit_ids", "value_text_ids", "type_ids"]:
        result[key] = torch.cat(
            [torch.as_tensor(s[key], dtype=torch.long) for s in samples]
        ).unsqueeze(0)
    for key in ["times", "numeric_values", "numeric_mask"]:
        result[key] = torch.cat(
            [torch.as_tensor(s[key], dtype=torch.float32) for s in samples]
        ).unsqueeze(0)
    result["seq_mask"] = torch.ones_like(result["event_ids"], dtype=torch.bool)
    result["cu_seqlens"] = torch.cat(
        [torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).to(torch.int32)]
    )
    result["packed_max_seqlen"] = lengths.max().to(torch.int32)
    result["sample_ids"] = torch.repeat_interleave(
        torch.arange(len(samples)), torch.tensor([len(s["labels"]) for s in samples])
    )
    result["task_ids"] = torch.cat(
        [torch.as_tensor(s["task_ids"], dtype=torch.long) for s in samples]
    )
    result["labels"] = torch.cat([torch.as_tensor(s["labels"], dtype=torch.long) for s in samples])
    return result


def prediction_microbatches(inputs: dict, token_budget: int):
    """Bound inference activations while retaining Trainer's history order and tail trimming."""
    offsets = inputs["cu_seqlens"].tolist()
    lengths = [right - left for left, right in zip(offsets[:-1], offsets[1:], strict=True)]
    if token_budget < 1 or not lengths or max(lengths) > token_budget:
        raise ValueError("Validation history exceeds the inference event budget")
    if offsets[-1] <= token_budget:
        yield inputs
        return
    start = 0
    while start < len(lengths):
        stop = start + 1
        while stop < len(lengths) and offsets[stop + 1] - offsets[start] <= token_budget:
            stop += 1
        left, right = offsets[start], offsets[stop]
        part = {
            key: inputs[key][:, left:right]
            for key in (
                "event_ids",
                "item_ids",
                "unit_ids",
                "value_text_ids",
                "type_ids",
                "times",
                "numeric_values",
                "numeric_mask",
                "seq_mask",
            )
        }
        part["cu_seqlens"] = inputs["cu_seqlens"][start : stop + 1] - left
        part["packed_max_seqlen"] = inputs["packed_max_seqlen"].new_tensor(max(lengths[start:stop]))
        selected = (inputs["sample_ids"] >= start) & (inputs["sample_ids"] < stop)
        part["sample_ids"] = inputs["sample_ids"][selected] - start
        for key in ("task_ids", "labels"):
            part[key] = inputs[key][selected]
        yield part
        start = stop


def batches(
    lengths, budget=65536, max_samples=256, seed=42, shuffle=True, world_size=1, target_steps=None
):
    if len(lengths) == 0 or np.any(np.asarray(lengths) <= 0) or np.max(lengths) > budget:
        raise ValueError("Invalid input lengths or token budget")
    order = (
        np.random.default_rng(seed).permutation(len(lengths))
        if shuffle
        else np.arange(len(lengths))
    )
    result, current, tokens = [], [], 0
    for raw in order:
        index = int(raw)
        n = int(lengths[index])
        if current and (tokens + n > budget or len(current) == max_samples):
            result.append(current)
            current, tokens = [], 0
        current.append(index)
        tokens += n
    if current:
        result.append(current)
    if target_steps is not None:
        target = int(target_steps) * world_size
        if not len(result) <= target <= len(lengths):
            raise ValueError(
                f"Cannot fit all inputs in {target_steps} steps with token budget {budget}; need at least {math.ceil(len(result) / world_size)}"
            )
        heap = [(-len(group), i) for i, group in enumerate(result) if len(group) > 1]
        heapq.heapify(heap)
        while len(result) < target:
            _, i = heapq.heappop(heap)
            group = result[i]
            middle = len(group) // 2
            result[i] = group[:middle]
            result.append(group[middle:])
            for j in (i, len(result) - 1):
                if len(result[j]) > 1:
                    heapq.heappush(heap, (-len(result[j]), j))
        # Mix split and original batches so the extra steps are not a short-input tail.
        np.random.default_rng(seed + 1).shuffle(result)
    while len(result) % world_size:
        index = max((i for i, b in enumerate(result) if len(b) > 1), key=lambda i: len(result[i]))
        group = result[index]
        middle = len(group) // 2
        result[index : index + 1] = [group[:middle], group[middle:]]
    return result


class Histories(Dataset):
    def __init__(
        self, paths: dict[str, str], native_mapping: np.ndarray, max_events: int, *, validation=None
    ) -> None:
        self.max_events, self.mapping, self.validation = max_events, native_mapping, validation
        source = ParquetSequenceStore(paths["sequence_cache"], split=None)
        self.full = source if validation is not None else None
        self.native = ParquetSequenceStore(paths["native_sequence_cache"], split=None)
        self.source_cache_identity = {
            "joint": source.cache_identity,
            "native": self.native.cache_identity,
        }
        self.indexed = None
        self.native_indexed = None
        self.native_records = None
        if validation is None:
            self.indexed = IndexedTimelineWindows(
                paths["indexed_sequence_cache"],
                source_directory=source.directory,
                expected_identity=source.cache_identity,
            )
            self.to_train = np.full(len(source), -1, dtype=np.int32)
            mask = source.index.split.eq("train").to_numpy()
            self.to_train[mask] = np.arange(mask.sum())
            if not np.array_equal(
                np.diff(self.indexed.offsets), source.index.loc[mask, "row_count"]
            ):
                raise ValueError("Joint window order differs from the training adapter")
            cache = paths["sampled_cache"]
            with np.load(os.path.join(cache, "inputs.npz"), allow_pickle=False) as inputs:
                self.inputs = dict(inputs)
            with np.load(os.path.join(cache, "labels.npz"), allow_pickle=False) as labels:
                self.labels = dict(labels)
            if "native_record_count" in self.inputs:
                with open(os.path.join(cache, "complete.json"), encoding="utf-8") as handle:
                    complete = json.load(handle)
                if complete["source_cache_identity"] != self.source_cache_identity:
                    raise ValueError("Post-training histories refer to different sequence adapters")
                native_path = os.path.join(cache, "native_records.pt")
                self.native_records = torch.load(
                    native_path, map_location="cpu", weights_only=False
                )["rows"]
                count = int(self.inputs["native_record_count"])
                source_ids = self.inputs["sequence_source"]
                if len(self.native_records) != count or not (
                    np.all(source_ids[:count] == 1) and np.all(source_ids[count:] == 0)
                ):
                    raise ValueError("Native history masks do not align with post-training inputs")
            else:
                native_index_path = paths["native_indexed_cache"]
                if os.path.exists(os.path.join(native_index_path, "verified.json")):
                    self.native_indexed = IndexedTimelineWindows(
                        native_index_path,
                        source_directory=self.native.directory,
                        expected_identity=self.native.cache_identity,
                    )

    def __len__(self):
        return len(self.validation) if self.validation is not None else len(self.inputs["cutoff"])

    def __getitem__(self, index):
        if self.validation is not None:
            row = self.validation[index]
            source = self.native if row["sequence_source"] else self.full
            sequence = source[row["sequence_index"]]
            sample = exact_history(sequence, row, self.max_events)
            source_id = row["sequence_source"]
            if "task_ids" in row:
                task_ids, labels = row["task_ids"], row["labels"]
            else:
                task_ids, labels = [row["task_id"]], [row["label"]]
        else:
            source_id = int(self.inputs["sequence_source"][index])
            sequence = int(self.inputs["sequence_index"][index])
            cutoff = int(self.inputs["cutoff"][index])
            backend = self.native_indexed if source_id else self.indexed
            if not source_id:
                sequence = int(self.to_train[sequence])
                if sequence < 0:
                    raise ValueError("Training history belongs to a held-out patient")
            if source_id and self.native_records is not None:
                # New native rows carry the exact source mask, including ED admissions exclusions.
                sample = exact_history(
                    self.native[sequence], self.native_records[index], self.max_events
                )
            elif backend is None:
                original = self.native[sequence]
                if cutoff > len(original["event_ids"]):
                    raise ValueError("Native prefix exceeds patient history")
                sample = {
                    key: np.asarray(original[key])[max(0, cutoff - self.max_events) : cutoff]
                    for key in (
                        "event_ids",
                        "item_ids",
                        "unit_ids",
                        "value_text_ids",
                        "times",
                        "numeric_values",
                        "numeric_mask",
                        "type_ids",
                    )
                }
            else:
                sample = backend.get_window(sequence, max(0, cutoff - self.max_events), cutoff)
            if not source_id:
                keep = np.asarray(sample["times"]) >= 0
                sample = {key: value[keep] for key, value in sample.items()}
            start = int(self.inputs["label_start"][index])
            count = int(self.inputs["label_count"][index])
            task_ids, labels = (
                self.labels["task_id"][start : start + count],
                self.labels["label"][start : start + count],
            )
        if source_id:
            for key in ["item_ids", "unit_ids", "value_text_ids"]:
                sample[key] = self.mapping[np.asarray(sample[key], dtype=np.int64)]
        sample.update(task_ids=task_ids, labels=labels)
        return sample


class ValidateFinalStep(TrainerCallback):
    def __init__(self, max_hours: float = float("inf")) -> None:
        self.max_hours = max_hours
        self.started = 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        deadline = time.monotonic() - self.started >= self.max_hours * 3600
        if state.global_step == state.max_steps or deadline:
            control.should_evaluate = True
            control.should_save = True
        if deadline:
            control.should_training_stop = True


class PostTrainingTrainer(Trainer):
    def __init__(
        self,
        *,
        batch_plan: list[list[int]],
        specs: list[dict],
        optimizer_config: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.batch_plan = batch_plan
        self.optimizer_config = optimizer_config
        self.specs = specs
        self.compute_metrics = self.validation_metrics

    def get_train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_sampler=self.batch_plan[self.args.process_index :: self.args.world_size],
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

    def create_optimizer(self):
        if self.optimizer is None:
            if self.optimizer_config is None:
                raise ValueError("Post-training requires explicit optimizer_groups")
            self.optimizer, self.optimizer_report = grouped_adamw(self.model, self.optimizer_config)
        return self.optimizer

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:

            def multiplier(step):
                if step / num_training_steps < 0.8:
                    return min(1.0, (step + 1) / max(1, num_training_steps * 0.02))
                return 0.1 + 0.9 * max(0.0, (1 - step / num_training_steps) / 0.2)

            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer if optimizer is not None else self.optimizer, multiplier
            )
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = model(inputs)
        histories = result["loss_sum"].new_tensor(inputs["cu_seqlens"].numel() - 1)
        total = self.accelerator.reduce(histories, reduction="sum")
        loss = result["loss_sum"] * self.args.world_size / total
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite supervised loss")
        return (loss, result) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            budget = (self.optimizer_config or {}).get("eval_tokens_per_gpu")
            if budget is None:
                logits = model(inputs)["logits"].float()
            else:
                logits = torch.cat(
                    [
                        model(part)["logits"].float()
                        for part in prediction_microbatches(inputs, int(budget))
                    ]
                )
        # One row per history lets Trainer trim any duplicate distributed tail histories.
        rows = inputs["sample_ids"]
        histories = inputs["cu_seqlens"].numel() - 1
        counts = torch.bincount(rows, minlength=histories)
        positions = torch.arange(len(rows), device=rows.device) - (counts.cumsum(0) - counts)[rows]
        shape = (histories, int(counts.max()))
        probabilities = logits.new_full((*shape, logits.shape[-1]), -100)
        targets = rows.new_full((*shape, 2), -100)
        probabilities[rows, positions] = logits.softmax(-1)
        targets[rows, positions] = torch.stack((inputs["task_ids"], inputs["labels"]), dim=-1)
        return None, probabilities, targets

    def validation_metrics(self, prediction):
        tasks, labels = np.moveaxis(prediction.label_ids, -1, 0)
        valid = labels >= 0
        histories, positions = np.nonzero(valid)
        scores = prediction.predictions[valid]
        y, task_ids = labels[valid], tasks[valid]
        target_scores = prediction.predictions[histories, positions, y]
        loss = -np.log(np.maximum(target_scores, 1e-30))
        metrics = {"loss": float((loss / valid.sum(axis=1)[histories]).sum() / len(valid))}
        task_auc = []
        for index, spec in enumerate(self.specs):
            selected = task_ids == index
            truth = y[selected]
            classes = len(spec["prototype_keys"])
            if len(np.unique(truth)) != classes:
                raise ValueError(f"Validation must provide an AUROC for {spec['name']}")
            probs = scores[selected, :classes]
            auc = (
                roc_auc_score(truth, probs[:, 1])
                if classes == 2
                else roc_auc_score(truth, probs, multi_class="ovr", average="macro")
            )
            task_auc.append(float(auc))
            metrics[f"auroc/{spec['name']}"] = float(auc)
        metrics["mean_auroc"] = float(np.mean(task_auc))
        return metrics


def validate_posttraining_recipe(config: dict, previous: dict | None = None) -> None:
    """Validate event limits and forbid changing the recipe during optimizer resume."""
    for key in ("activation_checkpointing", "freeze_shared_projection"):
        if type(config.get(key, False)) is not bool:
            raise ValueError(f"{key} must be true or false")
    for key in ("max_events", "tokens_per_gpu"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["max_events"] > config["tokens_per_gpu"]:
        raise ValueError("A history cannot exceed the per-GPU event budget")
    if previous is not None:
        for key in ("max_events", "tokens_per_gpu", "freeze_shared_projection"):
            default = False if key == "freeze_shared_projection" else None
            if previous.get(key, default) != config.get(key, default):
                raise ValueError(f"Supervised resume changes {key}; start a new run")


def build_supervised_model(config: dict) -> tuple[SemanticSFT, np.ndarray, list[dict], dict]:
    """Load the recorded encoder and append source-domain component embeddings."""
    cache, max_events = config["sampled_cache"], config["max_events"]
    checkpoint = config["pretrained_checkpoint"]
    recorded = read_checkpoint_config(os.path.dirname(checkpoint))
    if recorded.get("data", {}).get("input_text_mode") != "standard_code":
        raise ValueError("Post-training text mode differs from the pretrained checkpoint")
    values = recorded["model"]
    with open(config["model_config"], encoding="utf-8") as handle:
        expected = json.load(handle)
    for key in (
        "dim",
        "depth",
        "heads",
        "kv_heads",
        "mlp_dim",
        "text_dim",
        "position_encoding",
        "rope_base",
    ):
        if values[key] != expected[key]:
            raise ValueError(f"Pretrained architecture differs from the project model at {key}")
    state = load_checkpoint_weights(checkpoint)
    validate_label_projection_checkpoint(values, state)
    if values.get("label_projection") != FIXED_BIOLORD:
        raise ValueError("Fixed BioLORD post-training requires a matching pretrained readout")

    source_adapter = os.path.join(config["sequence_cache"], "adapter.pt")
    native_adapter = os.path.join(config["native_sequence_cache"], "adapter.pt")
    source = torch.load(source_adapter, map_location="cpu", weights_only=False)
    native = torch.load(native_adapter, map_location="cpu", weights_only=False)
    native["embedding_matrix"] = load_standard_embeddings(
        config["standard_code_embeddings"], native_adapter, native["metadata"]
    )
    mapping, matrix, _ = union_components(
        source["metadata"],
        native["metadata"],
        native["embedding_matrix"],
        state["component_embedding.weight"],
    )
    component_metadata = supervised_component_metadata(
        source["metadata"], native["metadata"], len(matrix)
    )
    component_metadata = {
        key: component_metadata[key]
        for key in ("component_vocab", "component_vocab_size", "numeric_feature_keys")
    }
    with open(os.path.join(cache, "task_specs.json"), encoding="utf-8") as handle:
        specs = json.load(handle)
    semantic = torch.load(
        os.path.join(cache, "semantic_embeddings.pt"),
        map_location="cpu",
        weights_only=False,
    )["embeddings"]
    width = max(len(spec["prototype_keys"]) for spec in specs)
    text_dim = matrix.shape[1]
    proto = torch.zeros(len(specs), width, text_dim)
    mask = torch.zeros(len(specs), width, dtype=torch.bool)
    for i, spec in enumerate(specs):
        for j, key in enumerate(spec["prototype_keys"]):
            proto[i, j], mask[i, j] = semantic[key], True
    values.update(
        text_dim=text_dim,
        numeric_feature_keys=source["metadata"]["numeric_feature_keys"],
        max_sequence_length=max_events,
        ffn_alignment=expected["ffn_alignment"],
    )
    model = SemanticSFT(
        EHREncoderConfig(**values),
        matrix,
        proto,
        mask,
        label_projection=values["label_projection"],
    )
    loaded = {
        key: value for key, value in model.state_dict().items() if not key.startswith("encoder.")
    }
    loaded.update((key, value) for key, value in state.items() if key.startswith("encoder."))
    loaded["patient_readout.weight"] = state["patient_readout.weight"]
    model.load_state_dict(loaded, strict=True)
    model.encoder.embedding.value_text_proj.requires_grad_(
        not config.get("freeze_shared_projection", False)
    )
    model.encoder.activation_checkpointing = config.get("activation_checkpointing", False)
    del state, source, native, matrix, loaded
    return model, mapping, specs, component_metadata


def train(cli) -> None:
    stage = load_yaml(cli.config)["post_training"]
    config = stage["settings"] | resolve_paths(cli.config, stage["paths"])
    if config["zero_stage"] != 2:
        raise ValueError("This post-training recipe uses ZeRO-2")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", config["cuda_allocator"])
    previous = read_checkpoint_config(cli.resume) if cli.resume else None
    if previous is not None and previous.get("transition_supervision") is not None:
        raise ValueError("Resume requires a checkpoint trained with the same loss")
    output = config["output"]
    if not cli.resume and os.path.isdir(output) and os.listdir(output):
        raise FileExistsError(f"Use --resume or a new output directory: {output}")
    validate_posttraining_recipe(config, previous)
    max_events = config["max_events"]
    zero_stage = config["zero_stage"]
    args = TrainingArguments(
        output_dir=output,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=config.get("eval_batch_size", 1),
        num_train_epochs=1,
        max_steps=cli.max_steps or -1,
        # Trainer requires a scalar, but grouped_adamw owns every actual LR.
        learning_rate=config["optimizer_groups"]["encoder_hidden"]["lr"],
        gradient_accumulation_steps=1,
        weight_decay=0.01,
        max_grad_norm=1.0,
        seed=config["seed"],
        bf16=True,
        deepspeed=deepspeed_config(zero_stage, config.get("zero_options")),
        remove_unused_columns=False,
        dataloader_num_workers=config["workers"],
        logging_steps=10,
        eval_strategy="steps",
        save_strategy="steps",
        save_safetensors=True,
        eval_steps=config.get("eval_every_updates", 500),
        save_steps=config.get("eval_every_updates", 500),
        save_total_limit=2,
        metric_for_best_model="mean_auroc",
        greater_is_better=True,
        run_name=config["run_name"] if "run_name" in config else None,
        report_to=config["report_to"],
    )
    set_seed(args.seed)
    model, mapping, specs, component_metadata = build_supervised_model(config)

    histories = Histories(config, mapping, max_events)
    lengths = np.minimum(histories.inputs["cutoff"], max_events)
    plan = batches(
        lengths,
        budget=config["tokens_per_gpu"],
        max_samples=config["samples_per_gpu"],
        world_size=args.world_size,
        target_steps=config["target_steps"] if "target_steps" in config else None,
    )
    payload = torch.load(config["validation_cache"], map_location="cpu", weights_only=False)
    if payload["task_specs"] != specs:
        raise ValueError("Validation task identity differs from training")
    if (
        payload.get("source_cache_identity", histories.source_cache_identity)
        != histories.source_cache_identity
    ):
        raise ValueError("Post-training validation refers to different sequence adapters")
    validation = Histories(config, mapping, max_events, validation=payload["rows"])

    trainer = PostTrainingTrainer(
        model=model,
        args=args,
        batch_plan=plan,
        specs=specs,
        optimizer_config=config,
        data_collator=collate,
        train_dataset=histories,
        eval_dataset=validation,
        callbacks=[ValidateFinalStep(config.get("max_hours", float("inf")))],
    )
    run_config = {
        key: value
        for key, value in config.items()
        if key not in {"backend", "precision", "deepspeed"}
    }
    run_config["zero_stage"] = zero_stage
    run_config["input_text_mode"] = "standard_code"
    model.config.run = run_config
    if previous is not None:
        validate_label_projection_checkpoint(previous["model"])
        for key in (
            "dim",
            "depth",
            "heads",
            "kv_heads",
            "text_dim",
            "position_encoding",
            "rope_base",
            "label_projection",
        ):
            if previous["model"][key] != getattr(model.config, key):
                raise ValueError(f"Supervised resume changes model {key}")
        if previous.get("input_text_mode") != run_config["input_text_mode"]:
            raise ValueError("Supervised resume requires standard-code input embeddings")
    if args.should_save:
        with open(os.path.join(output, "config.json"), "w", encoding="utf-8") as handle:
            json.dump({**model.config.to_dict(), "run": run_config}, handle, indent=2)
    if args.process_index == 0:
        full_epoch_steps = len(plan) // args.world_size
        global_histories = [
            sum(len(batch) for batch in plan[start : start + args.world_size])
            for start in range(0, len(plan), args.world_size)
        ]
        schedule_steps = args.max_steps if args.max_steps > 0 else full_epoch_steps
        manifest = dict(
            full_epoch_steps=full_epoch_steps,
            lr_schedule_total_steps=schedule_steps,
            world_size=args.world_size,
            nominal_per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            tokens_per_gpu=config["tokens_per_gpu"],
            max_events_per_history=max_events,
            samples_per_gpu_cap=config["samples_per_gpu"],
            batch_statistics_scope="entire planned epoch",
            global_batch_histories_min=min(global_histories),
            global_batch_histories_max=max(global_histories),
            global_batch_histories_mean=sum(global_histories) / full_epoch_steps,
            histories=len(histories),
            labels=len(histories.labels["label"]),
            ffn_alignment=model.config.ffn_alignment,
            zero_stage=zero_stage,
            zero_options=config.get("zero_options", {}),
            cuda_allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default"),
            eval_batch_size=args.per_device_eval_batch_size,
            eval_tokens_per_gpu=config.get("eval_tokens_per_gpu"),
            eval_every_updates=config.get("eval_every_updates", 500),
            lr_warmup_fraction=0.02,
            lr_warmup_steps=math.ceil(schedule_steps * 0.02),
            lr_warmup_denominator=max(1, schedule_steps * 0.02),
            runtime_code_root=os.path.realpath(os.path.join(os.path.dirname(__file__), "..", "..")),
        )
        with open(os.path.join(output, "run_manifest.json"), "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
    result = trainer.train(resume_from_checkpoint=cli.resume)
    if args.should_save:
        best = trainer.state.best_model_checkpoint
        if best is None:
            raise RuntimeError("Post-training produced no validation-selected checkpoint")
        step = trainer.state.best_global_step
        validation_metrics = next(
            row
            for row in trainer.state.log_history
            if "eval_mean_auroc" in row and row["step"] == step
        )
        export_best_model(best, config["model_export"], component_metadata)
        with open(os.path.join(output, "summary.json"), "w", encoding="utf-8") as handle:
            json.dump(
                dict(
                    completed=trainer.state.global_step >= trainer.state.max_steps,
                    step=trainer.state.global_step,
                    total_steps=trainer.state.max_steps,
                    histories=len(histories),
                    global_batch_histories_min=min(
                        sum(len(batch) for batch in plan[start : start + args.world_size])
                        for start in range(0, len(plan), args.world_size)
                    ),
                    global_batch_histories_max=max(
                        sum(len(batch) for batch in plan[start : start + args.world_size])
                        for start in range(0, len(plan), args.world_size)
                    ),
                    metrics=result.metrics,
                    best_step=step,
                    best_validation=validation_metrics,
                ),
                handle,
                indent=2,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=TRAIN_CONFIG, help="Training YAML")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--resume")
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    train(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
