"""Train the supervised EHR encoder and select a checkpoint on validation data."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from ehr_state.datasets.mimic_iv.dataset import (
    IndexedTimelineWindows,
    ParquetSequenceStore,
    exact_history,
)
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import union_components
from ehr_state.models.predictor import SemanticSFT
from ehr_state.training import deepspeed_config
from ehr_state.utils import file_signature, read_text, write_text
from ehr_state.utils.checkpoint import (
    load_checkpoint_weights,
    load_model_config,
)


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


def initialize_supervised_stage(model, checkpoint):
    """Warm-start a new objective, preserving the learned shared projection."""
    checkpoint = os.fspath(checkpoint)
    values = load_model_config(checkpoint)
    for key in ("heads", "kv_heads", "position_encoding", "rope_base"):
        if values[key] != getattr(model.config, key):
            raise ValueError(f"Supervised initialization differs at {key}")
    state = load_file(str(checkpoint))
    projected = isinstance(model.state_projection, torch.nn.Linear)
    # Task IDs and their fixed semantic vectors must retain their meaning.
    for key in ("task_prototypes", "prototype_mask"):
        expected = getattr(model, key).detach().cpu()
        if not torch.equal(state[key], expected.to(state[key].dtype)):
            raise ValueError(f"Supervised initialization changes {key}")
    model.load_state_dict(state, strict=True)
    return dict(
        path=str(checkpoint),
        signature=file_signature(checkpoint),
        projection_restored=projected,
        optimizer="fresh for the new supervised stage",
    )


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
    if "transition_pre_classes" in samples[0]:
        before = torch.cat(
            [torch.as_tensor(s["transition_pre_classes"], dtype=torch.long) for s in samples]
        )
        indices = torch.nonzero(before >= 0, as_tuple=True)[0]
        result["transition_rows"] = indices
        result["transition_pre_classes"] = before[indices]
    return result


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
        self, root, cache, native_mapping, max_events, validation=None, transition_classes=None
    ):
        self.max_events, self.mapping, self.validation = max_events, native_mapping, validation
        base = os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses")
        source = ParquetSequenceStore(
            os.path.join(base, "ntp_adapter_patient_mimic_hospital_eicu"), split=None
        )
        self.full = source if validation is not None else None
        self.native = ParquetSequenceStore(
            os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days"), split=None
        )
        self.indexed = None
        self.native_indexed = None
        if validation is None:
            self.indexed = IndexedTimelineWindows(
                os.path.join(base, "vr_indexed_patient_mimic_hospital_eicu"),
                source_directory=source.directory,
                expected_identity=source.cache_identity,
            )
            self.to_train = np.full(len(source), -1, dtype=np.int32)
            mask = source.index.split.eq("train").to_numpy()
            self.to_train[mask] = np.arange(mask.sum())
            native_index_path = os.path.join(root, "input/cache/posttraining/native_indexed_200k")
            if os.path.exists(os.path.join(native_index_path, "verified.json")):
                self.native_indexed = IndexedTimelineWindows(
                    native_index_path,
                    source_directory=self.native.directory,
                    expected_identity=self.native.cache_identity,
                )
            self.inputs = dict(np.load(os.path.join(cache, "inputs.npz")))
            self.labels = dict(np.load(os.path.join(cache, "labels.npz")))
            self.transition_classes = None
            if transition_classes is not None:
                self.transition_classes = np.load(
                    transition_classes, mmap_mode="r", allow_pickle=False
                )
                if (
                    self.transition_classes.shape != self.labels["label"].shape
                    or self.transition_classes.dtype != np.int8
                ):
                    raise ValueError("Transition classes must align with the supervised labels")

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
            if backend is None:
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
            start = int(self.inputs["label_start"][index])
            count = int(self.inputs["label_count"][index])
            task_ids, labels = (
                self.labels["task_id"][start : start + count],
                self.labels["label"][start : start + count],
            )
            if self.transition_classes is not None:
                sample["transition_pre_classes"] = self.transition_classes[
                    start : start + count
                ].copy()
        if source_id:
            for key in ["item_ids", "unit_ids", "value_text_ids"]:
                sample[key] = self.mapping[np.asarray(sample[key], dtype=np.int64)]
        sample.update(task_ids=task_ids, labels=labels)
        return sample


class ValidateFinalStep(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == state.max_steps:
            control.should_evaluate = True
            control.should_save = True


class PostTrainingTrainer(Trainer):
    def __init__(self, *, batch_plan: list[list[int]], specs: list[dict], **kwargs) -> None:
        super().__init__(**kwargs)
        self.batch_plan = batch_plan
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
            encoder, projection = [], []
            for name, parameter in self.model.named_parameters():
                if parameter.requires_grad:
                    group = projection if name.startswith("state_projection.") else encoder
                    group.append(parameter)
            groups = [{"params": encoder, "lr": self.args.learning_rate}]
            if projection:
                groups.append({"params": projection, "lr": 10 * self.args.learning_rate})
            self.optimizer = torch.optim.AdamW(groups, weight_decay=self.args.weight_decay)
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
            logits = model(inputs)["logits"].float()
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


def train(cli) -> None:
    config = json.loads(read_text(cli.config))
    root = config["root"]
    cache = config["sampled_cache"]
    output = config["output"]
    max_events = config["max_events"]
    zero_stage = config["zero_stage"] if "zero_stage" in config else 2
    args = TrainingArguments(
        output_dir=output,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=2,
        num_train_epochs=1,
        max_steps=cli.max_steps or -1,
        learning_rate=1e-5,
        weight_decay=0.01,
        max_grad_norm=1.0,
        seed=config["seed"],
        bf16=True,
        deepspeed=deepspeed_config(zero_stage),
        remove_unused_columns=False,
        dataloader_num_workers=config["workers"],
        logging_steps=10,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=2,
        metric_for_best_model="mean_auroc",
        greater_is_better=True,
        run_name=config["run_name"] if "run_name" in config else None,
        report_to=config["report_to"],
    )
    set_seed(args.seed)
    state = load_checkpoint_weights(config["pretrained_checkpoint"])
    source = torch.load(
        os.path.join(
            root,
            "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu/adapter.pt",
        ),
        map_location="cpu",
        weights_only=False,
    )
    native = torch.load(
        os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days/adapter.pt"),
        map_location="cpu",
        weights_only=False,
    )
    mapping, matrix, _ = union_components(
        source["metadata"],
        native["metadata"],
        native["embedding_matrix"],
        state["component_embedding.weight"],
    )
    specs = json.loads(read_text(os.path.join(cache, "task_specs.json")))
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
    values = load_model_config(config["pretrained_checkpoint"])
    values.update(
        text_dim=text_dim,
        numeric_feature_keys=source["metadata"]["numeric_feature_keys"],
        max_sequence_length=max_events,
    )
    model = SemanticSFT(
        EHREncoderConfig(**values),
        matrix,
        proto,
        mask,
        use_state_projection=config["use_state_projection"],
    )
    loaded = {
        key: value for key, value in model.state_dict().items() if not key.startswith("encoder.")
    }
    loaded.update((key, value) for key, value in state.items() if key.startswith("encoder."))
    model.load_state_dict(loaded, strict=True)
    if "initial_supervised_checkpoint" in config:
        initialize_supervised_stage(model, config["initial_supervised_checkpoint"])
    model.encoder.activation_checkpointing = config["activation_checkpointing"]
    del state, source, native, matrix, loaded

    transition_classes = config["transition_classes"] if "transition_classes" in config else None
    if transition_classes is not None:
        model.transition_weights = tuple(config["transition_weights"])
    histories = Histories(root, cache, mapping, max_events, transition_classes=transition_classes)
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
    validation = Histories(root, cache, mapping, max_events, validation=payload["rows"])

    trainer = PostTrainingTrainer(
        model=model,
        args=args,
        batch_plan=plan,
        specs=specs,
        data_collator=collate,
        train_dataset=histories,
        eval_dataset=validation,
        callbacks=[ValidateFinalStep()],
    )
    run_config = {
        key: value
        for key, value in config.items()
        if key not in {"backend", "precision", "deepspeed"}
    }
    run_config["zero_stage"] = zero_stage
    if args.should_save:
        write_text(
            os.path.join(output, "config.json"),
            json.dumps({**model.config.to_dict(), "run": run_config}, indent=2),
        )
    trainer.train(resume_from_checkpoint=cli.resume)
    model_config = model.config.to_dict()
    model.config.run = run_config
    trainer.save_model()
    if args.should_save:
        best = trainer.state.best_model_checkpoint
        step = trainer.state.best_global_step
        validation_metrics = next(
            row
            for row in trainer.state.log_history
            if "eval_mean_auroc" in row and row["step"] == step
        )
        # The legacy PT export needs separate storages for tensors mapped from safetensors.
        best_weights = {key: value.clone() for key, value in load_checkpoint_weights(best).items()}
        torch.save(
            dict(
                model=best_weights,
                model_config=model_config,
                step=step,
                validation=validation_metrics,
            ),
            os.path.join(output, "checkpoint_best.pt"),
        )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv

    if args[:1] == ["train"]:
        args = args[1:]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--resume")
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    train(parser.parse_args(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
