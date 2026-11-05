"""ZeRO NTP training with BF16 autocast and target-weighted dynamic batches."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import shutil
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm

from ehr_state.datasets.sharded_timeline import file_digest
from ehr_state.datasets.token_budget import BatchPlan, TokenBudgetSampler
from ehr_state.training.joint import JointTrainer, ObjectiveSchedule, cosine_learning_rate
from ehr_state.training.generative import evaluate_generative
from ehr_state.training.ntp_schedule import TargetCosineScheduler
from ehr_state.training.finite_auxiliary import finite_batch_due
from ehr_state.training.pretrain_config import deepspeed_config, resume_signature
from ehr_state.utils.checkpoint import restore_deepspeed_buffers, save_model_safetensors

logger = logging.getLogger(__name__)


def _export_model(output: Path, step: int) -> None:
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

    state_dict = get_fp32_state_dict_from_zero_checkpoint(
        str(output / "checkpoints"),
        tag=f"step_{step:09d}",
        exclude_frozen_parameters=False,
    )
    restore_deepspeed_buffers(
        state_dict, output / "checkpoints" / f"step_{step:09d}"
    )
    save_model_safetensors(state_dict, output / "model.safetensors")
    logger.info("Exported final BF16 model to %s", output / "model.safetensors")


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _start_wandb(config: dict, output: Path, previous: dict | None):
    """Called only on rank zero; resume the identity stored with the checkpoint."""
    settings = config.get("wandb", {})
    project = settings.get("project") or os.environ.get("WANDB_PROJECT")
    if not settings.get("enabled", bool(project)):
        return None
    import wandb

    run = wandb.init(
        project=previous["project"] if previous else project,
        entity=previous["entity"] if previous else settings.get("entity"),
        name=output.name,
        id=previous["id"] if previous else uuid4().hex[:8],
        resume="must" if previous else "never",
        config=config,
        dir=str(output),
    )
    run.define_metric("trainer/step")
    run.define_metric("*", step_metric="trainer/step")
    return run


def _wandb_metrics(prefix: str, record: dict) -> dict:
    metrics = {"trainer/step": int(record["step"])}
    for key, value in record.items():
        if key in {"step", "datasets", "rank_datasets"}:
            continue
        if isinstance(value, (int, float)):
            metrics[f"{prefix}/{key}"] = value
    for dataset, values in record.get("datasets", {}).items():
        for key, value in values.items():
            if isinstance(value, (int, float)):
                metrics[f"{prefix}/{dataset}/{key}"] = value
    for task, values in record.get("generative_tasks", {}).items():
        for key, value in values.items():
            if isinstance(value, (int, float)):
                metrics[f"{prefix}/tasks/{task}/{key}"] = value
    if prefix == "train" and record.get("elapsed_seconds"):
        metrics["train/targets_per_second"] = record["targets"] / record["elapsed_seconds"]
    return metrics


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def _source_metrics(batch: dict, result: dict, size: int) -> torch.Tensor:
    """Detached per-source loss/target/correct/window sums, excluding sync padding."""
    values = torch.stack(
        (
            result["sample_loss_sums"],
            result["sample_target_counts"],
            result["sample_correct"],
            batch["target_weights"],
        ),
        dim=1,
    ).double()
    return values.new_zeros(size, 4).index_add_(0, batch["dataset_ids"], values)


def _source_records(values: list, names: list[str]) -> dict:
    records = {}
    total = sum(row[1] for row in values)
    for name, (loss, targets, correct, windows) in zip(names, values, strict=True):
        records[name] = dict(
            loss=loss / targets if targets else None,
            targets=int(targets),
            target_fraction=targets / total if total else 0.0,
            accuracy=correct / targets if targets else None,
            windows=int(windows),
        )
    return records


def _timing_sums(result: dict) -> torch.Tensor:
    return torch.stack([
        result[name].detach().double() for name in (
            "event_loss_sum", "time_loss_sum", "time_absolute_error_days_sum",
            "time_positive_error_days_sum", "time_positive_count",
        )
    ])


def _timing_records(values: list[float], targets: float) -> dict:
    event, timing, error, positive_error, positive = values
    return dict(
        event_loss=event / targets,
        time_loss=timing / targets,
        time_mae_minutes=error * 1440.0 / targets,
        positive_time_mae_minutes=positive_error * 1440.0 / positive if positive else None,
        zero_interval_fraction=1.0 - positive / targets,
    )


class ZeroNTPTrainer:
    """Train masked-timepoint or left-shift NTP with equal per-target weight.

    ``batch_plan`` contains epoch/update/micro boundaries. Causal windows may be
    padded or concatenated with explicit attention boundaries. Checkpoints commit
    only complete optimizer updates, including rank-specific RNG and the sampler's
    consumed (not prefetched) cursor. World-size changes are rejected.
    """

    def __init__(
        self,
        engine,
        loader: DataLoader,
        *,
        config: dict,
        manifest: dict,
        val_loader: DataLoader | None = None,
        generative_val_loader: DataLoader | None = None,
        auxiliary_loaders: dict[str, DataLoader] | None = None,
    ) -> None:
        if not isinstance(loader.batch_sampler, TokenBudgetSampler):
            raise TypeError("ZeRO NTP requires a TokenBudgetSampler")
        self.engine, self.loader = engine, loader
        self.val_loader = val_loader
        self.generative_val_loader = generative_val_loader
        self.sampler = loader.batch_sampler
        self.config, self.manifest = config, manifest
        self.output = Path(config["output"]["run_dir"])
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        self.device = engine.device
        self.step = 0
        self.total_targets = 0
        self.total_events = 0
        self.total_windows = 0
        self.dataset_names = getattr(loader.dataset.dataset, "dataset_names", [])
        self.predict_time = config.get("pretraining", {}).get("ntp_time_loss_weight", 0.0) > 0
        self.wandb_run = None
        self.auxiliary = None
        self.objective_schedule = ObjectiveSchedule(**config.get("objectives", {}))
        if auxiliary_loaders:
            if set(auxiliary_loaders) - {"value_ranking", "value_unit", "generative"}:
                raise ValueError("Unknown NTP-led auxiliary objective")
            self.auxiliary = JointTrainer(
                engine, {"ntp": loader, **auxiliary_loaders}, engine.optimizer,
                device=self.device, output_dir=self.output,
                schedule=self.objective_schedule, steps=config["training"]["steps"],
                auxiliary_gradient_ratio_cap=0, deepspeed=True,
                precision=config["training"]["precision"],
                activation_checkpointing=config["training"]["activation_checkpointing"],
                ranking_microbatch_samples=config["training"].get("ranking_microbatch_samples", 0),
            )

    def _log_record(self, prefix: str, record: dict) -> None:
        """Write and upload the same globally reduced metrics on rank zero."""
        with (self.output / f"{prefix}_losses.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        if self.wandb_run is not None:
            self.wandb_run.log(_wandb_metrics(prefix, record))

    def _prune_checkpoints(self, parent: Path, latest: str) -> None:
        """Keep the latest checkpoint and the checkpoint with the lowest val loss."""
        keep = {latest}
        validation_path = self.output / "val_losses.jsonl"
        best = None
        if validation_path.exists():
            records = [
                json.loads(line) for line in validation_path.read_text().splitlines() if line
            ]
            for record in sorted(records, key=lambda row: row["val_loss"]):
                name = f"step_{int(record['step']):09d}"
                if (parent / name / "complete.json").exists():
                    best = dict(
                        checkpoint=name,
                        step=int(record["step"]),
                        val_loss=float(record["val_loss"]),
                    )
                    keep.add(name)
                    break
        best_path = parent / "best.json"
        if best is not None:
            _write_json(best_path, best)
        elif best_path.exists():
            best_path.unlink()
        if self.config["training"].get("keep_all_checkpoints", False):
            return
        preserve_through = self.config["training"].get("preserve_checkpoints_through", 0)
        for checkpoint in parent.glob("step_*"):
            step = checkpoint.name.removeprefix("step_")
            if (checkpoint.is_dir() and step.isdecimal()
                    and int(step) > preserve_through and checkpoint.name not in keep):
                shutil.rmtree(checkpoint)

    def save_checkpoint(self) -> Path:
        """All ranks save; only a directory with a completion marker is resumable."""
        parent = self.output / "checkpoints"
        name = f"step_{self.step:09d}"
        target = parent / name
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite completed checkpoint: {target}")
        state = dict(
            step=self.step,
            sampler=self.sampler.state_dict(),
            manifest=self.manifest,
            total_targets=self.total_targets,
            total_events=self.total_events,
            total_windows=self.total_windows,
        )
        if self.auxiliary is not None:
            state["auxiliary_samplers"] = {
                name: loader.state_dict() for name, loader in self.auxiliary.loaders.items()
                if name != "ntp"
            }
        self.engine.save_checkpoint(
            str(parent), tag=target.name, client_state=state, save_latest=False
        )
        rng_path = target / f"rng_rank_{self.rank}.pt"
        torch.save(_rng_state(), rng_path)
        dist.barrier()
        if self.rank == 0:
            _write_json(target / "complete.json", state)
            _write_json(parent / "latest.json", {"checkpoint": name, "step": self.step})
            self._prune_checkpoints(parent, name)
        dist.barrier()
        return target

    def resume(self, checkpoint: str | Path) -> None:
        """Restore an exact-topology ZeRO checkpoint, not a legacy Torch checkpoint."""
        checkpoint = Path(checkpoint).resolve()
        state = json.loads((checkpoint / "complete.json").read_text())
        if state["manifest"].get("resume_signature") != self.manifest["resume_signature"]:
            raise ValueError("Checkpoint model, data, optimizer, or topology differs")
        if int(state["step"]) > self.config["training"]["steps"]:
            raise ValueError("Configured epoch budget ends before the checkpoint step")
        self.sampler.load_state_dict(state["sampler"])
        loaded, client = self.engine.load_checkpoint(str(checkpoint.parent), tag=checkpoint.name)
        if loaded is None:
            raise ValueError(f"DeepSpeed could not load checkpoint {checkpoint}")
        mismatches = [
            key for key, value in state.items() if key != "manifest" and client.get(key) != value
        ]
        if client["manifest"].get("resume_signature") != state["manifest"].get("resume_signature"):
            mismatches.append("manifest.resume_signature")
        if mismatches:
            raise ValueError("Inconsistent DeepSpeed checkpoint state: " + ", ".join(mismatches))
        self.step = int(state["step"])
        self.total_targets, self.total_events = state["total_targets"], state["total_events"]
        self.total_windows = state.get("total_windows", 0)
        if self.auxiliary is not None:
            for name, loader_state in state["auxiliary_samplers"].items():
                self.auxiliary.loaders[name].load_state_dict(loader_state)
        _restore_rng(torch.load(
            checkpoint / f"rng_rank_{self.rank}.pt", map_location="cpu", weights_only=False
        ))
        if self.rank == 0:
            # A crash may leave metrics newer than the last committed weights.
            # Remove only that uncommitted tail before replaying those updates.
            for name in ("train_losses.jsonl", "val_losses.jsonl"):
                path = self.output / name
                if path.exists():
                    lines = path.read_text().splitlines()
                    retained = [line for line in lines if json.loads(line)["step"] <= self.step]
                    if len(retained) != len(lines):
                        path.write_text("\n".join(retained) + "\n")
        dist.barrier()

    @torch.no_grad()
    def evaluate(self) -> None:
        """Monitor fixed held-out targets without advancing training or scheduler state."""
        if self.val_loader is None:
            return
        self.engine.eval()
        metrics = torch.zeros(3, dtype=torch.float64, device=self.device)
        timing = metrics.new_zeros(5)
        sources = metrics.new_zeros(len(self.dataset_names), 4)
        for batch in tqdm(
            self.val_loader,
            desc="Validation",
            disable=self.rank != 0,
            dynamic_ncols=True,
            total=(
                self.val_loader.batch_sampler.updates_per_epoch
                if self.config.get("pretraining", {}).get("ntp_mode") == "causal_window"
                else None
            ),
        ):
            batch.pop("batch_plan")
            batch = {key: value.to(self.device) for key, value in batch.items()}
            result = self.engine("ntp", batch)
            if "next_event_ids" in batch:
                metrics[0] += result["loss_sum"].double()
                metrics[1] += result["target_count"]
                metrics[2] += result["correct"]
                sources += _source_metrics(batch, result, len(self.dataset_names))
                if self.predict_time:
                    timing += _timing_sums(result)
                continue
            weights = batch["target_weights"]
            losses = torch.nn.functional.cross_entropy(
                result["logits"].float(), batch["target_event_ids"], reduction="none"
            )
            metrics[0] += (losses * weights).sum().double()
            metrics[1] += weights.sum()
            metrics[2] += (
                (result["logits"].argmax(-1) == batch["target_event_ids"]) * weights
            ).sum()
        dist.all_reduce(metrics)
        if self.predict_time:
            dist.all_reduce(timing)
            if not torch.isfinite(timing).all():
                raise FloatingPointError("Validation produced nonfinite timing metrics")
        if self.dataset_names:
            dist.all_reduce(sources)
        generative_metrics = (
            evaluate_generative(self.engine, self.generative_val_loader)
            if self.generative_val_loader is not None else {}
        )
        loss_sum, targets, correct = metrics.tolist()
        if not torch.isfinite(metrics).all() or targets == 0:
            raise FloatingPointError("Validation produced no targets or nonfinite loss")
        if self.rank == 0:
            record = dict(
                step=self.step,
                val_loss=loss_sum / targets,
                val_accuracy=correct / targets,
                targets=int(targets),
                total_train_targets=self.total_targets,
                datasets=_source_records(sources.tolist(), self.dataset_names),
            )
            if self.predict_time:
                record.update(_timing_records(timing.tolist(), targets))
            record.update(generative_metrics)
            self._log_record("val", record)
            logger.info(
                "Step %d val_loss=%.6f (%d targets)", self.step, record["val_loss"], targets
            )
        self.engine.train()

    def train(self) -> None:
        """Consume complete target windows; reduce metrics over all ranks."""
        training = self.config["training"]
        total_steps = training["steps"]
        iterator = iter(self.loader)
        self.engine.train()
        progress = tqdm(
            total=total_steps,
            initial=self.step,
            desc="NTP updates",
            disable=self.rank != 0,
            dynamic_ncols=True,
        )
        last_saved = self.step
        while self.step < total_steps:
            started = time.monotonic()
            auxiliary_weights = {
                name: weight for name, weight in self.objective_schedule.weights(self.step + 1).items()
                if name in {"value_ranking", "value_unit", "generative"} and weight > 0
            } if self.auxiliary is not None else {}
            if self.auxiliary is not None:
                auxiliary_weights = self.auxiliary.available_weights(auxiliary_weights)
                if training.get("spread_finite_auxiliary", False):
                    auxiliary_weights = {
                        name: weight for name, weight in auxiliary_weights.items()
                        if self.auxiliary.loaders[name].cycle or finite_batch_due(
                            self.step, total_steps, len(self.auxiliary.loaders[name].loader))
                    }
            self.engine.module.encoder.activation_checkpointing = training["activation_checkpointing"] is True
            torch.cuda.reset_peak_memory_stats(self.device)
            metrics = torch.zeros(6, dtype=torch.float64, device=self.device)
            timing = metrics.new_zeros(5)
            sources = metrics.new_zeros(self.world_size, len(self.dataset_names), 4)
            expected_micro = 0
            data_wait_seconds = 0.0
            while True:
                data_started = time.monotonic()
                try:
                    batch = next(iterator)
                except StopIteration:
                    if expected_micro:
                        raise RuntimeError("Loader ended inside an optimizer window") from None
                    if training.get("epochs") and self.sampler.epoch >= training["epochs"]:
                        raise RuntimeError(
                            "Requested epoch exhausted before expected updates"
                        ) from None
                    iterator = iter(self.loader)
                    batch = next(iterator)
                data_wait_seconds += time.monotonic() - data_started
                plan = BatchPlan(*batch.pop("batch_plan").tolist())
                if (plan.epoch, plan.update) != (
                    self.sampler.epoch,
                    self.sampler.update,
                ) or plan.micro != expected_micro:
                    raise ValueError("DataLoader returned an out-of-order batch plan")
                batch = {
                    key: value.to(self.device, non_blocking=True) for key, value in batch.items()
                }
                boundary = plan.micro == plan.micros - 1
                self.engine.set_gradient_accumulation_boundary(boundary and not auxiliary_weights)
                result = self.engine("ntp", batch)
                valid_loss = torch.isfinite(result["loss"]).to(torch.int32)
                dist.all_reduce(valid_loss, op=dist.ReduceOp.MIN)
                if not valid_loss.item():
                    raise FloatingPointError("Nonfinite NTP loss on at least one rank")
                weights = batch["target_weights"]
                causal = "next_event_ids" in batch
                if causal:
                    count = result["target_count"]
                    loss_sum = result["loss_sum"]
                    correct = result["correct"]
                else:
                    count = weights.sum()
                    target_losses = torch.nn.functional.cross_entropy(
                        result["logits"].float(), batch["target_event_ids"], reduction="none"
                    )
                    loss_sum = (target_losses * weights).sum()
                    correct = (
                        (result["logits"].argmax(-1) == batch["target_event_ids"]) * weights
                    ).sum()
                # ZeRO averages gradients across ranks. Weight by target count,
                # not equally by micro-batch, so changing packing preserves CE.
                loss = loss_sum * (
                    self.world_size
                    / plan.global_targets
                    * self.config.get("objectives", {}).get("ntp", 1.0)
                )
                self.engine.backward(loss, scale_wrt_gas=False)
                with torch.no_grad():
                    metrics[0] += loss_sum.detach().double()
                    metrics[1] += count
                    if "sequence_lengths" in batch:
                        metrics[2] += (batch["sequence_lengths"] * weights).sum()
                    else:
                        metrics[2] += (batch["seq_mask"].sum(1) * weights).sum()
                    metrics[3] += batch["seq_mask"].numel()
                    metrics[4] += correct
                    metrics[5] += weights.sum()
                    if causal:
                        sources[self.rank] += _source_metrics(
                            batch, result, len(self.dataset_names)
                        )
                        if self.predict_time:
                            timing += _timing_sums(result)
                expected_micro += 1
                if boundary:
                    break
            learning_rate = self.engine.get_lr()[0]
            if isinstance(self.engine.lr_scheduler, TargetCosineScheduler):
                self.engine.lr_scheduler.targets = self.total_targets + plan.global_targets
            auxiliary_losses = {}
            if auxiliary_weights:
                auxiliary_losses, _, _, _ = self.auxiliary._deepspeed_objective_step(auxiliary_weights)
                auxiliary_names = tuple(auxiliary_weights)
                auxiliary_values = torch.tensor(
                    [auxiliary_losses.get(name, 0.0) for name in auxiliary_names],
                    dtype=torch.float64, device=self.device,
                )
                dist.all_reduce(auxiliary_values)
                auxiliary_losses = dict(zip(
                    auxiliary_names,
                    (auxiliary_values / self.world_size).tolist(), strict=True,
                ))
            else:
                self.engine.step()
            self.sampler.commit(plan)
            self.step += 1
            dist.all_reduce(metrics)
            if self.predict_time:
                dist.all_reduce(timing)
                if not torch.isfinite(timing).all():
                    raise FloatingPointError("Training produced nonfinite timing metrics")
            loss_sum, targets, events, padded, correct, windows = metrics.tolist()
            if int(targets) != plan.global_targets:
                raise ValueError("Observed labels differ from the sampler's global target count")
            self.total_targets += int(targets)
            self.total_events += int(events)
            self.total_windows += int(windows)
            log_step = self.step == 1 or self.step % training["log_every"] == 0
            if log_step:
                if self.dataset_names:
                    dist.all_reduce(sources)
                memory = torch.tensor(
                    [
                        torch.cuda.max_memory_allocated(self.device) / 2**30,
                        torch.cuda.max_memory_reserved(self.device) / 2**30,
                    ],
                    device=self.device,
                )
                dist.all_reduce(memory, op=dist.ReduceOp.MAX)
            if self.rank == 0:
                if log_step:
                    record = dict(
                        step=self.step,
                        loss=loss_sum / targets,
                        accuracy=correct / targets,
                        targets=int(targets),
                        real_events=int(events),
                        padded_events=int(padded),
                        padding_fraction=1 - events / padded,
                        micro_batches_per_rank=expected_micro,
                        total_targets=self.total_targets,
                        total_events=self.total_events,
                        windows=int(windows),
                        total_windows=self.total_windows,
                        epoch_fraction=self.total_windows / len(self.loader.dataset),
                        datasets=_source_records(sources.sum(0).tolist(), self.dataset_names),
                        rank_datasets=[
                            _source_records(rows, self.dataset_names) for rows in sources.tolist()
                        ],
                        elapsed_seconds=time.monotonic() - started,
                        data_wait_seconds=data_wait_seconds,
                        learning_rate=learning_rate,
                        peak_allocated_gib=memory[0].item(),
                        peak_reserved_gib=memory[1].item(),
                    )
                    if self.predict_time:
                        record.update(_timing_records(timing.tolist(), targets))
                    record["ntp_loss"] = record["loss"]
                    if self.auxiliary is not None:
                        for name, loader in self.auxiliary.loaders.items():
                            if not loader.cycle:
                                record[f"{name}_batches_consumed"] = loader.consumed_batches
                    record["total_loss"] = record["loss"] * self.objective_schedule.ntp
                    for name, value in auxiliary_losses.items():
                        record[f"{name}_loss"] = value
                        record[f"{name}_weight"] = auxiliary_weights.get(name, 0.0)
                        record[f"weighted_{name}_loss"] = value * auxiliary_weights.get(name, 0.0)
                        record["total_loss"] += record[f"weighted_{name}_loss"]
                    self._log_record("train", record)
                    progress.set_postfix(
                        loss=f"{record['loss']:.4f}",
                        vram=f"{record['peak_reserved_gib']:.1f}G",
                        targets_s=f"{targets / record['elapsed_seconds']:.0f}",
                    )
                progress.update()
            evaluated = self.val_loader is not None and self.step % self.config["validation"]["every_steps"] == 0
            if evaluated:
                self.evaluate()
            if evaluated or self.step % training["checkpoint_every"] == 0:
                self.save_checkpoint()
                last_saved = self.step
        if self.step > 1 and self.step % self.config["validation"]["every_steps"]:
            self.evaluate()
        if last_saved != self.step:
            self.save_checkpoint()
        progress.close()
        if self.dataset_names and training.get("max_steps") is None:
            epochs = training["epochs"]
            expected_targets = int(self.loader.dataset.dataset.lengths.sum()) * epochs
            if (
                self.total_targets != expected_targets
                or self.total_windows != len(self.loader.dataset) * epochs
                or (self.sampler.epoch, self.sampler.update) != (epochs, 0)
            ):
                raise ValueError("Epoch coverage mismatch; refusing completion marker")
        if self.rank == 0:
            _write_json(
                self.output / "complete.json",
                dict(
                    step=self.step,
                    total_targets=self.total_targets,
                    total_events=self.total_events,
                    total_windows=self.total_windows,
                    completed_epochs=self.sampler.epoch,
                ),
            )


def run_zero_ntp(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    config: dict,
    device: torch.device,
    rank: int,
    world_size: int,
    data_identity: dict,
    val_loader: DataLoader | None = None,
    auxiliary_loaders: dict[str, DataLoader] | None = None,
    generative_val_loader: DataLoader | None = None,
    resume_from: str | None = None,
) -> None:
    """Initialize the real DeepSpeed engine; never silently fall back to DDP/FP32."""
    if device.type != "cuda":
        raise ValueError(
            "DeepSpeed NTP requires CUDA; use backend=torch, precision=fp32 for CPU checks"
        )
    training = dict(config["training"])
    planned_steps = loader.batch_sampler.updates_for_epochs(training["epochs"])
    max_steps = training.get("max_steps")
    if max_steps is not None and max_steps > planned_steps:
        raise ValueError("training.max_steps exceeds the available epoch updates")
    training["steps"] = max_steps if max_steps is not None else planned_steps
    config = {**config, "training": training}
    if training["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is unsupported on this device; explicitly select precision=fp32")
    import deepspeed

    output = Path(config["output"]["run_dir"])
    latest = output / "checkpoints" / "latest.json"
    if not resume_from and latest.exists():
        published = json.loads(latest.read_text())
        resume_from = str(latest.parent / published["checkpoint"])
    if output.exists() and any(output.iterdir()) and not resume_from:
        raise FileExistsError(
            "Nonempty output.run_dir has no complete checkpoint; clear the incomplete run "
            "or select another --run-dir"
        )
    initialization = config.get("output", {}).get("initialize_from")
    data_identity = dict(data_identity)
    if config.get("data", {}).get("generative_cache"):
        data_identity["generative_cache"] = file_digest(
            Path(config["data"]["generative_cache"]) / "complete.json"
        )
    initialization_info = None
    previous_wandb = None
    if resume_from:
        previous = json.loads((Path(resume_from) / "complete.json").read_text())
        initialization_info = previous["manifest"].get("initialization")
        previous_wandb = previous["manifest"].get("wandb")
    elif initialization:
        checkpoint = Path(initialization)
        source_dir = checkpoint.parent if checkpoint.is_file() else checkpoint
        previous = json.loads((source_dir / "complete.json").read_text())
        if checkpoint.suffix == ".safetensors":
            from safetensors.torch import load_file

            previous["manifest"] = json.loads((source_dir / "manifest.json").read_text())
            saved_config = json.loads((source_dir / "resolved_config.json").read_text())
            if saved_config.get("model") != config.get("model"):
                raise ValueError("Initialization model configuration differs")
        source_identity = {k: v for k, v in previous["manifest"]["data_identity"].items()
                           if k not in {"ranking_cache", "value_unit_cache"}}
        if source_identity != data_identity:
            raise ValueError("Initialization checkpoint vocabulary/data identity differs")
        if checkpoint.suffix == ".safetensors":
            saved = load_file(str(checkpoint), device="cpu")
            prefixes = ("encoder.", "component_embedding.", "ntp.", "generative_embedding.")
            names = {key for key in model.state_dict() if key.startswith(prefixes)}
            if names - saved.keys():
                raise ValueError("Initialization is missing encoder or NTP/time parameters")
            model.load_state_dict({key: saved[key] for key in names}, strict=False)
        else:
            saved = torch.load(
                checkpoint / "mp_rank_00_model_states.pt", map_location="cpu", weights_only=False
            )
            model.load_state_dict(saved["module"], strict=True)
        initialization_info = dict(
            checkpoint=str(checkpoint),
            step=previous["step"],
            optimizer_restored=False,
        )
        del saved
    data_identity = dict(data_identity)
    for name, path_key in (("value_ranking", "ranking_cache"), ("value_unit", "value_unit_cache")):
        if auxiliary_loaders and name in auxiliary_loaders:
            path = Path(config["data"][path_key])
            data_identity[path_key] = file_digest(path)
    if not dist.is_initialized():
        # Avoid implicit MPI discovery for a single-GPU invocation.
        for name, value in dict(
            RANK=rank,
            WORLD_SIZE=world_size,
            LOCAL_RANK=device.index or 0,
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=29500,
        ).items():
            os.environ.setdefault(name, str(value))
    # Cached vectors and disabled heads remain frozen.
    trainable_prefixes = ["encoder.", "ntp.", "generative_embedding."]
    if auxiliary_loaders:
        trainable_prefixes.extend(f"{name}." for name in auxiliary_loaders)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(tuple(trainable_prefixes)))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    scheduler = None
    if (
        training["learning_rate_schedule"] in {"cosine", "warmup_constant_decay"}
        and training["learning_rate_schedule_unit"] == "targets"
    ):
        scheduler = TargetCosineScheduler(
            optimizer,
            total_targets=int(loader.dataset.dataset.lengths.sum()) * training["epochs"],
            training=training,
        )
    elif training["learning_rate_schedule"] == "cosine":
        base = training["learning_rate"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: (
                cosine_learning_rate(
                    step + 1,
                    training["steps"],
                    base,
                    warmup_steps=training["learning_rate_warmup_steps"],
                    minimum_learning_rate=training["minimum_learning_rate"],
                )
                / base
            ),
        )
    ds_config = deepspeed_config(training, world_size)
    engine, _, _, _ = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config=ds_config,
    )
    manifest = dict(
        format=(
            "ehr_state.zero_ntp.causal.v1"
            if config.get("pretraining", {}).get("ntp_mode") == "causal_window"
            else "ehr_state.zero_ntp.v2"
        ),
        config=config,
        resume_signature=resume_signature(config, data_identity, world_size),
        data_identity=data_identity,
        world_size=world_size,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=platform.python_version(),
        deepspeed=deepspeed.__version__,
        deepspeed_config=ds_config,
        initialization=initialization_info,
    )
    existing = output / "manifest.json"
    if existing.exists():
        previous = json.loads(existing.read_text())
        if previous.get("resume_signature") != manifest["resume_signature"]:
            raise ValueError("Existing run model, data, optimizer, or topology differs")
    # Every rank must finish reading before rank zero truncates the shared file.
    dist.barrier()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        _write_json(existing, manifest)
        _write_json(output / "resolved_config.json", config)
        zero_stage = training["deepspeed"]["zero_optimization"]["stage"]
        logger.info(
            "ZeRO-%d %s: fixed targets/update=%s; up to %d micro-batches/update; "
            "%d event budget/GPU; dropped tail targets/epoch=%d",
            zero_stage,
            training["precision"],
            training["global_targets_per_step"],
            training["gradient_accumulation_steps"],
            training["max_tokens_per_gpu"],
            loader.batch_sampler.dropped_targets_per_epoch,
        )
        logger.info(
            "Sampler=%s, train windows=%d, updates=%d, epochs=%s, run_dir=%s",
            training["batch_sampler"],
            len(loader.dataset),
            training["steps"],
            training.get("epochs"),
            output,
        )
    dist.barrier()
    trainer = ZeroNTPTrainer(
        engine, loader, config=config, manifest=manifest, val_loader=val_loader,
        auxiliary_loaders=auxiliary_loaders,
        generative_val_loader=generative_val_loader,
    )
    if resume_from:
        trainer.resume(resume_from)
        if rank == 0:
            logger.info("Resumed update %d from %s", trainer.step, resume_from)
        if trainer.step == training["steps"] and (output / "complete.json").exists():
            if rank == 0:
                if not (output / "model.safetensors").exists():
                    _export_model(output, trainer.step)
                logger.info("Run already complete: %s", output)
            dist.barrier()
            return
    wandb_run = None
    exit_code = 1
    try:
        tracking = [None]
        if rank == 0:
            wandb_run = _start_wandb(config, output, previous_wandb)
            trainer.wandb_run = wandb_run
            if wandb_run is not None:
                tracking[0] = dict(
                    id=wandb_run.id, project=wandb_run.project, entity=wandb_run.entity
                )
        dist.broadcast_object_list(tracking, src=0)
        manifest["wandb"] = tracking[0]
        if rank == 0:
            _write_json(existing, manifest)
        trainer.train()
        dist.barrier()
        if rank == 0:
            _export_model(output, trainer.step)
        dist.barrier()
        exit_code = 0
    finally:
        if wandb_run is not None:
            wandb_run.finish(exit_code=exit_code)
