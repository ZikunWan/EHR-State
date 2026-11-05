from __future__ import annotations

import json
import math
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from ehr_state.models.objectives import ranking_kl_loss
from ehr_state.utils.checkpoint import resolved_model_config
from ehr_state.utils.token_budget import BatchPlan


@dataclass(frozen=True)
class ObjectiveSchedule:
    """Loss weights and warmups for the validated EHR-State objective mixture."""

    ntp: float = 1.0
    value_ranking: float = 0.1
    mts: float = 0.2
    value_unit: float = 0.01
    generative: float = 0.0
    ntp_only_steps: int = 1_000
    value_ranking_warmup_steps: int = 2_166
    value_unit_warmup_steps: int = 2_166
    generative_warmup_steps: int = 1_000

    def __post_init__(self) -> None:
        weights = (self.ntp, self.value_ranking, self.mts, self.value_unit, self.generative)
        warmups = (
            self.ntp_only_steps,
            self.value_ranking_warmup_steps,
            self.value_unit_warmup_steps,
            self.generative_warmup_steps,
        )
        if self.ntp <= 0 or any(weight < 0 for weight in weights):
            raise ValueError("NTP weight must be positive and auxiliary weights non-negative")
        if any(steps < 0 for steps in warmups):
            raise ValueError("objective warmup steps must be non-negative")

    def weights(self, step: int) -> dict[str, float]:
        if step <= self.ntp_only_steps:
            return {"ntp": self.ntp}
        auxiliary_step = step - self.ntp_only_steps

        def warmed(weight: float, steps: int) -> float:
            if not steps:
                return weight
            return weight * min(1.0, auxiliary_step / steps)

        return {
            "ntp": self.ntp,
            "value_ranking": warmed(self.value_ranking, self.value_ranking_warmup_steps),
            "mts": self.mts,
            "value_unit": warmed(self.value_unit, self.value_unit_warmup_steps),
            "generative": warmed(self.generative, self.generative_warmup_steps),
        }


def auxiliary_gradient_scale(
    ntp_norm: float,
    auxiliary_norm: float,
    ratio_cap: float,
) -> float:
    if min(ntp_norm, auxiliary_norm, ratio_cap) < 0:
        raise ValueError("gradient norms and ratio_cap must be non-negative")
    if ratio_cap == 0 or auxiliary_norm == 0:
        return 1.0
    return min(1.0, ratio_cap * ntp_norm / auxiliary_norm)


def _gradient_norm(loss: torch.Tensor, parameters: list[torch.nn.Parameter]) -> float:
    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    squared = sum(
        gradient.detach().float().square().sum() for gradient in gradients if gradient is not None
    )
    if not isinstance(squared, torch.Tensor):
        return 0.0
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(squared)
    return float(squared.sqrt())


def _move(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


class CyclingLoader:
    def __init__(self, loader: Iterable) -> None:
        self.loader = loader
        self.iterator = None
        self.consumed_batches = 0
        self.cycle = not getattr(loader.dataset, "finite", False)
        self.initial_generator_state = None

    @property
    def exhausted(self) -> bool:
        return not self.cycle and self.consumed_batches >= len(self.loader)

    def next(self):
        if self.exhausted:
            raise StopIteration

        if self.iterator is None:
            generator = getattr(self.loader, "generator", None)
            if generator is not None:
                self.initial_generator_state = generator.get_state().tolist()
            self.iterator = iter(self.loader)
        try:
            batch = next(self.iterator)
        except StopIteration:
            if not self.cycle:
                raise
            sampler = getattr(self.loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                epoch = int(getattr(sampler, "epoch", 0)) + 1
                sampler.set_epoch(epoch)
            dataset = getattr(self.loader, "dataset", None)
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(int(getattr(dataset, "epoch", 0)) + 1)
            self.iterator = iter(self.loader)
            self.consumed_batches = 0
            batch = next(self.iterator)
        self.consumed_batches += 1
        return batch

    def state_dict(self) -> dict:
        return dict(
            consumed_batches=self.consumed_batches,
            cycle=self.cycle,
            initial_generator_state=self.initial_generator_state,
            epoch=int(getattr(self.loader.dataset, "epoch", 0)),
            sampler_epoch=int(getattr(self.loader.sampler, "epoch", 0)),
        )

    def load_state_dict(self, state: dict) -> None:
        if state.get("cycle", self.cycle) != self.cycle:
            raise ValueError("Loader cycling policy changed on resume")
        if not self.cycle and not 0 <= int(state["consumed_batches"]) <= len(self.loader):
            raise ValueError("Invalid finite loader cursor")
        self.initial_generator_state = state.get("initial_generator_state")
        generator = getattr(self.loader, "generator", None)
        if generator is not None and self.initial_generator_state is not None:
            generator.set_state(torch.tensor(self.initial_generator_state, dtype=torch.uint8))
        if hasattr(self.loader.dataset, "set_epoch"):
            self.loader.dataset.set_epoch(state["epoch"])
        if hasattr(self.loader.sampler, "set_epoch"):
            self.loader.sampler.set_epoch(state["sampler_epoch"])
        self.iterator = iter(self.loader)
        self.consumed_batches = int(state["consumed_batches"])
        for _ in range(self.consumed_batches):
            next(self.iterator)


class JointTrainer:
    """Small joint-objective trainer with observable, resumable checkpoints."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loaders: Mapping[str, Iterable],
        optimizer: torch.optim.Optimizer,
        *,
        device: torch.device,
        output_dir: str | Path,
        schedule: ObjectiveSchedule,
        learning_rate_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        steps: int = 13_000,
        max_grad_norm: float = 0.0,
        auxiliary_gradient_ratio_cap: float = 0.5,
        balance_every: int = 20,
        checkpoint_every: int = 500,
        log_every: int = 20,
        data_identity: dict[str, str] | None = None,
        precision: str = "bf16",
        deepspeed: bool = False,
        activation_checkpointing: bool | str = False,
        ranking_microbatch_samples: int = 0,
    ) -> None:
        missing = {"ntp"} - train_loaders.keys()
        if missing:
            raise ValueError("Joint training requires an NTP loader")
        if steps < 1 or balance_every < 1:
            raise ValueError("steps and balance_every must be positive")
        self.model = model
        self.loaders = {name: CyclingLoader(loader) for name, loader in train_loaders.items()}
        self.optimizer = optimizer
        self.device = device
        self.output_dir = Path(output_dir)
        self.schedule = schedule
        self.learning_rate_scheduler = learning_rate_scheduler
        self.steps = int(steps)
        self.max_grad_norm = float(max_grad_norm)
        self.ratio_cap = float(auxiliary_gradient_ratio_cap)
        if deepspeed and self.ratio_cap:
            raise ValueError(
                "DeepSpeed joint training requires auxiliary_gradient_ratio_cap: 0"
            )
        self.balance_every = int(balance_every)
        self.checkpoint_every = int(checkpoint_every)
        self.log_every = int(log_every)
        self.gradient_scales = {name: 1.0 for name in train_loaders}
        self._balanced_objectives: set[str] = set()
        self.start_step = 0
        self.data_identity = data_identity
        self.precision = precision
        self.deepspeed = bool(deepspeed)
        self.activation_checkpointing = activation_checkpointing
        self.ranking_microbatch_samples = int(ranking_microbatch_samples)
        if self.ranking_microbatch_samples < 0:
            raise ValueError("ranking_microbatch_samples must be non-negative")

    @property
    def raw_model(self) -> torch.nn.Module:
        if isinstance(self.model, DistributedDataParallel) or self.deepspeed:
            return self.model.module
        return self.model

    @property
    def is_main_process(self) -> bool:
        return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0

    def _probe_parameters(self) -> list[torch.nn.Parameter]:
        embedding = self.raw_model.encoder.embedding
        candidates = [
            *embedding.item_proj.parameters(),
            *embedding.unit_proj.parameters(),
            *embedding.numeric_proj.parameters(),
        ]
        return [parameter for parameter in candidates if parameter.requires_grad]

    def _append_log(self, record: dict) -> None:
        if not self.is_main_process:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "train_losses.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def save_checkpoint(self, step: int) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "step": step,
            "data_identity": self.data_identity,
            "schedule": asdict(self.schedule),
            "gradient_scales": self.gradient_scales,
            "balanced_objectives": sorted(self._balanced_objectives),
            "finite_loader_cursors": {
                name: loader.state_dict()
                for name, loader in self.loaders.items() if not loader.cycle
            },
        }
        ntp_sampler = self.loaders["ntp"].loader.batch_sampler
        if hasattr(ntp_sampler, "state_dict"):
            state["sampler"] = ntp_sampler.state_dict()
        if self.deepspeed:
            parent = self.output_dir / "checkpoints"
            tag = f"step_{step:09d}"
            self.model.save_checkpoint(
                str(parent), tag=tag, client_state=state, save_latest=False
            )
            torch.distributed.barrier()
            if self.is_main_process:
                with (parent / tag / "complete.json").open("w", encoding="utf-8") as handle:
                    json.dump(state, handle, indent=2)
                with (parent / "latest.json").open("w", encoding="utf-8") as handle:
                    json.dump({"checkpoint": tag, "step": step}, handle, indent=2)
                for checkpoint in parent.glob("step_*"):
                    if checkpoint.is_dir() and checkpoint.name != tag:
                        shutil.rmtree(checkpoint)
            torch.distributed.barrier()
            return
        if not self.is_main_process:
            return
        target = self.output_dir / "checkpoint_latest.pt"
        torch.save(
            {
                **state,
                "model": self.raw_model.state_dict(),
                "model_config": self.raw_model.config.to_dict(),
                "pretraining_config": self.raw_model.pretraining_config,
                "optimizer": self.optimizer.state_dict(),
                "learning_rate_scheduler": (
                    None
                    if self.learning_rate_scheduler is None
                    else self.learning_rate_scheduler.state_dict()
                ),
            },
            target,
        )

    def resume(self, checkpoint: str | Path) -> int:
        checkpoint = Path(checkpoint)
        if self.deepspeed:
            model_config = resolved_model_config(checkpoint)
            if model_config.get("position_encoding") != self.raw_model.config.position_encoding:
                raise ValueError("Resume checkpoint must declare the active encoder position encoding")
            loaded, payload = self.model.load_checkpoint(
                str(checkpoint.parent), tag=checkpoint.name
            )
            if loaded is None:
                raise ValueError(f"Could not load DeepSpeed checkpoint: {checkpoint}")
        else:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model_config = payload.get("model_config", {})
            if model_config.get("position_encoding") != self.raw_model.config.position_encoding:
                raise ValueError("Resume checkpoint must declare the active encoder position encoding")
        if payload.get("data_identity") != self.data_identity:
            raise ValueError("Checkpoint data identity differs from the active training cache")
        if not self.deepspeed:
            self.raw_model.load_state_dict(payload["model"])
            self.optimizer.load_state_dict(payload["optimizer"])
            scheduler_state = payload.get("learning_rate_scheduler")
            if self.learning_rate_scheduler is not None and scheduler_state is not None:
                self.learning_rate_scheduler.load_state_dict(scheduler_state)
        self.gradient_scales.update(payload.get("gradient_scales", {}))
        self._balanced_objectives.update(payload.get("balanced_objectives", []))
        ntp_sampler = self.loaders["ntp"].loader.batch_sampler
        if "sampler" in payload and hasattr(ntp_sampler, "load_state_dict"):
            ntp_sampler.load_state_dict(payload["sampler"])
        for name, state in payload.get("finite_loader_cursors", {}).items():
            self.loaders[name].load_state_dict(state)
        self.start_step = int(payload["step"])
        return self.start_step

    def available_weights(self, weights: dict[str, float]) -> dict[str, float]:
        return {name: weight for name, weight in weights.items()
                if weight != 0 and name in self.loaders and not self.loaders[name].exhausted}

    def _objective_outputs(
        self, weights: dict[str, float]
    ) -> tuple[dict[str, dict[str, torch.Tensor]], BatchPlan | None]:
        outputs = {}
        ntp_plan = None
        for objective, weight in self.available_weights(weights).items():
            batch = _move(self.loaders[objective].next(), self.device)
            raw_plan = batch.pop("batch_plan", None)
            if objective == "ntp" and raw_plan is not None:
                ntp_plan = BatchPlan(*raw_plan.tolist())
                if ntp_plan.micros != 1:
                    raise ValueError("Joint pretraining requires one NTP micro-batch per update")
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"
            ):
                outputs[objective] = self.model(objective, batch)
            if objective == "ntp" and ntp_plan is not None:
                world_size = (
                    torch.distributed.get_world_size()
                    if torch.distributed.is_initialized()
                    else 1
                )
                outputs[objective]["loss"] = (
                    outputs[objective]["loss_sum"] * world_size / ntp_plan.global_targets
                )
        return outputs, ntp_plan

    def _ranking_microbatches(self, batch: dict):
        lengths = batch["sequence_lengths"]
        count = len(lengths)
        width = self.ranking_microbatch_samples
        if count != int(batch["group_count"]) * 32:
            raise ValueError("VR microbatches require a fixed group of 32 patients")
        offsets = batch["cu_seqlens"]
        for start in range(0, count, width):
            stop = min(start + width, count)
            left, right = int(offsets[start]), int(offsets[stop])
            part_lengths = lengths[start:stop]
            part = {
                key: value[:, left:right]
                for key, value in batch.items()
                if isinstance(value, torch.Tensor)
                and value.ndim == 2
                and value.shape[0] == 1
                and value.shape[1] == int(offsets[-1])
            }
            part["sequence_lengths"] = part_lengths
            part["cu_seqlens"] = torch.cat((
                offsets.new_zeros(1),
                part_lengths.cumsum(0).to(torch.int32),
            ))
            part["packed_max_seqlen"] = part_lengths.max().to(torch.int32)
            part["packed_query_positions"] = part_lengths.cumsum(0).sub(1)
            yield start, stop, part

    def _deepspeed_ranking_step(
        self, batch: dict, weight: float, *, last_objective: bool
    ) -> tuple[float, float]:
        chunks = list(self._ranking_microbatches(batch))
        self.model.set_gradient_accumulation_boundary(False)
        with torch.no_grad():
            parts = []
            for _, _, part in chunks:
                with torch.autocast(
                    self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"
                ):
                    parts.append(self.model("value_ranking_features", part)["features"])
        features = torch.cat(parts).detach().requires_grad_(True)
        head = self.raw_model.value_ranking
        loss = ranking_kl_loss(
            features.view(int(batch["group_count"]), 32, -1),
            batch["bin_labels"].view(int(batch["group_count"]), 32),
            student_temperature=head.student_temperature,
            target_temperature=head.target_temperature,
        )
        finite = torch.isfinite(loss).to(torch.int32)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError("Nonfinite VR loss on at least one rank")
        feature_grad = torch.autograd.grad(loss, features)[0].detach()
        loss_value = float(loss.detach())
        scale = weight * self.gradient_scales.get("value_ranking", 1.0)
        del parts, features, loss
        for index, (start, stop, part) in enumerate(chunks):
            self.model.set_gradient_accumulation_boundary(
                last_objective and index == len(chunks) - 1
            )
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"
            ):
                current = self.model("value_ranking_features", part)["features"]
                proxy = (current * feature_grad[start:stop]).sum() * scale
            self.model.backward(proxy)
            del current, proxy
        return loss_value, loss_value * scale

    def _deepspeed_objective_step(
        self, weights: dict[str, float]
    ) -> tuple[dict[str, float], dict[str, float], float, BatchPlan | None]:
        names = list(self.available_weights(weights))
        objective_losses: dict[str, float] = {}
        active_weights = {name: weights[name] for name in names}
        total_loss = 0.0
        ntp_plan = None
        for index, objective in enumerate(names):
            batch = _move(self.loaders[objective].next(), self.device)
            raw_plan = batch.pop("batch_plan", None)
            if objective == "ntp" and raw_plan is not None:
                ntp_plan = BatchPlan(*raw_plan.tolist())
                if ntp_plan.micros != 1:
                    raise ValueError("Joint pretraining requires one NTP micro-batch per update")
            self.model.set_gradient_accumulation_boundary(index == len(names) - 1)
            self.raw_model.encoder.activation_checkpointing = (
                self.activation_checkpointing is True
                or self.activation_checkpointing == "auxiliary" and objective != "ntp"
            )
            if objective == "value_ranking" and self.ranking_microbatch_samples:
                raw_loss, weighted_loss = self._deepspeed_ranking_step(
                    batch, active_weights[objective], last_objective=index == len(names) - 1
                )
                objective_losses[objective] = raw_loss
                total_loss += weighted_loss
                continue
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"
            ):
                output = self.model(objective, batch)
            finite = torch.isfinite(output["loss"]).to(torch.int32)
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f"Nonfinite {objective} loss on at least one rank")
            if objective == "ntp" and ntp_plan is not None:
                world_size = torch.distributed.get_world_size()
                output["loss"] = output["loss_sum"] * world_size / ntp_plan.global_targets
            objective_loss = output["loss"]
            weighted_loss = (
                objective_loss
                * active_weights[objective]
                * self.gradient_scales.get(objective, 1.0)
            )
            self.model.backward(weighted_loss)
            objective_losses[objective] = float(objective_loss.detach())
            total_loss += float(weighted_loss.detach())
            del batch, output, objective_loss, weighted_loss
        self.model.step()
        return objective_losses, active_weights, total_loss, ntp_plan

    def train(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model.train()
        probes = self._probe_parameters()
        last_saved = self.start_step
        progress = tqdm(
            range(self.start_step + 1, self.steps + 1),
            desc="Joint pretraining",
            initial=self.start_step,
            total=self.steps,
            unit="step",
            dynamic_ncols=True,
            disable=not self.is_main_process,
        )
        for step in progress:
            weights = self.schedule.weights(step)
            if self.deepspeed:
                objective_losses, active_weights, loss_value, ntp_plan = (
                    self._deepspeed_objective_step(weights)
                )
                gradient_norms: dict[str, float] = {}
            else:
                outputs, ntp_plan = self._objective_outputs(weights)
                active_weights = {name: weights[name] for name in outputs}
                unbalanced = set(outputs) - {"ntp"} - self._balanced_objectives
                rebalance = self.ratio_cap > 0 and (
                    bool(unbalanced) or step % self.balance_every == 0
                )
                gradient_norms = {}
                if rebalance:
                    for name, output in outputs.items():
                        gradient_norms[name] = _gradient_norm(
                            output["loss"] * active_weights[name], probes
                        )
                    ntp_norm = gradient_norms.get("ntp", 0.0)
                    for name, norm in gradient_norms.items():
                        if name != "ntp":
                            self.gradient_scales[name] = auxiliary_gradient_scale(
                                ntp_norm, norm, self.ratio_cap
                            )
                            self._balanced_objectives.add(name)

                weighted_losses = {
                    name: output["loss"]
                    * active_weights[name]
                    * self.gradient_scales.get(name, 1.0)
                    for name, output in outputs.items()
                }
                loss = sum(weighted_losses.values())
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                if self.learning_rate_scheduler is not None:
                    self.learning_rate_scheduler.step()
                objective_losses = {
                    name: float(output["loss"].detach()) for name, output in outputs.items()
                }
                loss_value = float(loss.detach())
            if ntp_plan is not None:
                self.loaders["ntp"].loader.batch_sampler.commit(ntp_plan)

            if step == 1 or step % self.log_every == 0:
                record = {
                    "step": step,
                    "loss": loss_value,
                    "objective_losses": objective_losses,
                    "objective_weights": active_weights,
                    "gradient_scales": dict(self.gradient_scales),
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                    "weighted_gradient_norms": gradient_norms,
                }
                self._append_log(record)
                if self.is_main_process:
                    progress.set_postfix(
                        loss=f"{record['loss']:.4f}",
                        lr=f"{record['learning_rate']:.2e}",
                    )
            if step % self.checkpoint_every == 0:
                self.save_checkpoint(step)
                last_saved = step
        if last_saved != self.steps:
            self.save_checkpoint(self.steps)


def cosine_learning_rate(
    step: int,
    total_steps: int,
    base_learning_rate: float,
    *,
    warmup_steps: int = 0,
    minimum_learning_rate: float = 0.0,
    start_step: int = 0,
    initial_learning_rate: float = 0.0,
) -> float:
    step = max(0, step - start_step)
    total_steps -= start_step
    if warmup_steps and step <= warmup_steps:
        return initial_learning_rate + (base_learning_rate - initial_learning_rate) * step / warmup_steps
    denominator = max(1, total_steps - warmup_steps)
    progress = min(max((step - warmup_steps) / denominator, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return minimum_learning_rate + (base_learning_rate - minimum_learning_rate) * cosine


__all__ = [
    "JointTrainer",
    "ObjectiveSchedule",
    "auxiliary_gradient_scale",
    "cosine_learning_rate",
]
