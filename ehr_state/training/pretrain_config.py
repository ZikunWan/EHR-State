"""Pretraining runtime configuration and checkpoint compatibility contracts."""

from __future__ import annotations

import math
from copy import deepcopy

TRAINING_DEFAULTS = {
    "backend": "deepspeed",
    "precision": "bf16",
    "activation_checkpointing": False,
    "batch_sampler": "packed",
    "batch_size": 4,
    "gradient_accumulation_steps": 1,
    "learning_rate_schedule_unit": "steps",
    "learning_rate_warmup_fraction": 0.02,
    "learning_rate_decay_fraction": 0.20,
    "max_tokens_per_gpu": 8192,
    "max_samples_per_gpu": 32,
    "global_targets_per_step": None,
    "shuffle_block_size": 4096,
    "epochs": 1,
    "learning_rate": 1e-4,
    "weight_decay": 0.01,
    "learning_rate_schedule": "constant",
    "learning_rate_warmup_steps": 0,
    "learning_rate_schedule_start_step": 0,
    "learning_rate_warmup_start": 0.0,
    "minimum_learning_rate": 0.0,
    "max_grad_norm": 1.0,
    "checkpoint_every": 500,
    "keep_all_checkpoints": False,
    "log_every": 20,
    "workers": 4,
    "seed": 42,
    "deepspeed": {"zero_optimization": {"stage": 2}},
}


def resolve_runtime_config(config: dict) -> dict:
    """Resolve defaults once; user YAML is the only experiment-specific source."""
    training = {**deepcopy(TRAINING_DEFAULTS), **deepcopy(config.get("training", {}))}
    if training["backend"] not in {"deepspeed", "torch"}:
        raise ValueError("training.backend must be deepspeed or torch")
    if training["precision"] not in {"bf16", "fp32"}:
        raise ValueError("training.precision must be bf16 or fp32")
    if not isinstance(training["keep_all_checkpoints"], bool):
        raise ValueError("training.keep_all_checkpoints must be boolean")
    if training["activation_checkpointing"] not in {False, True, "auxiliary"}:
        raise ValueError(
            "training.activation_checkpointing must be false, true, or 'auxiliary'"
        )
    epochs = training["epochs"]
    pretraining = {"ntp_mode": "causal_window", **config.get("pretraining", {})}
    time_weight = pretraining.get("ntp_time_loss_weight", 0.0)
    time_scale = pretraining.get("ntp_time_scale_days", 1.0 / 1440.0)
    for name, value in (("ntp_time_loss_weight", time_weight), ("ntp_time_scale_days", time_scale)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"pretraining.{name} must be a finite number")
    if time_weight < 0 or time_scale <= 0:
        raise ValueError("Time-loss weight must be nonnegative and time scale positive")
    ntp_mode = pretraining["ntp_mode"]
    if ntp_mode not in {"masked_timepoint", "causal_window"}:
        raise ValueError("pretraining.ntp_mode must be masked_timepoint or causal_window")
    if time_weight and ntp_mode != "causal_window":
        raise ValueError("Time prediction requires causal_window NTP without future-time input")
    if training["batch_sampler"] not in {"token_budget", "fixed", "packed"}:
        raise ValueError("training.batch_sampler must be token_budget, fixed, or packed")
    if training["batch_sampler"] in {"fixed", "packed"} and ntp_mode != "causal_window":
        raise ValueError("Fixed and packed batches require causal_window NTP")
    if training["learning_rate_schedule_unit"] not in {"steps", "targets"}:
        raise ValueError("learning_rate_schedule_unit must be steps or targets")
    if training["learning_rate_schedule_unit"] == "targets" and ntp_mode != "causal_window":
        raise ValueError("Target-progress scheduling requires causal-window NTP")
    if not 0 <= training["learning_rate_warmup_fraction"] < 1:
        raise ValueError("learning_rate_warmup_fraction must be in [0, 1)")
    if not isinstance(epochs, (int, float)) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("training.epochs must be positive")
    if "steps" in training:
        raise ValueError("training.steps has been removed; set training.epochs instead")
    max_steps = training.get("max_steps")
    if max_steps is not None and (
        not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1
    ):
        raise ValueError("training.max_steps must be a positive integer")
    for key in (
        "max_tokens_per_gpu",
        "max_samples_per_gpu",
        "batch_size",
        "shuffle_block_size",
        "checkpoint_every",
        "log_every",
        "gradient_accumulation_steps",
    ):
        value = training[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    targets = training["global_targets_per_step"]
    if ntp_mode == "causal_window":
        if targets is not None:
            raise ValueError("Causal window batches require global_targets_per_step: null")
    elif not isinstance(targets, int) or isinstance(targets, bool) or targets < 1:
        raise ValueError("global_targets_per_step must be a positive integer")
    for key in ("workers", "seed", "learning_rate_warmup_steps", "learning_rate_schedule_start_step"):
        value = training[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"training.{key} must be a nonnegative integer")
    if training["learning_rate"] <= 0 or training["weight_decay"] < 0:
        raise ValueError("learning_rate must be positive and weight_decay nonnegative")
    if not 0 <= training["learning_rate_warmup_start"] <= training["learning_rate"]:
        raise ValueError("learning_rate_warmup_start must be between zero and the peak learning rate")
    if training["learning_rate_schedule"] not in {"constant", "cosine", "linear", "warmup_constant_decay"}:
        raise ValueError("Unsupported learning_rate_schedule")
    if training["learning_rate_schedule"] == "warmup_constant_decay":
        decay = training["learning_rate_decay_fraction"]
        if not isinstance(decay, (float, int)) or isinstance(decay, bool) or not 0 < decay <= 1:
            raise ValueError("learning_rate_decay_fraction must be in (0, 1]")
        if training["learning_rate_warmup_fraction"] + decay > 1:
            raise ValueError("Warmup and decay fractions must sum to at most one")
        if training["learning_rate_schedule_unit"] != "targets" or training["backend"] != "deepspeed":
            raise ValueError("warmup_constant_decay requires DeepSpeed target-progress scheduling")
        if not 0 <= training["minimum_learning_rate"] <= training["learning_rate"]:
            raise ValueError("Minimum learning rate must lie between zero and peak")
    if ntp_mode != "causal_window" and training["gradient_accumulation_steps"] != 1:
        raise ValueError("Explicit accumulation is only supported for causal-window NTP")
    if "zero_stage" in training:
        raise ValueError("Use training.deepspeed.zero_optimization.stage, not zero_stage")
    if training["backend"] == "deepspeed":
        deepspeed_config(training, world_size=1)
    validation = {
        "enabled": True,
        "every_steps": 1000,
        "max_targets": 4096,
        "max_windows": 128,
        "seed": 42,
        **config.get("validation", {}),
    }
    if not isinstance(validation["enabled"], bool):
        raise ValueError("validation.enabled must be a boolean")
    for key in ("every_steps", "max_targets", "max_windows"):
        value = validation[key]
        if key in {"max_targets", "max_windows"} and value is None:
            continue
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"validation.{key} must be a positive integer")
    return {**config, "pretraining": pretraining, "training": training, "validation": validation}


def deepspeed_config(training: dict, world_size: int) -> dict:
    """Forward native engine options from YAML; derive only sampler/AMP-owned fields.

    Nominal batch fields are engine bookkeeping, not effective batch statistics.
    The sampler owns accumulation boundaries and real target counts. Precision
    and clipping have one source in training, so conflicting native fields fail.
    """
    config = deepcopy(training["deepspeed"])
    owned = {
        "train_micro_batch_size_per_gpu",
        "gradient_accumulation_steps",
        "train_batch_size",
        "torch_autocast",
        "bf16",
        "fp16",
        "gradient_clipping",
        "optimizer",
        "scheduler",
    }
    conflicts = owned.intersection(config)
    if conflicts:
        raise ValueError(f"DeepSpeed fields managed by training/sampler: {sorted(conflicts)}")
    zero = {"stage": 2, **config.get("zero_optimization", {})}
    if zero["stage"] not in {2, 3}:
        raise ValueError("The token-budget runtime supports ZeRO stage 2 or 3")
    config.update(
        zero_optimization=zero,
        train_micro_batch_size_per_gpu=1,
        gradient_accumulation_steps=1,
        train_batch_size=world_size,
        torch_autocast={"enabled": training["precision"] == "bf16", "dtype": "bfloat16"},
        gradient_clipping=training["max_grad_norm"],
    )
    return config


def resume_signature(config: dict, data_identity: dict, world_size: int) -> dict:
    """Check semantic compatibility, not log frequency, output paths, or source hashes.

    Sampler topology/budgets/cursor are checked separately by its load_state_dict.
    Optimizer settings stay fixed on resume because optimizer state is restored.
    Constant-LR runs may extend steps; cosine runs retain their original horizon.
    """
    training = config["training"]
    optimizer_keys = (
        "precision",
        "seed",
        "learning_rate",
        "weight_decay",
        "learning_rate_schedule",
        "learning_rate_warmup_steps",
        "minimum_learning_rate",
        "max_grad_norm",
        "learning_rate_schedule_unit",
        "learning_rate_warmup_fraction",
    )
    optimizer = {key: training[key] for key in optimizer_keys}
    if training.get("spread_finite_auxiliary", False):
        optimizer["spread_finite_auxiliary"] = True
    if training["learning_rate_schedule"] == "cosine":
        optimizer["steps"] = training["steps"]
    elif training["learning_rate_schedule"] == "warmup_constant_decay":
        optimizer.update(epochs=training["epochs"],
                         learning_rate_decay_fraction=training["learning_rate_decay_fraction"])
    return dict(
        model=config.get("model", {}),
        pretraining=config.get("pretraining", {}),
        objectives=config.get("objectives", {}),
        data_identity=data_identity,
        world_size=world_size,
        optimizer=optimizer,
        zero_stage=training["deepspeed"].get("zero_optimization", {}).get("stage", 2),
    )
