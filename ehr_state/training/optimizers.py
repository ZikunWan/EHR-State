"""Explicit AdamW parameter groups shared by EHR training entry points."""

from __future__ import annotations

import math

import torch
from torch import nn


def parameter_role(name: str, parameter: nn.Parameter) -> str:
    """Classify trainable parameters, giving normalization and bias precedence."""
    if parameter.ndim < 2 or name.endswith(".bias"):
        return "norm_bias"
    if name.startswith("encoder.layers."):
        return "encoder_hidden"
    if name.startswith("encoder.embedding."):
        return "input_embedding"
    if name.startswith("patient_readout."):
        return "patient_readout"
    if name.startswith("ntp.event_head."):
        return "event_head"
    if name.startswith("ntp.time_head."):
        return "time_head"
    if name.startswith("value_ranking."):
        return "value_ranking"
    if name.startswith("value_unit."):
        return "value_unit"
    raise ValueError(f"No optimizer parameter role for {name}")


def grouped_adamw(model: nn.Module, config: dict) -> tuple[torch.optim.AdamW, list[dict]]:
    """Require an explicit LR and decay for every populated parameter role."""
    settings = config["optimizer_groups"]
    grouped: dict[str, list[nn.Parameter]] = {}
    names: dict[str, list[str]] = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            role = parameter_role(name, parameter)
            grouped.setdefault(role, []).append(parameter)
            names.setdefault(role, []).append(name)
    groups, report = [], []
    for role, parameters in grouped.items():
        values = settings[role]
        lr, decay = float(values["lr"]), float(values["weight_decay"])
        if not math.isfinite(lr) or lr <= 0 or not math.isfinite(decay) or decay < 0:
            raise ValueError(f"Invalid optimizer_groups.{role} LR or weight_decay")
        groups.append(dict(params=parameters, lr=lr, weight_decay=decay, name=role))
        report.append(
            dict(
                name=role,
                lr=lr,
                weight_decay=decay,
                parameters=sum(p.numel() for p in parameters),
                tensors=names[role],
            )
        )
    optimizer = torch.optim.AdamW(
        groups,
        betas=tuple(config.get("adam_betas", (0.9, 0.999))),
        eps=float(config.get("adam_eps", 1e-8)),
    )
    return optimizer, report
