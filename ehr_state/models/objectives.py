from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TASK_CLASSIFICATION = 0


def ranking_kl_loss(
    features: torch.Tensor,
    bin_labels: torch.Tensor,
    *,
    student_temperature: float = 0.1,
    target_temperature: float = 1.0,
) -> torch.Tensor:
    """Align embedding distances with ordinal-bin distances using KL(target || model)."""
    if features.ndim != 3 or features.size(1) != 32:
        raise ValueError("features must have shape [groups, 32, dim]")
    if student_temperature <= 0 or target_temperature <= 0:
        raise ValueError("ranking temperatures must be positive")
    features = features.float()
    labels = bin_labels.float()
    diagonal = torch.eye(32, dtype=torch.bool, device=features.device)[None]
    student_logits = -torch.cdist(features, features) / student_temperature
    target_logits = -(labels[:, :, None] - labels[:, None, :]).abs() / target_temperature
    student_log_prob = F.log_softmax(student_logits.masked_fill(diagonal, -torch.inf), dim=-1)
    target_log_prob = F.log_softmax(target_logits.masked_fill(diagonal, -torch.inf), dim=-1)
    target_prob = target_log_prob.exp()
    terms = target_prob * (target_log_prob - student_log_prob)
    return terms.masked_fill(diagonal, 0.0).sum(dim=-1).mean()


class ValueRankingHead(nn.Module):
    """Project measurement-specification states and apply the VR objective."""

    def __init__(
        self,
        hidden_dim: int,
        output_dim: int = 256,
        *,
        student_temperature: float = 0.1,
        target_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_dim, output_dim)
        self.student_temperature = float(student_temperature)
        self.target_temperature = float(target_temperature)

    def forward(
        self,
        states: torch.Tensor,
        bin_labels: torch.Tensor,
        *,
        group_count: int,
    ) -> dict[str, torch.Tensor]:
        features = F.normalize(self.projection(states).float(), dim=-1)
        features = features.view(group_count, 32, -1)
        labels = bin_labels.view(group_count, 32)
        loss = ranking_kl_loss(
            features,
            labels,
            student_temperature=self.student_temperature,
            target_temperature=self.target_temperature,
        )
        return {"loss": loss, "features": features, "labels": labels}


def value_unit_soft_kl_loss(
    features: torch.Tensor,
    reference_values: torch.Tensor,
    family_ids: torch.Tensor,
    *,
    embedding_temperature: float = 0.1,
    target_temperature: float = 1.0,
    cross_family_penalty: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match unit-conditioned value similarity to reference-scale distances."""
    if embedding_temperature <= 0 or target_temperature <= 0:
        raise ValueError("value-unit temperatures must be positive")
    identity = torch.eye(len(features), dtype=torch.bool, device=features.device)
    model_logits = features.float() @ features.float().T / embedding_temperature
    log_reference = reference_values.float().clamp_min(torch.finfo(torch.float32).tiny).log()
    target_distance = (log_reference[:, None] - log_reference[None, :]).abs()
    different_family = family_ids[:, None].ne(family_ids[None, :])
    target_distance = target_distance + different_family.float() * cross_family_penalty
    target_logits = -target_distance / target_temperature
    model_log_prob = F.log_softmax(model_logits.masked_fill(identity, -torch.inf), dim=-1)
    target_log_prob = F.log_softmax(target_logits.masked_fill(identity, -torch.inf), dim=-1)
    target_prob = target_log_prob.exp()
    terms = target_prob * (target_log_prob - model_log_prob)
    return terms.masked_fill(identity, 0.0).sum(dim=-1).mean(), target_prob


class ValueUnitHead(nn.Module):
    """Unit-conditioned numeric representation used by the VU auxiliary objective."""

    def __init__(
        self,
        model_dim: int,
        output_dim: int = 256,
        *,
        embedding_temperature: float = 0.1,
        target_temperature: float = 1.0,
        cross_family_penalty: float = 20.0,
    ) -> None:
        super().__init__()
        self.value_adapter = (
            nn.Identity() if model_dim == output_dim else nn.Linear(model_dim, output_dim)
        )
        self.unit_adapter = (
            nn.Identity() if model_dim == output_dim else nn.Linear(model_dim, output_dim)
        )
        self.conditioner = nn.Linear(output_dim, output_dim * 2)
        self.embedding_temperature = float(embedding_temperature)
        self.target_temperature = float(target_temperature)
        self.cross_family_penalty = float(cross_family_penalty)

    def forward(
        self,
        value_states: torch.Tensor,
        unit_states: torch.Tensor,
        reference_values: torch.Tensor,
        family_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        value = self.value_adapter(value_states)
        unit = self.unit_adapter(unit_states)
        gamma, beta = self.conditioner(unit).chunk(2, dim=-1)
        features = F.normalize(((1.0 + gamma) * value + beta).float(), dim=-1)
        loss, target_distribution = value_unit_soft_kl_loss(
            features,
            reference_values,
            family_ids,
            embedding_temperature=self.embedding_temperature,
            target_temperature=self.target_temperature,
            cross_family_penalty=self.cross_family_penalty,
        )
        return {
            "loss": loss,
            "features": features,
            "target_distribution": target_distribution,
        }


__all__ = [
    "TASK_CLASSIFICATION",
    "ValueRankingHead",
    "ValueUnitHead",
    "ranking_kl_loss",
    "value_unit_soft_kl_loss",
]
