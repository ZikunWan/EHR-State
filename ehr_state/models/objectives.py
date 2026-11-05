from __future__ import annotations

from collections.abc import Sequence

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


class SemanticPredictionHead(nn.Module):
    """Classify patient states using a shared bank of semantic prototypes."""

    def __init__(
        self,
        hidden_dim: int,
        task_prototypes: torch.Tensor,
        prototype_mask: torch.Tensor,
        task_types: Sequence[int],
        *,
        task_output_counts: Sequence[int] | None = None,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        if task_prototypes.ndim != 3:
            raise ValueError("task_prototypes must have shape [tasks, labels, semantic_dim]")
        if prototype_mask.shape != task_prototypes.shape[:2]:
            raise ValueError("prototype_mask must match the first two prototype dimensions")
        if len(task_types) != task_prototypes.size(0):
            raise ValueError("task_types must contain one entry per task")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        semantic_dim = task_prototypes.size(-1)
        self.state_projection = nn.Linear(hidden_dim, semantic_dim)
        self.register_buffer("task_prototypes", task_prototypes.float())
        self.register_buffer("prototype_mask", prototype_mask.bool())
        self.register_buffer("task_types", torch.as_tensor(task_types, dtype=torch.long))
        if task_output_counts is None:
            task_output_counts = [int(mask.sum()) for mask in prototype_mask]
        if len(task_output_counts) != len(task_types) or any(
            int(count) < 1 for count in task_output_counts
        ):
            raise ValueError("task_output_counts must contain a positive count per task")
        self.register_buffer(
            "task_output_counts", torch.as_tensor(task_output_counts, dtype=torch.long)
        )
        self.temperature = float(temperature)

    def _scores(self, states: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
        prototypes = F.normalize(prototypes.float(), dim=-1)
        return torch.einsum("bd,bkd->bk", states, prototypes) / self.temperature

    def forward(
        self,
        patient_states: torch.Tensor,
        task_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        task_ids = task_ids.long()
        projected = self.state_projection(patient_states.to(self.state_projection.weight.dtype))
        states = F.normalize(projected.float(), dim=-1)
        sample_losses = states[:, 0] * 0.0
        task_logits: dict[int, torch.Tensor] = {}
        for task_id in task_ids.unique().tolist():
            rows = task_ids.eq(task_id)
            if int(self.task_types[task_id]) != TASK_CLASSIFICATION:
                raise ValueError(f"Task {task_id} is not an active classification task")
            output_count = int(self.task_output_counts[task_id])
            prototypes = self.task_prototypes[task_id, :output_count][None].expand(
                int(rows.sum()), -1, -1
            )
            logits = self._scores(states[rows], prototypes)
            if output_count == 1:
                sample_losses[rows] = F.binary_cross_entropy_with_logits(
                    logits[:, 0].float(), labels[rows].float(), reduction="none"
                )
            else:
                sample_losses[rows] = F.cross_entropy(
                    logits.float(), labels[rows].long(), reduction="none"
                )
            task_logits[int(task_id)] = logits
        return sample_losses.mean(), sample_losses.detach(), task_logits


__all__ = [
    "SemanticPredictionHead",
    "TASK_CLASSIFICATION",
    "ValueRankingHead",
    "ValueUnitHead",
    "ranking_kl_loss",
    "value_unit_soft_kl_loss",
]
