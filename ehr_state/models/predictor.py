"""Semantic predictor shared by post-training and checkpoint validation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import (
    LABEL_PROJECTIONS,
    SEMANTIC_TEMPERATURE,
    PrecomputedEmbeddingAdapter,
)


def shared_history_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_ids: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Sum the mean target cross-entropy for each history."""
    losses = F.cross_entropy(logits.float(), labels.long(), reduction="none")
    sums = losses.new_zeros(batch_size).scatter_add_(0, sample_ids, losses)
    counts = losses.new_zeros(batch_size).scatter_add_(0, sample_ids, torch.ones_like(losses))
    if (counts == 0).any():
        raise ValueError("Every supervised history requires at least one target")
    return (sums / counts).sum()


class SemanticSFT(PrecomputedEmbeddingAdapter):
    """Classify patient states against the label embeddings for each task."""

    def __init__(
        self,
        config: EHREncoderConfig,
        embeddings: torch.Tensor,
        prototypes: torch.Tensor,
        mask: torch.Tensor,
        *,
        label_projection: str,
    ) -> None:
        if label_projection not in LABEL_PROJECTIONS:
            raise ValueError("An explicit supported label scoring mode is required")
        if getattr(config, "use_state_projection", False):
            raise ValueError(
                "Patient-state downprojection is incompatible with shared label upsampling"
            )
        if getattr(config, "label_projection", label_projection) != label_projection:
            raise ValueError("Checkpoint and requested label projections differ")
        config.label_projection = label_projection
        super().__init__(config, embeddings)
        if prototypes.ndim != 3 or prototypes.shape[-1] != config.text_dim:
            raise ValueError("Task prototypes must retain their frozen BioLORD text dimension")
        if tuple(mask.shape) != tuple(prototypes.shape[:2]):
            raise ValueError("Prototype mask does not match the task/class dimensions")
        self.register_buffer("task_prototypes", prototypes.detach().float())
        self.register_buffer("prototype_mask", mask)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return per-target logits and the sum of the per-history losses."""
        # DeepSpeed controls its outer forward autocast context. Re-enter it
        # here so the FP32 numeric inputs can feed BF16 PLR projection weights.
        with torch.autocast(
            device_type=batch["times"].device.type,
            dtype=torch.bfloat16,
            enabled=batch["times"].is_cuda,
        ):
            return self._forward_supervised(batch)

    def _forward_supervised(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        states = self.pooled(batch)
        rows, tasks = batch["sample_ids"], batch["task_ids"]
        logits = (
            self.label_cosines(states[rows], self.task_prototypes[tasks]) / SEMANTIC_TEMPERATURE
        )
        logits = logits.masked_fill(~self.prototype_mask[tasks], -torch.inf)
        total = shared_history_loss(logits, batch["labels"], rows, len(states))
        return dict(loss_sum=total, logits=logits)


__all__ = ["SemanticSFT", "shared_history_loss"]
