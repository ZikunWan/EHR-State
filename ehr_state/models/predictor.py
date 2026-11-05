"""Semantic predictor shared by post-training and checkpoint validation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import PrecomputedEmbeddingAdapter


def shared_history_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_ids: torch.Tensor,
    batch_size: int,
    transition: tuple[torch.Tensor, torch.Tensor] | None = None,
    transition_weights: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Sum the mean target loss for each history, with optional transition supervision."""
    losses = F.cross_entropy(logits.float(), labels.long(), reduction="none")
    if transition is not None:
        indices, before = transition
        scores = logits[indices].float()
        before_score = scores.gather(1, before[:, None]).squeeze(1)
        same_class = torch.arange(scores.shape[1], device=scores.device) == before[:, None]
        change_score = scores.masked_fill(same_class, -torch.inf).logsumexp(1) - before_score
        changed = labels[indices] != before
        unchanged_weight, changed_weight = transition_weights
        weights = torch.where(changed, changed_weight, unchanged_weight)
        auxiliary = F.binary_cross_entropy_with_logits(
            change_score, changed.float(), weight=weights, reduction="none"
        )
        losses = losses.index_add(0, indices, auxiliary)
    sums = losses.new_zeros(batch_size).scatter_add_(0, sample_ids, losses)
    counts = losses.new_zeros(batch_size).scatter_add_(0, sample_ids, torch.ones_like(losses))
    if (counts == 0).any():
        raise ValueError("Every supervised history requires at least one target")
    return (sums / counts).sum()


class SemanticSFT(PrecomputedEmbeddingAdapter):
    """Classify each target against its task's fixed semantic prototypes."""

    def __init__(
        self,
        config: EHREncoderConfig,
        embeddings: torch.Tensor,
        prototypes: torch.Tensor,
        mask: torch.Tensor,
        use_state_projection: bool = True,
    ) -> None:
        super().__init__(config, embeddings)
        self.config.use_state_projection = bool(use_state_projection)
        if not use_state_projection and config.dim != prototypes.shape[-1]:
            raise ValueError("Direct semantic scoring requires equal state and label dimensions")
        self.state_projection = (
            torch.nn.Linear(config.dim, prototypes.shape[-1])
            if use_state_projection
            else torch.nn.Identity()
        )
        if use_state_projection:
            with torch.no_grad():
                self.state_projection.weight.copy_(torch.eye(config.dim))
                self.state_projection.bias.zero_()
        self.register_buffer("task_prototypes", F.normalize(prototypes.float(), dim=-1))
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
        projected = F.normalize(self.state_projection(states).float(), dim=-1)
        rows, tasks = batch["sample_ids"], batch["task_ids"]
        logits = (
            torch.einsum("bd,bkd->bk", projected[rows], self.task_prototypes[tasks].float()) / 0.07
        )
        logits = logits.masked_fill(~self.prototype_mask[tasks], -torch.inf)
        transition = None
        if "transition_rows" in batch:
            transition = batch["transition_rows"], batch["transition_pre_classes"]
        total = shared_history_loss(
            logits,
            batch["labels"],
            rows,
            len(states),
            transition,
            getattr(self, "transition_weights", None),
        )
        return dict(loss_sum=total, logits=logits)


__all__ = ["SemanticSFT", "shared_history_loss"]
