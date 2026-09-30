from __future__ import annotations

import torch
import torch.nn.functional as F

from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.objectives import TASK_CLASSIFICATION, SemanticPredictionHead
from ehr_state.models.precomputed_embedding_adapter import PrecomputedEmbeddingAdapter


class EHRStateForPrediction(PrecomputedEmbeddingAdapter):
    """Downstream model using the same semantic prototype head as MTS."""

    def __init__(
        self,
        config: EHREncoderConfig,
        component_embeddings: torch.Tensor,
        task_prototypes: torch.Tensor,
        prototype_mask: torch.Tensor,
        task_types: list[int],
        task_output_counts: list[int],
        candidate_prototypes: torch.Tensor | None = None,
        semantic_temperature: float = 0.07,
        max_tte_bins: int = 365,
        classification_head: str = "semantic",
    ) -> None:
        super().__init__(config, component_embeddings)
        if classification_head not in {"semantic", "learned"}:
            raise ValueError("classification_head must be 'semantic' or 'learned'")
        self.classification_head = classification_head
        self.prediction_config = {
            "semantic_temperature": semantic_temperature,
            "max_tte_bins": max_tte_bins,
            "classification_head": classification_head,
        }
        self.prediction_head = SemanticPredictionHead(
            config.dim,
            task_prototypes,
            prototype_mask,
            task_types,
            task_output_counts=task_output_counts,
            temperature=semantic_temperature,
            max_tte_bins=max_tte_bins,
        )
        self.classification_heads = torch.nn.ModuleDict(
            {
                str(task_id): torch.nn.Linear(config.dim, int(task_output_counts[task_id]))
                for task_id, task_type in enumerate(task_types)
                if int(task_type) == TASK_CLASSIFICATION
            }
            if classification_head == "learned"
            else {}
        )
        self.register_buffer(
            "candidate_prototypes",
            None if candidate_prototypes is None else candidate_prototypes.float(),
        )
        self.post_init()

    @torch.no_grad()
    def initialize_classification_heads_from_semantics(self) -> None:
        projection = self.prediction_head.state_projection
        for task_id_text, head in self.classification_heads.items():
            task_id = int(task_id_text)
            prototypes = F.normalize(
                self.prediction_head.task_prototypes[task_id, : head.out_features].float(),
                dim=-1,
            )
            head.weight.copy_(prototypes @ projection.weight.float())
            head.bias.copy_(prototypes @ projection.bias.float())

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        patient_states = self.pooled(batch)
        if self.classification_head == "learned":
            task_ids = batch["task_ids"].long()
            sample_losses = patient_states[:, 0] * 0.0
            task_logits = {}
            for task_id in task_ids.unique().tolist():
                if int(self.prediction_head.task_types[task_id]) != TASK_CLASSIFICATION:
                    raise ValueError("The learned classification head only supports classification")
                rows = task_ids.eq(task_id)
                logits = self.classification_heads[str(task_id)](patient_states[rows])
                sample_losses[rows] = F.cross_entropy(
                    logits.float(), batch["labels"][rows].long(), reduction="none"
                )
                task_logits[int(task_id)] = logits
            return {
                "loss": sample_losses.mean(),
                "per_sample_losses": sample_losses.detach(),
                "task_logits": task_logits,
            }

        candidate_ids = batch.get("candidate_ids")
        candidate_prototypes = None
        if candidate_ids is not None and self.candidate_prototypes is not None:
            candidate_prototypes = torch.nn.functional.embedding(
                candidate_ids, self.candidate_prototypes
            )
        loss, per_sample_losses, task_logits = self.prediction_head(
            patient_states,
            batch["task_ids"],
            batch["labels"],
            multilabel_targets=batch.get("multilabel_targets"),
            event_observed=batch.get("event_observed"),
            candidate_prototypes=candidate_prototypes,
            candidate_mask=batch.get("candidate_mask"),
            candidate_labels=batch.get("candidate_labels"),
        )
        return {
            "loss": loss,
            "per_sample_losses": per_sample_losses,
            "task_logits": task_logits,
        }


__all__ = ["EHRStateForPrediction"]
