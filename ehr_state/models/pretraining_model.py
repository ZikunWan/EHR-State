from __future__ import annotations

import torch

from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.next_token_decoder import NextTimePointPredictionHead
from ehr_state.models.objectives import SemanticPredictionHead, ValueRankingHead, ValueUnitHead
from ehr_state.models.precomputed_embedding_adapter import PrecomputedEmbeddingAdapter


class EHRStateForPretraining(PrecomputedEmbeddingAdapter):
    """EHR encoder with NTP, VR, VU, and MTS pretraining objectives."""

    def __init__(
        self,
        config: EHREncoderConfig,
        component_embeddings: torch.Tensor,
        *,
        event_vocab_size: int,
        ranking_dim: int = 256,
        ranking_student_temperature: float = 0.1,
        ranking_target_temperature: float = 1.0,
        semantic_temperature: float = 0.07,
        max_tte_bins: int = 365,
        value_unit_dim: int = 256,
        value_unit_embedding_temperature: float = 0.1,
        value_unit_target_temperature: float = 1.0,
        value_unit_cross_family_penalty: float = 20.0,
        task_prototypes: torch.Tensor | None = None,
        prototype_mask: torch.Tensor | None = None,
        task_types: list[int] | None = None,
        task_output_counts: list[int] | None = None,
        candidate_prototypes: torch.Tensor | None = None,
    ) -> None:
        super().__init__(config, component_embeddings)
        self.pretraining_config = {
            "event_vocab_size": event_vocab_size,
            "ranking_dim": ranking_dim,
            "ranking_student_temperature": ranking_student_temperature,
            "ranking_target_temperature": ranking_target_temperature,
            "semantic_temperature": semantic_temperature,
            "max_tte_bins": max_tte_bins,
            "value_unit_dim": value_unit_dim,
            "value_unit_embedding_temperature": value_unit_embedding_temperature,
            "value_unit_target_temperature": value_unit_target_temperature,
            "value_unit_cross_family_penalty": value_unit_cross_family_penalty,
        }
        self.ntp = NextTimePointPredictionHead(config.dim, event_vocab_size)
        self.value_ranking = ValueRankingHead(
            config.dim,
            ranking_dim,
            student_temperature=ranking_student_temperature,
            target_temperature=ranking_target_temperature,
        )
        self.value_unit = ValueUnitHead(
            config.dim,
            value_unit_dim,
            embedding_temperature=value_unit_embedding_temperature,
            target_temperature=value_unit_target_temperature,
            cross_family_penalty=value_unit_cross_family_penalty,
        )
        if task_prototypes is None:
            self.mts = None
        else:
            if prototype_mask is None or task_types is None:
                raise ValueError("MTS requires prototype_mask and task_types")
            self.mts = SemanticPredictionHead(
                config.dim,
                task_prototypes,
                prototype_mask,
                task_types,
                task_output_counts=task_output_counts,
                temperature=semantic_temperature,
                max_tte_bins=max_tte_bins,
            )
        self.register_buffer(
            "candidate_prototypes",
            None if candidate_prototypes is None else candidate_prototypes.float(),
        )
        self.post_init()

    def _ntp(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if "next_event_ids" in batch:
            hidden, _ = self.encode(batch)
            labels = batch["next_event_ids"]
            valid = labels.ne(-100) & batch["seq_mask"].bool()
            logits = self.ntp.event_head(hidden[valid])
            labels = labels[valid]
            losses = torch.nn.functional.cross_entropy(logits.float(), labels, reduction="none")
            loss_sum = losses.sum()
            correct = logits.detach().argmax(-1) == labels
            result = {
                "loss": loss_sum / max(labels.numel(), 1),
                "loss_sum": loss_sum,
                "target_count": valid.sum(),
                "correct": correct.sum(),
            }
            if "dataset_ids" in batch:
                if "sample_ids" in batch:
                    rows = batch["sample_ids"][valid]
                else:
                    rows = torch.arange(valid.shape[0], device=valid.device)[:, None]
                    rows = rows.expand_as(valid)[valid]
                samples = batch["dataset_ids"].numel()
                result["sample_loss_sums"] = (
                    losses.detach().new_zeros(samples).scatter_add_(0, rows, losses.detach())
                )
                result["sample_target_counts"] = torch.zeros(
                    samples, dtype=torch.long, device=valid.device
                ).scatter_add_(0, rows, torch.ones_like(rows))
                result["sample_correct"] = torch.zeros(
                    samples, dtype=torch.long, device=valid.device
                ).scatter_add_(0, rows, correct.long())
            return result
        target_mask = batch["target_mask"].bool()
        hidden, _ = self.encode(batch, content_mask=target_mask)
        return self.ntp(hidden, target_mask, batch["target_event_ids"])

    def _ranking_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        rows = batch["item_ids"].size(0)
        ones_long = torch.ones(rows, 1, dtype=torch.long, device=batch["item_ids"].device)
        ones_bool = torch.ones(rows, 1, dtype=torch.bool, device=batch["item_ids"].device)
        zeros_float = torch.zeros(rows, 1, dtype=torch.float32, device=batch["item_ids"].device)
        return {
            "item_ids": torch.cat((batch["item_ids"], batch["query_item_ids"][:, None]), dim=1),
            "unit_ids": torch.cat((batch["unit_ids"], batch["query_unit_ids"][:, None]), dim=1),
            "value_text_ids": torch.cat(
                (batch["value_text_ids"], torch.zeros_like(ones_long)), dim=1
            ),
            "times": torch.cat((batch["times"], batch["query_times"][:, None]), dim=1),
            "numeric_values": torch.cat((batch["numeric_values"], zeros_float), dim=1),
            "numeric_mask": torch.cat((batch["numeric_mask"], zeros_float), dim=1),
            "type_ids": torch.cat((batch["type_ids"], torch.zeros_like(ones_long)), dim=1),
            "seq_mask": torch.cat((batch["seq_mask"], ones_bool), dim=1),
        }

    def _value_ranking_features(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hidden, _ = self.encode(batch if "packed_query_positions" in batch else self._ranking_batch(batch))
        states = (
            hidden[0, batch["packed_query_positions"]]
            if "packed_query_positions" in batch
            else hidden[:, -1]
        )
        features = torch.nn.functional.normalize(
            self.value_ranking.projection(states).float(), dim=-1
        )
        return {"features": features}

    def _value_ranking(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if "packed_query_positions" in batch:
            hidden, _ = self.encode(batch)
            states = hidden[0, batch["packed_query_positions"]]
            return self.value_ranking(
                states,
                batch["bin_labels"],
                group_count=int(batch["group_count"]),
            )
        hidden, _ = self.encode(self._ranking_batch(batch))
        return self.value_ranking(
            hidden[:, -1],
            batch["bin_labels"],
            group_count=int(batch["group_count"]),
        )

    def _value_unit(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        unit_text = self.component_embedding(batch["unit_ids"]).detach()
        unit_states = self.encoder.embedding.unit_proj(unit_text)
        feature_ids = self.encoder.numeric_feature_ids(batch["item_ids"], batch["unit_ids"])
        value_states = self.encoder.embedding.numeric_proj(
            self.encoder.embedding.numeric_embedding(batch["numeric_values"], feature_ids)
        )
        return self.value_unit(
            value_states,
            unit_states,
            batch["reference_values"],
            batch["family_ids"],
        )

    def _mts(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.mts is None:
            raise RuntimeError("This model was created without MTS prototypes")
        candidate_ids = batch.get("candidate_ids")
        candidate_prototypes = None
        if candidate_ids is not None and self.candidate_prototypes is not None:
            candidate_prototypes = torch.nn.functional.embedding(
                candidate_ids, self.candidate_prototypes
            )
        loss, per_sample_losses, task_logits = self.mts(
            self.pooled(batch),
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

    def forward(
        self,
        objective: str,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        methods = {
            "ntp": self._ntp,
            "value_ranking": self._value_ranking,
            "value_ranking_features": self._value_ranking_features,
            "value_unit": self._value_unit,
            "mts": self._mts,
        }
        if objective not in methods:
            raise ValueError(f"Unknown pretraining objective: {objective}")
        return methods[objective](batch)


__all__ = ["EHRStateForPretraining"]
