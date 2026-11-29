from __future__ import annotations

import math

import torch
from torch.utils.checkpoint import checkpoint

from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.next_token_decoder import NextTimePointPredictionHead
from ehr_state.models.objectives import ValueRankingHead, ValueUnitHead, ranking_kl_loss
from ehr_state.models.precomputed_embedding_adapter import PrecomputedEmbeddingAdapter


class EHRStateForPretraining(PrecomputedEmbeddingAdapter):
    """EHR encoder for next-event, timing, value-ranking, and value-unit supervision."""

    def __init__(
        self,
        config: EHREncoderConfig,
        component_embeddings: torch.Tensor,
        *,
        event_vocab_size: int,
        ntp_time_scale_days: float = 1.0 / 1440.0,
        ranking_microbatch_samples: int = 0,
        ranking_dim: int = 256,
        ranking_student_temperature: float = 0.1,
        ranking_target_temperature: float = 1.0,
        value_unit_dim: int = 256,
        value_unit_embedding_temperature: float = 0.1,
        value_unit_target_temperature: float = 1.0,
        value_unit_cross_family_penalty: float = 20.0,
    ) -> None:
        super().__init__(config, component_embeddings)
        if not math.isfinite(ntp_time_scale_days) or ntp_time_scale_days <= 0:
            raise ValueError("ntp_time_scale_days must be finite and positive")
        self.ntp_time_scale_days = float(ntp_time_scale_days)
        self.ranking_microbatch_samples = ranking_microbatch_samples
        self.ntp = NextTimePointPredictionHead(
            self.patient_embedding_dim,
            event_vocab_size,
        )
        self.value_ranking = ValueRankingHead(
            self.patient_embedding_dim,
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
        self.post_init()

    def _ntp(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hidden, _ = self.encode(batch)
        labels = batch["next_event_ids"]
        valid = labels.ne(-100) & batch["seq_mask"].bool()
        states = hidden[valid]
        token_loss = torch.nn.functional.cross_entropy(
            self.ntp.event_head(states).float(), labels[valid], reduction="sum"
        )
        intervals = batch["next_delta_times"][valid].float()
        predicted = self.ntp.time_head(states).squeeze(-1).float()
        time_loss = torch.nn.functional.smooth_l1_loss(
            predicted, torch.log1p(intervals / self.ntp_time_scale_days), reduction="sum"
        )
        return {
            "event_loss_sum": token_loss,
            "time_loss_sum": time_loss,
            "target_count": valid.sum(),
        }

    def _value_ranking_features(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hidden, _ = self.encode(batch)
        states = hidden[0, batch["packed_query_positions"]]
        return {
            "features": torch.nn.functional.normalize(
                self.value_ranking.projection(states).float(), dim=-1
            )
        }

    def _value_ranking(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.ranking_microbatch_samples:
            return {"loss": self._chunked_ranking_loss(batch)}
        hidden, _ = self.encode(batch)
        return self.value_ranking(
            hidden[0, batch["packed_query_positions"]],
            batch["bin_labels"],
            group_count=int(batch["group_count"]),
        )

    def _chunked_ranking_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Checkpoint each chunk while computing the KL over complete 32-patient groups."""
        width = self.ranking_microbatch_samples
        lengths = batch["sequence_lengths"]
        offsets = batch["cu_seqlens"].tolist()
        features = []
        for start in range(0, len(lengths), width):
            stop = min(start + width, len(lengths))
            left, right = offsets[start], offsets[stop]
            part = {
                key: batch[key][:, left:right]
                for key in (
                    "item_ids",
                    "unit_ids",
                    "value_text_ids",
                    "times",
                    "numeric_values",
                    "numeric_mask",
                    "type_ids",
                    "seq_mask",
                )
            }
            part["cu_seqlens"] = batch["cu_seqlens"][start : stop + 1] - left
            part["packed_max_seqlen"] = lengths[start:stop].max().to(torch.int32)
            part["packed_query_positions"] = part["cu_seqlens"][1:].long() - 1
            output = (
                checkpoint(self._value_ranking_features, part, use_reentrant=False)
                if self.training
                else self._value_ranking_features(part)
            )
            features.append(output["features"])
        return ranking_kl_loss(
            torch.cat(features).reshape(batch["group_count"], 32, -1),
            batch["bin_labels"].reshape(batch["group_count"], 32),
            student_temperature=self.value_ranking.student_temperature,
            target_temperature=self.value_ranking.target_temperature,
        )

    def _value_unit(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        unit_text = self.component_embedding(batch["unit_ids"]).detach()
        unit_states = self.encoder.embedding.unit_proj(unit_text)
        feature_ids = self.encoder.numeric_feature_ids(batch["item_ids"], batch["unit_ids"])
        value_states = self.encoder.embedding.numeric_proj(
            self.encoder.embedding.numeric_embedding(batch["numeric_values"], feature_ids)
        )
        if "loss_group_lengths" in batch:
            # Keep each contrastive candidate set fixed when DP world size changes.
            lengths = batch["loss_group_lengths"]
            if not lengths or min(lengths) < 2 or sum(lengths) != len(value_states):
                raise ValueError("Invalid fixed VU loss group lengths")
            offset = 0
            loss = value_states.sum() * 0
            for length in lengths:
                end = offset + length
                output = self.value_unit(
                    value_states[offset:end],
                    unit_states[offset:end],
                    batch["reference_values"][offset:end],
                    batch["family_ids"][offset:end],
                )
                loss = loss + output["loss"] * length / len(value_states)
                offset = end
            return {"loss": loss}
        return self.value_unit(
            value_states,
            unit_states,
            batch["reference_values"],
            batch["family_ids"],
        )

    def forward(
        self,
        objective: str,
        batch: dict,
    ) -> dict:
        """Evaluate one objective, or each objective in a joint Trainer batch."""
        methods = {
            "ntp": self._ntp,
            "value_ranking": self._value_ranking,
            "value_ranking_features": self._value_ranking_features,
            "value_unit": self._value_unit,
        }
        if objective == "joint":
            return {name: methods[name](inputs) for name, inputs in batch.items()}
        if objective not in methods:
            raise ValueError(f"Unknown pretraining objective: {objective}")
        return methods[objective](batch)


__all__ = ["EHRStateForPretraining"]
