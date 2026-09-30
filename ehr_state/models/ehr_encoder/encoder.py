import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .attention import TransformerBlock, age_rotary_embedding
from .config import EHREncoderConfig
from .embedding import EHREmbedding


class _BaseEHRTransformer(nn.Module):
    def __init__(self, config: EHREncoderConfig):
        super().__init__()
        self.config = config
        self.dim = config.dim

        self.embedding = EHREmbedding(
            text_dim=config.text_dim,
            dim=config.dim,
            type_vocab_size=config.type_vocab_size,
            numeric_feature_keys=config.numeric_feature_keys,
            numeric_embedding_dim=config.numeric_embedding_dim,
            numeric_n_frequencies=config.numeric_n_frequencies,
            numeric_frequency_init_scale=config.numeric_frequency_init_scale,
            use_time_encoding=config.position_encoding == "time_sinusoidal",
        )

    def numeric_feature_ids(self, item_ids, unit_ids):
        return self.embedding.numeric_embedding.feature_ids(item_ids, unit_ids)

    def _format_output(
        self,
        output_features: torch.Tensor,
        seq_mask: torch.Tensor | None,
        return_mask: bool,
    ):
        if seq_mask is not None:
            seq_mask = seq_mask.to(dtype=output_features.dtype)
        if return_mask:
            return output_features, seq_mask
        return output_features

    def _truncate_sequence(
        self,
        item_emb: torch.Tensor,
        unit_emb: torch.Tensor,
        value_emb: torch.Tensor,
        times: torch.Tensor,
        numeric_values: torch.Tensor,
        numeric_mask: torch.Tensor,
        numeric_feature_ids: torch.Tensor,
        seq_mask: torch.Tensor | None,
        type_ids: torch.Tensor | None,
        content_mask: torch.Tensor | None,
    ):
        max_sequence_length = self.config.max_sequence_length
        if max_sequence_length is None or item_emb.shape[1] <= max_sequence_length:
            return (
                item_emb,
                unit_emb,
                value_emb,
                times,
                numeric_values,
                numeric_mask,
                numeric_feature_ids,
                seq_mask,
                type_ids,
                content_mask,
            )

        item_emb = item_emb[:, -max_sequence_length:]
        unit_emb = unit_emb[:, -max_sequence_length:]
        value_emb = value_emb[:, -max_sequence_length:]
        times = times[:, -max_sequence_length:]
        numeric_values = numeric_values[:, -max_sequence_length:]
        numeric_mask = numeric_mask[:, -max_sequence_length:]
        numeric_feature_ids = numeric_feature_ids[:, -max_sequence_length:]
        if seq_mask is not None:
            seq_mask = seq_mask[:, -max_sequence_length:]
        if type_ids is not None:
            type_ids = type_ids[:, -max_sequence_length:]
        if content_mask is not None:
            content_mask = content_mask[:, -max_sequence_length:]
        return (
            item_emb,
            unit_emb,
            value_emb,
            times,
            numeric_values,
            numeric_mask,
            numeric_feature_ids,
            seq_mask,
            type_ids,
            content_mask,
        )


class EHRTransformer(_BaseEHRTransformer):
    def __init__(self, config: EHREncoderConfig):
        super().__init__(config)
        self.activation_checkpointing = False
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.dim,
                    config.heads,
                    config.mlp_dim,
                    config.dropout,
                    kv_heads=config.kv_heads,
                )
                for _ in range(config.depth)
            ]
        )

    def forward(
        self,
        item_emb: torch.Tensor,
        unit_emb: torch.Tensor,
        value_emb: torch.Tensor,
        times: torch.Tensor,
        numeric_values: torch.Tensor,
        numeric_mask: torch.Tensor,
        numeric_feature_ids: torch.Tensor,
        seq_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        packed_max_seqlen: torch.Tensor | None = None,
        type_ids: torch.Tensor | None = None,
        content_mask: torch.Tensor | None = None,
        return_mask: bool = False,
    ) -> torch.Tensor:
        if cu_seqlens is None:
            (
                item_emb,
                unit_emb,
                value_emb,
                times,
                numeric_values,
                numeric_mask,
                numeric_feature_ids,
                seq_mask,
                type_ids,
                content_mask,
            ) = self._truncate_sequence(
                item_emb,
                unit_emb,
                value_emb,
                times,
                numeric_values,
                numeric_mask,
                numeric_feature_ids,
                seq_mask,
                type_ids,
                content_mask,
            )
            max_packed_length = None
        else:
            max_packed_length = int(packed_max_seqlen.item())
            if (
                self.config.max_sequence_length is not None
                and max_packed_length > self.config.max_sequence_length
            ):
                raise ValueError("A packed sequence exceeds the model length limit")
        if seq_mask is not None:
            seq_mask = seq_mask.to(dtype=item_emb.dtype)

        output_features = self.embedding(
            item_emb,
            unit_emb,
            value_emb,
            times,
            numeric_values,
            numeric_mask,
            numeric_feature_ids,
            type_ids=type_ids,
            content_mask=content_mask,
            sequence_mask=seq_mask,
        )

        rotary_sin = rotary_cos = None
        if self.config.position_encoding == "age_rope":
            rotary_sin, rotary_cos = age_rotary_embedding(
                times, self.config.dim // self.config.heads, self.config.rope_base
            )

        for layer in self.layers:
            if self.training and self.activation_checkpointing:
                output_features = checkpoint(
                    layer,
                    output_features,
                    seq_mask,
                    cu_seqlens,
                    max_packed_length,
                    rotary_sin,
                    rotary_cos,
                    use_reentrant=False,
                )
            else:
                output_features = layer(
                    output_features,
                    seq_mask,
                    cu_seqlens,
                    max_packed_length,
                    rotary_sin,
                    rotary_cos,
                )

        return self._format_output(output_features, seq_mask, return_mask)


__all__ = ["EHRTransformer"]
