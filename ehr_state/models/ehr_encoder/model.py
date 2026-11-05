from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PreTrainedModel

from .config import EHREncoderConfig
from .encoder import EHRTransformer

LEGACY_ENCODER_TIME_BUFFER = "encoder.embedding.time_enc.div_term"


class EHREncoder(PreTrainedModel):
    """Decoder-only encoder for dense longitudinal EHR event representations."""

    config_class = EHREncoderConfig
    base_model_prefix = "encoder"

    def __init__(self, config: EHREncoderConfig) -> None:
        super().__init__(config)
        self.encoder = EHRTransformer(config)
        self.register_load_state_dict_pre_hook(self._discard_retired_buffers)
        self.post_init()

    @staticmethod
    def _discard_retired_buffers(
        module: nn.Module, state_dict: dict[str, torch.Tensor], prefix: str, *_: object
    ) -> None:
        # Older age-RoPE checkpoints still stored these unused buffers.
        for key in (
            LEGACY_ENCODER_TIME_BUFFER,
            "mts.time_encoding.div_term",
        ):
            state_dict.pop(prefix + key, None)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()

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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Encode ``[batch, sequence, text_dim]`` component representations.

        ``seq_mask`` uses one for real events and zero for padding. The returned hidden
        states have shape ``[batch, sequence, dim]``; ``return_mask`` also returns the
        possibly truncated sequence mask.
        """
        return self.encoder(
            item_emb=item_emb,
            unit_emb=unit_emb,
            value_emb=value_emb,
            times=times,
            numeric_values=numeric_values,
            numeric_mask=numeric_mask,
            numeric_feature_ids=numeric_feature_ids,
            seq_mask=seq_mask,
            cu_seqlens=cu_seqlens,
            packed_max_seqlen=packed_max_seqlen,
            type_ids=type_ids,
            content_mask=content_mask,
            return_mask=return_mask,
        )


__all__ = ["EHREncoder"]
