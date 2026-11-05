from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.ehr_encoder.model import EHREncoder


def union_components(
    source: dict,
    target: dict,
    target_matrix: torch.Tensor,
    source_matrix: torch.Tensor,
) -> tuple[np.ndarray, torch.Tensor, int]:
    """Keep every pretrained ID/PLR lookup intact; append unseen frozen texts."""
    vocab = dict(source["component_vocab"])
    mapping = np.zeros(int(target["component_vocab_size"]), dtype=np.int64)
    mapping[1] = 1
    additions = []
    for text, index in target["component_vocab"].items():
        index = int(index)
        if index in (0, 1):
            continue
        if text not in vocab:
            vocab[text] = len(source_matrix) + len(additions)
            additions.append(target_matrix[index])
        mapping[index] = int(vocab[text])
    matrix = source_matrix.float()
    if additions:
        matrix = torch.cat([matrix, torch.stack(additions).float()])
    return mapping, matrix, len(additions)


def supervised_component_metadata(source: dict, native: dict, matrix_rows: int) -> dict:
    """Replay the SFT union so its appended text IDs remain stable at transfer."""
    result = dict(source, component_vocab=dict(source["component_vocab"]))
    next_id = int(source["component_vocab_size"])
    for text, index in native["component_vocab"].items():
        if int(index) not in (0, 1) and text not in result["component_vocab"]:
            result["component_vocab"][text] = next_id
            next_id += 1
    if next_id != matrix_rows:
        raise ValueError("SFT component vocabulary does not match the checkpoint")
    result["component_vocab_size"] = next_id
    return result


class PrecomputedEmbeddingAdapter(EHREncoder):
    """Development adapter that maps cached component IDs to dense representations."""

    def __init__(
        self,
        config: EHREncoderConfig,
        component_embeddings: torch.Tensor,
    ) -> None:
        super().__init__(config)
        if component_embeddings.ndim != 2 or component_embeddings.size(1) != config.text_dim:
            raise ValueError(
                f"component_embeddings must have shape [components, {config.text_dim}]"
            )
        self.component_embedding = nn.Embedding.from_pretrained(
            component_embeddings.float(),
            freeze=True,
            padding_idx=0,
        )

    def _init_weights(self, module: nn.Module) -> None:
        if module is getattr(self, "component_embedding", None):
            return
        super()._init_weights(module)

    def encode(
        self,
        batch: dict[str, torch.Tensor],
        *,
        content_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode cached component IDs with one-valued valid positions in ``seq_mask``."""
        item_ids = batch["item_ids"]
        unit_ids = batch["unit_ids"]
        hidden, mask = super().forward(
            item_emb=batch["item_emb"] if "item_emb" in batch else self.component_embedding(item_ids),
            unit_emb=batch["unit_emb"] if "unit_emb" in batch else self.component_embedding(unit_ids),
            value_emb=batch["value_emb"] if "value_emb" in batch else self.component_embedding(batch["value_text_ids"]),
            times=batch["times"],
            numeric_values=batch["numeric_values"],
            numeric_mask=batch["numeric_mask"],
            numeric_feature_ids=self.encoder.numeric_feature_ids(item_ids, unit_ids),
            seq_mask=batch["seq_mask"],
            cu_seqlens=batch.get("cu_seqlens"),
            packed_max_seqlen=batch.get("packed_max_seqlen"),
            type_ids=batch["type_ids"],
            content_mask=content_mask,
            return_mask=True,
        )
        return hidden, mask.bool()

    def pooled(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the final valid event representation for each patient sequence."""
        hidden, mask = self.encode(batch)
        if "cu_seqlens" in batch:
            last = batch["cu_seqlens"][1:].long().sub(1)
            return hidden[0, last]
        last = mask.sum(dim=1).sub(1).clamp_min(0)
        return hidden[torch.arange(hidden.size(0), device=hidden.device), last]


__all__ = ["PrecomputedEmbeddingAdapter", "supervised_component_metadata", "union_components"]
