from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.ehr_encoder.model import EHREncoder

LABEL_PROJECTION = "value_text_proj"
FIXED_BIOLORD = "fixed_biolord"
LABEL_PROJECTIONS = (LABEL_PROJECTION, FIXED_BIOLORD)
SEMANTIC_TEMPERATURE = 0.07


def validate_label_projection_checkpoint(values: dict, state: dict | None = None) -> None:
    """Reject checkpoints trained with a different semantic scoring geometry."""
    if values.get("label_projection") not in LABEL_PROJECTIONS or values.get(
        "use_state_projection"
    ):
        raise ValueError(
            "Checkpoint must explicitly select value_text_proj or fixed_biolord scoring; "
            "legacy state_projection downprojection checkpoints cannot be resumed or evaluated here"
        )
    if state is not None and any(key.startswith("state_projection.") for key in state):
        raise ValueError("Legacy state_projection weights are incompatible with label upsampling")
    if values.get("label_projection") == FIXED_BIOLORD:
        if values.get("patient_embedding_dim") != values.get("text_dim"):
            raise ValueError(
                "Fixed BioLORD scoring requires the matching patient embedding dimension"
            )
        if state is not None:
            weight = state.get("patient_readout.weight")
            if weight is None or tuple(weight.shape) != (values["text_dim"], values["dim"]):
                raise ValueError("Checkpoint is missing the trained patient readout")
    elif state is not None and any(key.startswith("patient_readout.") for key in state):
        raise ValueError("Patient readout checkpoint requires fixed_biolord scoring")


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
        self.patient_embedding_dim = config.dim
        if getattr(config, "label_projection", None) == FIXED_BIOLORD:
            validate_label_projection_checkpoint(config.to_dict())
            self.patient_embedding_dim = config.patient_embedding_dim
            self.patient_readout = nn.Linear(config.dim, self.patient_embedding_dim, bias=False)
            self._init_weights(self.patient_readout)

    def _init_weights(self, module: nn.Module) -> None:
        if module is getattr(self, "component_embedding", None):
            return
        super()._init_weights(module)

    def encode(
        self,
        batch: dict[str, torch.Tensor],
        *,
        content_mask: torch.Tensor | None = None,
        apply_readout: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode valid events and optionally apply the trained patient readout."""
        item_ids = batch["item_ids"]
        unit_ids = batch["unit_ids"]
        hidden, mask = super().forward(
            item_emb=batch["item_emb"]
            if "item_emb" in batch
            else self.component_embedding(item_ids),
            unit_emb=batch["unit_emb"]
            if "unit_emb" in batch
            else self.component_embedding(unit_ids),
            value_emb=batch["value_emb"]
            if "value_emb" in batch
            else self.component_embedding(batch["value_text_ids"]),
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
        if apply_readout and hasattr(self, "patient_readout"):
            hidden = self.patient_readout(hidden)
        return hidden, mask.bool()

    def pooled(self, batch: dict[str, torch.Tensor], *, apply_readout: bool = True) -> torch.Tensor:
        """Return the last valid event from each sequence.

        For best25000, the default is the normalized 768-dimensional patient state.
        Pass apply_readout=False for the raw 2048-dimensional state in float32.
        """
        hidden, mask = self.encode(batch, apply_readout=apply_readout)
        if "cu_seqlens" in batch:
            last = batch["cu_seqlens"][1:].long().sub(1)
            states = hidden[0, last]
        else:
            last = mask.sum(dim=1).sub(1).clamp_min(0)
            states = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        if not apply_readout:
            return states.float()
        return F.normalize(states.float(), dim=-1) if hasattr(self, "patient_readout") else states

    def project_labels(self, text_embeddings: torch.Tensor) -> torch.Tensor:
        """Return fixed BioLORD targets, or use the legacy shared label projection.

        In fixed_biolord mode the trainable patient readout targets the original
        text space. The input value projection is independent of label scoring.
        """
        if getattr(self.config, "label_projection", None) == FIXED_BIOLORD:
            if text_embeddings.shape[-1] != self.patient_embedding_dim:
                raise ValueError("Label and patient output dimensions differ")
            return F.normalize(
                text_embeddings.detach().float().to(self.patient_readout.weight.device), dim=-1
            )
        if getattr(self.config, "label_projection", None) != LABEL_PROJECTION:
            raise ValueError("Explicit label_projection=value_text_proj is required")
        if text_embeddings.shape[-1] != self.config.text_dim:
            raise ValueError(
                "Label text dimension differs from the cached text embedding dimension"
            )
        projection = self.encoder.embedding.value_text_proj
        text_embeddings = F.normalize(text_embeddings.float(), dim=-1)
        text_embeddings = text_embeddings.to(
            device=projection.weight.device, dtype=projection.weight.dtype
        )
        with torch.autocast(
            device_type=text_embeddings.device.type,
            dtype=torch.bfloat16,
            enabled=text_embeddings.is_cuda,
        ):
            projected = projection(text_embeddings)
        return F.normalize(projected.float(), dim=-1)

    def label_cosines(self, states: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        """Score shared or per-history labels in the configured patient output space."""
        labels = self.project_labels(text_embeddings)
        # Keep cosine accumulation in FP32 in both training and inference,
        # including when called inside the trainer's outer BF16 autocast.
        with torch.autocast(device_type=states.device.type, enabled=False):
            states = F.normalize(states.float(), dim=-1)
            if labels.ndim == 2:
                return states @ labels.T
            if labels.ndim == 3 and labels.shape[0] == states.shape[0]:
                return torch.einsum("bd,bkd->bk", states, labels)
        raise ValueError("Expected a shared label matrix or one label matrix per state")


__all__ = [
    "LABEL_PROJECTION",
    "FIXED_BIOLORD",
    "LABEL_PROJECTIONS",
    "SEMANTIC_TEMPERATURE",
    "PrecomputedEmbeddingAdapter",
    "supervised_component_metadata",
    "union_components",
    "validate_label_projection_checkpoint",
]
