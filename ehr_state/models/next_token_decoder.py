from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_rows(values: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    rows = values[target_mask.bool()]
    if rows.size(0) != values.size(0):
        raise ValueError("Each NTP sample must contain exactly one masked target row")
    return rows


class NextTimePointPredictionHead(nn.Module):
    """Predict one masked future event from the encoder state at its time point."""

    def __init__(
        self, hidden_dim: int, event_vocab_size: int, *, predict_time: bool = False
    ) -> None:
        super().__init__()
        self.event_head = nn.Linear(hidden_dim, event_vocab_size)
        self.time_head = nn.Linear(hidden_dim, 1) if predict_time else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_mask: torch.Tensor,
        target_event_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        logits = self.event_head(_masked_rows(hidden_states, target_mask))
        labels = target_event_ids.long()
        return {
            "loss": F.cross_entropy(logits.float(), labels),
            "logits": logits,
            "labels": labels,
        }


__all__ = ["NextTimePointPredictionHead"]
