from __future__ import annotations

import torch.nn as nn


class NextTimePointPredictionHead(nn.Module):
    """Project causal encoder states to next-event logits and optional time intervals."""

    def __init__(
        self, hidden_dim: int, event_vocab_size: int, *, predict_time: bool = False
    ) -> None:
        super().__init__()
        self.event_head = nn.Linear(hidden_dim, event_vocab_size)
        self.time_head = nn.Linear(hidden_dim, 1) if predict_time else None


__all__ = ["NextTimePointPredictionHead"]
