from __future__ import annotations

import torch.nn as nn


class NextTimePointPredictionHead(nn.Module):
    """Project causal encoder states to next-event logits and time intervals."""

    def __init__(self, hidden_dim: int, event_vocab_size: int) -> None:
        super().__init__()
        self.event_head = nn.Linear(hidden_dim, event_vocab_size)
        self.time_head = nn.Linear(hidden_dim, 1)


__all__ = ["NextTimePointPredictionHead"]
