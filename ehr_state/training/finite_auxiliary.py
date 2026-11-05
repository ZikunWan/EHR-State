"""Distribute a finite auxiliary pass over the primary optimizer schedule."""


def finite_batch_due(completed_steps: int, total_steps: int, batches: int) -> bool:
    if not 0 <= completed_steps < total_steps or batches <= 0:
        raise ValueError("Invalid finite auxiliary schedule")
    batches = min(batches, total_steps)
    return ((completed_steps + 1) * batches // total_steps
            > completed_steps * batches // total_steps)
