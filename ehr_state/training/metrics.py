from __future__ import annotations

import numpy as np


def concordance_index(times: np.ndarray, observed: np.ndarray, risks: np.ndarray) -> float | None:
    order = np.argsort(-times, kind="stable")
    values = np.unique(risks)
    tree = np.zeros(len(values) + 1, dtype=np.int64)

    def count(end: int) -> int:
        total = 0
        while end:
            total += int(tree[end])
            end -= end & -end
        return total

    def add(position: int) -> None:
        position += 1
        while position < len(tree):
            tree[position] += 1
            position += position & -position

    comparable = 0
    concordant = 0.0
    inserted = 0
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and times[order[end]] == times[order[start]]:
            end += 1
        for sample in order[start:end]:
            if observed[sample]:
                position = int(np.searchsorted(values, risks[sample]))
                lower = count(position)
                equal = count(position + 1) - lower
                comparable += inserted
                concordant += lower + 0.5 * equal
        for sample in order[start:end]:
            add(int(np.searchsorted(values, risks[sample])))
            inserted += 1
        start = end
    return float(concordant / comparable) if comparable else None


__all__ = ["concordance_index"]
