"""Scoring shared across EHR classification tasks."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """Return binary or macro one-vs-rest scores in the configured class order."""
    labels = np.asarray(labels)
    scores = np.asarray(probabilities)
    if scores.ndim != 2 or scores.shape[1] < 2 or labels.shape != (len(scores),):
        raise ValueError("Expected one class index and a vector of probabilities per sample")
    classes = scores.shape[1]
    if labels.dtype.kind not in "iub" or np.any((labels < 0) | (labels >= classes)):
        raise ValueError("Labels are outside the configured class order")
    if (
        not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
        or not np.allclose(scores.sum(axis=1), 1)
    ):
        raise ValueError("Expected finite, normalized class probabilities")
    counts = np.bincount(labels.astype(np.int64), minlength=classes)
    result = {
        "n": len(labels),
        "class_counts": counts.tolist(),
        "auroc": None,
        "auprc": None,
        "metric_status": "empty_split" if not len(labels) else "missing_test_classes",
    }
    if np.any(counts == 0):
        return result
    if classes == 2:
        auc = roc_auc_score(labels, scores[:, 1])
        ap = average_precision_score(labels, scores[:, 1])
    else:
        auc = roc_auc_score(labels, scores, multi_class="ovr", average="macro")
        ap = average_precision_score(np.eye(classes)[labels], scores, average="macro")
    result.update(auroc=float(auc), auprc=float(ap), metric_status="ok")
    return result
