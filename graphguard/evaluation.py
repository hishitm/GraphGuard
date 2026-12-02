"""Thresholded and ranking metrics with explicit error slices."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix)


def evaluate_predictions(y_true, probabilities, threshold=.5) -> dict:
    y = np.asarray(y_true, dtype=int); p = np.asarray(probabilities, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("y_true and probabilities must be equal-length vectors")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must be finite values in [0, 1]")
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "false_positives": int(fp), "false_negatives": int(fn), "n": int(len(y))}


def threshold_from_validation(y_true, probabilities, objective="f1") -> float:
    from sklearn.metrics import precision_recall_curve
    p, r, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds): return .5
    scores = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    if objective == "recall": scores = r[:-1]
    return float(thresholds[int(np.argmax(scores))])
