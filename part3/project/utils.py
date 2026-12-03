"""Shared helpers for part3/project."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from part2.project.experiment import _classification_metrics


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj, default=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def mean_std(vals):
    if not vals:
        raise ValueError("mean_std requires at least one value")
    arr = np.asarray(vals, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std


def classification_metrics(y_true, y_pred, num_classes: int = 2):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.size == 0 or y_pred.size == 0:
        raise ValueError("classification_metrics requires at least one example")
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred length mismatch: {y_true.shape} vs {y_pred.shape}"
        )
    metrics = _classification_metrics(y_true, y_pred, num_classes)
    metrics["invalid_rate"] = float((y_pred < 0).mean())
    return metrics


def metrics_from_predictions(results: dict):
    if not results:
        raise ValueError("metrics_from_predictions requires a non-empty results dict")
    labels = [v["label"] for v in results.values()]
    preds = [v["predicted_label"] for v in results.values()]
    return classification_metrics(labels, preds)
