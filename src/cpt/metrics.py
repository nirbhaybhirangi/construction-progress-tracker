"""Classification metrics (paper Table I): accuracy, macro precision/recall/F1, confusion matrix.

Pure numpy so they can be tested without torch.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel


class ClassMetrics(BaseModel):
    name: str
    precision: float
    recall: float
    f1: float
    support: int


class ClassificationMetrics(BaseModel):
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class: list[ClassMetrics]
    confusion_matrix: list[list[int]]  # rows = true class, columns = predicted class
    class_names: list[str]
    n_samples: int


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> np.ndarray:
    """Counts with rows = true label and columns = predicted label."""
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[t, p] += 1
    return matrix


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str]
) -> ClassificationMetrics:
    """Accuracy, macro-averaged precision/recall/F1 and the confusion matrix.

    Precision of a class that was never predicted is 0 (and likewise for recall), so the macro
    average penalises a model that ignores a class.
    """
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on an empty set")
    n = len(class_names)
    matrix = confusion_matrix(y_true, y_pred, n)
    per_class: list[ClassMetrics] = []
    for i, name in enumerate(class_names):
        tp = matrix[i, i]
        precision = _safe_div(tp, matrix[:, i].sum())
        recall = _safe_div(tp, matrix[i, :].sum())
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class.append(
            ClassMetrics(
                name=name,
                precision=round(precision, 4),
                recall=round(recall, 4),
                f1=round(f1, 4),
                support=int(matrix[i, :].sum()),
            )
        )
    return ClassificationMetrics(
        accuracy=round(_safe_div(np.trace(matrix), matrix.sum()), 4),
        macro_precision=round(float(np.mean([c.precision for c in per_class])), 4),
        macro_recall=round(float(np.mean([c.recall for c in per_class])), 4),
        macro_f1=round(float(np.mean([c.f1 for c in per_class])), 4),
        per_class=per_class,
        confusion_matrix=matrix.tolist(),
        class_names=list(class_names),
        n_samples=int(matrix.sum()),
    )


def format_confusion_matrix(metrics: ClassificationMetrics) -> str:
    """Plain-text confusion matrix for console output."""
    names = metrics.class_names
    width = max(len(name) for name in names) + 2
    header = "true \\ pred".ljust(width) + "".join(name[:10].rjust(12) for name in names)
    lines = [header]
    for name, row in zip(names, metrics.confusion_matrix, strict=True):
        lines.append(name.ljust(width) + "".join(str(v).rjust(12) for v in row))
    return "\n".join(lines)
