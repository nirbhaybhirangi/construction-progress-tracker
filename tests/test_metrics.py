from __future__ import annotations

import pytest

from cpt.metrics import classification_metrics, confusion_matrix, format_confusion_matrix


def test_confusion_matrix_rows_are_true_labels() -> None:
    matrix = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 0], 3)
    assert matrix.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]


def test_classification_metrics_hand_computed() -> None:
    names = ["a", "b", "c"]
    m = classification_metrics([0, 0, 1, 2], [0, 1, 1, 0], names)
    assert m.accuracy == 0.5
    # a: P=1/2 R=1/2 ; b: P=1/2 R=1 ; c: P=0 (never predicted) R=0
    assert [c.precision for c in m.per_class] == [0.5, 0.5, 0.0]
    assert [c.recall for c in m.per_class] == [0.5, 1.0, 0.0]
    assert m.macro_precision == pytest.approx(round(1 / 3, 4))
    assert m.macro_f1 == pytest.approx(round((0.5 + 2 / 3 + 0) / 3, 4))
    assert m.n_samples == 4


def test_perfect_predictions() -> None:
    m = classification_metrics([0, 1, 2], [0, 1, 2], ["a", "b", "c"])
    assert m.accuracy == m.macro_precision == m.macro_recall == m.macro_f1 == 1.0


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        classification_metrics([], [], ["a"])


def test_format_confusion_matrix_contains_names() -> None:
    text = format_confusion_matrix(classification_metrics([0, 1], [0, 0], ["foundation", "brick"]))
    assert "foundation" in text and "brick" in text
