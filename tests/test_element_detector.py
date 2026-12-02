"""YOLO wrapper logic tested with fake Ultralytics result objects (no ultralytics needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from cpt.element_detector import (
    ELEMENT_CLASSES,
    Detection,
    detections_from_result,
    draw_detections,
    element_set,
    to_yolo_lines,
)


def fake_result(names: dict[int, str], xyxy, conf, cls) -> SimpleNamespace:
    boxes = SimpleNamespace(xyxy=np.array(xyxy, float), conf=np.array(conf), cls=np.array(cls))
    return SimpleNamespace(names=names, boxes=boxes)


def test_detections_from_result_maps_names() -> None:
    result = fake_result(
        {0: "scaffold", 1: "wall"},
        [[10, 20, 110, 220], [0, 0, 50, 50]],
        [0.9, 0.4],
        [0, 1],
    )
    detections = detections_from_result(result, {"scaffold": "scaffolding"})
    assert [d.label for d in detections] == ["scaffolding", "wall"]
    assert detections[0].box == (10.0, 20.0, 110.0, 220.0)
    assert detections[1].confidence == pytest.approx(0.4)


def test_detections_from_empty_result() -> None:
    result = fake_result({0: "wall"}, np.zeros((0, 4)), [], [])
    assert detections_from_result(result) == []
    assert detections_from_result(SimpleNamespace(names={}, boxes=None)) == []


def test_element_set_applies_confidence_threshold() -> None:
    detections = [
        Detection(label="wall", confidence=0.8, box=(0, 0, 1, 1)),
        Detection(label="column", confidence=0.2, box=(0, 0, 1, 1)),
    ]
    assert element_set(detections, 0.5) == {"wall"}


def test_to_yolo_lines_normalises_and_filters() -> None:
    detections = [
        Detection(label="column", confidence=0.9, box=(100, 50, 200, 250)),
        Detection(label="person", confidence=0.9, box=(0, 0, 10, 10)),
        Detection(label="wall", confidence=0.9, box=(500, 400, 700, 500)),  # clipped
    ]
    lines = to_yolo_lines(detections, width=640, height=480, class_names=ELEMENT_CLASSES)
    assert lines[0] == "2 0.234375 0.312500 0.156250 0.416667"
    assert lines[1].startswith("0 ")
    assert len(lines) == 2


def test_draw_detections_returns_a_copy() -> None:
    image = np.zeros((100, 100, 3), np.uint8)
    drawn = draw_detections(image, [Detection(label="wall", confidence=0.5, box=(10, 10, 60, 60))])
    assert drawn.any() and not image.any()


def test_yolo_detector_with_real_ultralytics_is_optional() -> None:
    pytest.importorskip("ultralytics")
    from cpt.element_detector import require_ultralytics

    assert callable(require_ultralytics())
