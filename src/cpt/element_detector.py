"""Construction element detection with YOLOv8 (optional ``[yolo]`` extra: ultralytics).

The paper uses YOLOv8 to find newly added elements such as walls, slabs, columns and scaffolding.
No pretrained construction-element weights ship with this repository: train them with
``scripts/train_detector.py`` on a labelled dataset (see docs/datasets.md). Until then the
pipeline runs without a detector and the rules engine says so in every report.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from pydantic import BaseModel

from cpt.stage_classifier import MissingDependencyError

logger = logging.getLogger(__name__)

ELEMENT_CLASSES: tuple[str, ...] = ("wall", "slab", "column", "scaffolding", "rebar", "brick")


def require_ultralytics() -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise MissingDependencyError(
            'Element detection needs Ultralytics YOLOv8. Install it with: pip install -e ".[yolo]"'
        ) from exc
    return YOLO


class Detection(BaseModel):
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


class ElementDetector(Protocol):
    """Anything that returns detections for a BGR image."""

    def detect(self, image: np.ndarray) -> list[Detection]: ...


def _to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        values = values.numpy()
    return np.asarray(values)


def detections_from_result(
    result: Any, class_map: Mapping[str, str] | None = None
) -> list[Detection]:
    """Convert one Ultralytics ``Results`` object into :class:`Detection` objects.

    Only the attributes ``result.names`` and ``result.boxes.{xyxy, conf, cls}`` are used, so the
    conversion can be tested with simple fakes. ``class_map`` renames model labels.
    """
    mapping = dict(class_map or {})
    boxes = result.boxes
    if boxes is None:
        return []
    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    conf = _to_numpy(boxes.conf).reshape(-1)
    cls = _to_numpy(boxes.cls).reshape(-1).astype(int)
    detections = []
    for box, score, class_id in zip(xyxy, conf, cls, strict=True):
        name = str(result.names[int(class_id)])
        detections.append(
            Detection(
                label=mapping.get(name, name),
                confidence=round(float(score), 4),
                box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            )
        )
    return detections


def element_set(detections: Iterable[Detection], min_confidence: float = 0.0) -> set[str]:
    """Labels present in the detections at or above ``min_confidence``."""
    return {d.label for d in detections if d.confidence >= min_confidence}


class YoloElementDetector:
    """YOLOv8 wrapper returning construction-element detections."""

    def __init__(
        self,
        weights: str | Path,
        confidence: float = 0.25,
        class_map: Mapping[str, str] | None = None,
        device: str = "cpu",
    ) -> None:
        yolo = require_ultralytics()
        self.model = yolo(str(weights))
        self.confidence = confidence
        self.class_map = dict(class_map or {})
        self.device = device
        logger.info("Loaded YOLO element detector from %s", weights)

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self.model.predict(image, conf=self.confidence, device=self.device, verbose=False)
        return detections_from_result(results[0], self.class_map) if results else []


def to_yolo_lines(
    detections: Iterable[Detection],
    width: int,
    height: int,
    class_names: Sequence[str],
) -> list[str]:
    """YOLO label lines (``class cx cy w h``, normalised) for detections in ``class_names``.

    Used by ``scripts/prelabel.py`` to write pre-annotations that a human then corrects in
    Roboflow or CVAT.
    """
    lines = []
    for det in detections:
        if det.label not in class_names:
            continue
        x1, y1, x2, y2 = det.box
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        w, h = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{class_names.index(det.label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def draw_detections(image: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    """Copy of ``image`` with labelled boxes."""
    canvas = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (round(v) for v in det.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 255), 2)
        label = f"{det.label} {det.confidence:.2f}"
        cv2.putText(
            canvas, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1
        )
    return canvas


def train_detector(
    data_yaml: str | Path,
    model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "cpu",
    project: str | Path = "runs/detector",
    name: str = "train",
) -> Any:
    """Fine-tune a YOLOv8 model on a dataset described by ``data_yaml``."""
    yolo = require_ultralytics()
    detector = yolo(model)
    return detector.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project),
        name=name,
    )
