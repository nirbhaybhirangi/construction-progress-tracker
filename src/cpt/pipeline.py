"""End-to-end assessment of one capture, following Fig. 2 of the paper.

upload -> validation (blur, brightness) -> [rejected: ask for a clearer image]
       -> stage (manual / CNN) + elements (YOLO, optional) + comparison with the previous capture
       -> rules -> "is progress made?" -> report, or keep the previous report and notify.

The pipeline itself is storage-agnostic: callers (the CLI and the Django app) pass in the previous
capture and decide where images and reports are kept.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np
from pydantic import BaseModel

from cpt.comparison import ComparisonMetrics, ComparisonResult, compare_images
from cpt.config import PipelineConfig
from cpt.element_detector import Detection, ElementDetector, element_set
from cpt.preprocessing import ValidationResult, validate_image
from cpt.rules import PreviousState, ProgressEstimate, RulesConfig, evaluate_progress
from cpt.stage_classifier import StagePrediction, StagePredictor

logger = logging.getLogger(__name__)

Decision = Literal["rejected", "baseline", "progress", "no_progress"]


class AssessmentResult(BaseModel):
    """Everything known about one capture after the pipeline ran (JSON serialisable)."""

    site_id: str
    image_name: str
    captured_at: datetime
    validation: ValidationResult
    decision: Decision
    message: str
    stage_prediction: StagePrediction | None = None
    detections: list[Detection] | None = None
    comparison: ComparisonMetrics | None = None
    estimate: ProgressEstimate | None = None


@dataclass
class PreviousCapture:
    """The last accepted capture of a site, as needed by the pipeline."""

    image: np.ndarray
    state: PreviousState
    captured_at: datetime | None = None
    report_path: str | None = None


@dataclass
class Assessment:
    """Pipeline output: the serialisable result plus images for the report."""

    result: AssessmentResult
    image: np.ndarray
    comparison: ComparisonResult | None = None


class ProgressPipeline:
    """Runs validation, stage resolution, detection, comparison and rules for one capture."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        rules: RulesConfig | None = None,
        classifier: StagePredictor | None = None,
        detector: ElementDetector | None = None,
        detector_min_confidence: float = 0.25,
    ) -> None:
        self.config = config or PipelineConfig()
        self.rules = rules or RulesConfig()
        self.classifier = classifier
        self.detector = detector
        self.detector_min_confidence = detector_min_confidence

    @property
    def mode(self) -> str:
        """Human-readable description of which models are active."""
        parts = [
            "stage classifier" if self.classifier else "no classifier (manual stage)",
            "element detector" if self.detector else "no detector",
        ]
        return ", ".join(parts)

    def _resolve_stage(
        self, image: np.ndarray, manual_stage: str | None
    ) -> tuple[str | None, str, StagePrediction | None]:
        prediction = self.classifier.predict(image) if self.classifier else None
        if manual_stage:
            self.rules.index(manual_stage)  # validates the name
            return manual_stage, "manual", prediction
        if prediction is not None:
            return prediction.stage, f"classifier ({prediction.confidence:.0%})", prediction
        return None, "none", None

    def assess(
        self,
        image: np.ndarray,
        *,
        site_id: str,
        image_name: str,
        previous: PreviousCapture | None = None,
        manual_stage: str | None = None,
        captured_at: datetime | None = None,
    ) -> Assessment:
        captured_at = captured_at or datetime.now()
        validation = validate_image(image, self.config.validation)
        if not validation.valid:
            result = AssessmentResult(
                site_id=site_id,
                image_name=image_name,
                captured_at=captured_at,
                validation=validation,
                decision="rejected",
                message=validation.message,
            )
            return Assessment(result=result, image=image)

        stage, stage_source, prediction = self._resolve_stage(image, manual_stage)
        detections = self.detector.detect(image) if self.detector else None
        elements = (
            element_set(detections, self.detector_min_confidence)
            if detections is not None
            else None
        )
        comparison = (
            compare_images(previous.image, image, self.config.comparison) if previous else None
        )
        estimate = evaluate_progress(
            stage=stage,
            stage_source=stage_source,
            previous=previous.state if previous else None,
            metrics=comparison.metrics if comparison else None,
            detected_elements=elements,
            config=self.rules,
        )
        if prediction is not None and manual_stage and prediction.stage != manual_stage:
            estimate.warnings.append(
                f"The classifier predicted '{prediction.stage}' ({prediction.confidence:.0%}) "
                f"but the manual stage '{manual_stage}' was used."
            )

        decision: Decision
        if estimate.is_baseline:
            decision, message = "baseline", "First capture of this site: baseline report created."
        elif estimate.progress_detected:
            decision, message = "progress", "Progress detected: new report created."
        else:
            decision = "no_progress"
            message = "No progress detected: showing the previous report and notifying."
        result = AssessmentResult(
            site_id=site_id,
            image_name=image_name,
            captured_at=captured_at,
            validation=validation,
            decision=decision,
            message=message,
            stage_prediction=prediction,
            detections=detections,
            comparison=comparison.metrics if comparison else None,
            estimate=estimate,
        )
        logger.info("Site %s, %s: %s", site_id, image_name, message)
        return Assessment(result=result, image=image, comparison=comparison)
