"""Glue used by the CLI: build a pipeline from config/env and assess files into a site history."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from cpt.config import load_pipeline_config
from cpt.history import CaptureRecord, SiteHistory
from cpt.notify import Notifier, no_progress_message
from cpt.pipeline import ProgressPipeline
from cpt.preprocessing import load_image
from cpt.report import ReportFiles, write_report
from cpt.rules import load_rules_config

logger = logging.getLogger(__name__)


def build_pipeline(
    config_dir: str | Path | None = None,
    classifier_weights: str | Path | None = None,
    detector_weights: str | Path | None = None,
) -> ProgressPipeline:
    """Create a pipeline; model weights come from arguments or ``CPT_*_WEIGHTS`` env vars.

    Without weights the pipeline uses a manual stage (or comparison-only mode) and no detector.
    """
    classifier_weights = classifier_weights or os.environ.get("CPT_CLASSIFIER_WEIGHTS") or None
    detector_weights = detector_weights or os.environ.get("CPT_DETECTOR_WEIGHTS") or None
    classifier = detector = None
    if classifier_weights:
        from cpt.stage_classifier import StageClassifier

        classifier = StageClassifier.from_checkpoint(classifier_weights)
    if detector_weights:
        from cpt.element_detector import YoloElementDetector

        detector = YoloElementDetector(detector_weights)
    return ProgressPipeline(
        config=load_pipeline_config(config_dir),
        rules=load_rules_config(config_dir),
        classifier=classifier,
        detector=detector,
    )


@dataclass
class StoredAssessment:
    record: CaptureRecord
    report: ReportFiles | None
    shown_report: Path | None  # the new report, or the previous one when there is no progress


def assess_file(
    history: SiteHistory,
    pipeline: ProgressPipeline,
    image_path: Path,
    notifier: Notifier,
    manual_stage: str | None = None,
    captured_at: datetime | None = None,
    data_note: str | None = None,
) -> StoredAssessment:
    """Run the pipeline on one file, store the capture, write a report or notify."""
    image = load_image(image_path)
    assessment = pipeline.assess(
        image,
        site_id=history.site_id,
        image_name=image_path.name,
        previous=history.previous_capture(),
        manual_stage=manual_stage,
        captured_at=captured_at,
    )
    result = assessment.result
    stored_image = history.store_image(image_path)
    report = None
    report_dir = None
    if result.decision in {"baseline", "progress"}:
        report_dir = history.report_dir_for(result.captured_at)
        report = write_report(assessment, history.root / report_dir, history.site_id, data_note)
    previous_report = history.report_path(history.last_report())
    if result.decision == "no_progress":
        estimate = result.estimate
        metrics = result.comparison
        subject, body = no_progress_message(
            history.site_id,
            f"{result.captured_at:%Y-%m-%d}",
            estimate.percent if estimate else None,
            metrics.ssim if metrics else None,
            metrics.change_ratio if metrics else None,
            str(previous_report) if previous_report else None,
        )
        notifier.send(subject, body)
    record = history.add(result, stored_image, report_dir)
    shown = report.html if report else (previous_report if result.decision != "rejected" else None)
    return StoredAssessment(record=record, report=report, shown_report=shown)
