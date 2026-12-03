"""Bridge between the Django models and the cpt pipeline."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from django.conf import settings
from django.core.files.base import ContentFile
from django.db import transaction

from cpt.notify import Notifier, no_progress_message, notifier_from_env
from cpt.pipeline import PreviousCapture, ProgressPipeline
from cpt.preprocessing import decode_image
from cpt.report import write_report
from cpt.rules import PreviousState
from cpt.service import build_pipeline

from .models import Capture, ProgressReport, Site

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_pipeline() -> ProgressPipeline:
    """Built once per process; loads model weights from CPT_*_WEIGHTS when set."""
    return build_pipeline(settings.CPT_CONFIG_DIR)


def get_notifier() -> Notifier:
    return notifier_from_env()


def previous_capture(site: Site) -> PreviousCapture | None:
    capture = site.captures.exclude(decision="rejected").order_by("-captured_at", "-id").first()
    if capture is None:
        return None
    with capture.image.open("rb") as handle:
        image = decode_image(handle.read(), capture.image.name)
    return PreviousCapture(
        image=image,
        state=PreviousState(
            stage=capture.stage or None,
            percent=capture.percent,
            elements=set(capture.elements) if capture.elements is not None else None,
        ),
        captured_at=capture.captured_at,
    )


@dataclass
class UploadOutcome:
    capture: Capture
    report: ProgressReport | None  # the new report, or the latest one when there is no progress


def process_upload(
    site: Site,
    filename: str,
    data: bytes,
    manual_stage: str | None,
    captured_at: datetime,
    notifier: Notifier | None = None,
) -> UploadOutcome:
    """Run the pipeline on an uploaded image and store the capture (and report)."""
    image = decode_image(data, filename)  # raises ImageLoadError for non-images
    pipeline = get_pipeline()
    previous = previous_capture(site)
    assessment = pipeline.assess(
        image,
        site_id=site.slug,
        image_name=filename,
        previous=previous,
        manual_stage=manual_stage or None,
        captured_at=captured_at,
    )
    result = assessment.result
    estimate = result.estimate
    elements = previous.state.elements if previous else None
    if result.detections is not None:
        elements = (elements or set()) | {d.label for d in result.detections}

    with transaction.atomic():
        capture = Capture(
            site=site,
            captured_at=captured_at,
            stage=(estimate.stage or "") if estimate else (manual_stage or ""),
            stage_source=estimate.stage_source if estimate else "",
            is_valid=result.validation.valid,
            validation=result.validation.model_dump(mode="json"),
            decision=result.decision,
            message=result.message,
            percent=estimate.percent if estimate else None,
            elements=sorted(elements) if elements is not None else None,
            change_metrics=result.comparison.model_dump(mode="json") if result.comparison else None,
        )
        capture.image.save(Path(filename).name, ContentFile(data), save=False)
        capture.save()

        report = None
        if result.decision in {"baseline", "progress"} and estimate is not None:
            report = ProgressReport(
                site=site,
                capture=capture,
                percent=estimate.percent,
                stage=estimate.stage or "",
                progress_detected=estimate.progress_detected,
                rules=[r.model_dump() for r in estimate.rules],
                warnings=estimate.warnings,
                change_metrics=capture.change_metrics,
            )
            with tempfile.TemporaryDirectory() as tmp:
                files = write_report(assessment, tmp, site_name=site.name)
                stem = f"{site.slug}_{captured_at:%Y%m%d%H%M%S}"
                report.html_file.save(f"{stem}.html", ContentFile(files.html.read_bytes()), False)
                report.pdf_file.save(f"{stem}.pdf", ContentFile(files.pdf.read_bytes()), False)
                if files.panel is not None:
                    report.comparison_image.save(
                        f"{stem}_comparison.jpg", ContentFile(files.panel.read_bytes()), False
                    )
            report.save()

    if result.decision == "no_progress":
        report = site.latest_report
        subject, body = no_progress_message(
            site.name,
            f"{captured_at:%Y-%m-%d %H:%M}",
            estimate.percent if estimate else None,
            result.comparison.ssim if result.comparison else None,
            result.comparison.change_ratio if result.comparison else None,
            report.html_file.url if report else None,
        )
        (notifier or get_notifier()).send(subject, body)
    return UploadOutcome(capture=capture, report=report)
