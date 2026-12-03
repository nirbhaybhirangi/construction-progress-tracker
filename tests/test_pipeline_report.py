from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from cpt.element_detector import Detection
from cpt.notify import (
    EmailNotifier,
    LogNotifier,
    MultiNotifier,
    SmtpSettings,
    no_progress_message,
    notifier_from_env,
)
from cpt.pipeline import PreviousCapture, ProgressPipeline
from cpt.report import write_report
from cpt.rules import PreviousState
from cpt.stage_classifier import StagePrediction


class FakeClassifier:
    def __init__(self, stage: str) -> None:
        self.stage = stage

    def predict(self, image: np.ndarray) -> StagePrediction:
        return StagePrediction(stage=self.stage, confidence=0.9, probabilities={self.stage: 0.9})


class FakeDetector:
    def __init__(self, labels: list[str]) -> None:
        self.labels = labels

    def detect(self, image: np.ndarray) -> list[Detection]:
        return [Detection(label=x, confidence=0.8, box=(0, 0, 10, 10)) for x in self.labels]


def test_rejected_image_stops_the_pipeline(images: dict[str, np.ndarray]) -> None:
    assessment = ProgressPipeline().assess(
        images["invalid_blurred"], site_id="A", image_name="blurred.jpg"
    )
    assert assessment.result.decision == "rejected"
    assert assessment.result.message.startswith("Please upload a clearer image")
    assert assessment.result.estimate is None


def test_baseline_then_progress_then_no_progress(images: dict[str, np.ndarray]) -> None:
    pipeline = ProgressPipeline()
    first = pipeline.assess(
        images["03_brickwork_partial"], site_id="A", image_name="03", manual_stage="brickwork"
    )
    assert first.result.decision == "baseline"
    assert first.result.estimate.percent == 40.0

    previous = PreviousCapture(
        image=images["03_brickwork_partial"], state=PreviousState("brickwork", 40.0)
    )
    second = pipeline.assess(
        images["04_brickwork"],
        site_id="A",
        image_name="04",
        previous=previous,
        manual_stage="brickwork",
    )
    assert second.result.decision == "progress"
    assert second.result.estimate.percent > 40.0
    assert second.comparison is not None

    previous = PreviousCapture(
        image=images["04_brickwork"],
        state=PreviousState("brickwork", second.result.estimate.percent),
    )
    third = pipeline.assess(
        images["05_brickwork_revisit"], site_id="A", image_name="05", previous=previous
    )
    assert third.result.decision == "no_progress"
    assert third.result.estimate.stage_source == "carried forward"
    assert third.result.estimate.percent == second.result.estimate.percent


def test_classifier_and_detector_are_used_when_present(images: dict[str, np.ndarray]) -> None:
    pipeline = ProgressPipeline(
        classifier=FakeClassifier("framework"), detector=FakeDetector(["column", "slab"])
    )
    assessment = pipeline.assess(images["02_framework"], site_id="A", image_name="02")
    estimate = assessment.result.estimate
    assert estimate.stage == "framework"
    assert estimate.stage_source.startswith("classifier")
    assert estimate.new_elements == ["column", "slab"]
    assert "stage classifier" in pipeline.mode


def test_manual_stage_overrides_classifier_with_warning(images: dict[str, np.ndarray]) -> None:
    pipeline = ProgressPipeline(classifier=FakeClassifier("finishing"))
    estimate = pipeline.assess(
        images["02_framework"], site_id="A", image_name="02", manual_stage="framework"
    ).result.estimate
    assert estimate.stage == "framework"
    assert any("classifier predicted 'finishing'" in w for w in estimate.warnings)


def test_unknown_manual_stage_raises(images: dict[str, np.ndarray]) -> None:
    with pytest.raises(ValueError, match="Unknown stage"):
        ProgressPipeline().assess(
            images["02_framework"], site_id="A", image_name="x", manual_stage="roofing"
        )


def test_write_report_creates_html_and_pdf(images: dict[str, np.ndarray], tmp_path: Path) -> None:
    pipeline = ProgressPipeline()
    previous = PreviousCapture(images["01_foundation"], PreviousState("foundation", 5.0))
    assessment = pipeline.assess(
        images["02_framework"],
        site_id="A",
        image_name="02",
        previous=previous,
        manual_stage="framework",
    )
    files = write_report(assessment, tmp_path / "r", data_note="SYNTHETIC test data")
    html = files.html.read_text(encoding="utf-8")
    assert "SYNTHETIC test data" in html
    assert "R4 change-magnitude" in html
    assert "data:image/jpeg;base64," in html
    assert files.pdf.read_bytes().startswith(b"%PDF")
    assert files.panel is not None and files.panel.is_file()


def test_baseline_report_without_comparison(images: dict[str, np.ndarray], tmp_path: Path) -> None:
    assessment = ProgressPipeline().assess(images["01_foundation"], site_id="A", image_name="01")
    files = write_report(assessment, tmp_path)
    assert files.panel is None
    assert "Comparison-only mode" in files.html.read_text(encoding="utf-8")


class FakeSMTP:
    instances: ClassVar[list[FakeSMTP]] = []

    def __init__(self, host: str, port: int, timeout: float) -> None:
        self.host, self.port = host, port
        self.calls: list[str] = []
        self.messages = []
        FakeSMTP.instances.append(self)

    def __enter__(self) -> FakeSMTP:
        return self

    def __exit__(self, *exc: object) -> None:
        self.calls.append("quit")

    def starttls(self) -> None:
        self.calls.append("starttls")

    def login(self, user: str, password: str) -> None:
        self.calls.append(f"login:{user}")

    def send_message(self, message) -> None:
        self.messages.append(message)


def test_email_notifier_uses_env_settings() -> None:
    env = {
        "CPT_SMTP_HOST": "smtp.example.com",
        "CPT_SMTP_PORT": "2525",
        "CPT_SMTP_USER": "bot",
        "CPT_SMTP_PASSWORD": "secret",
        "CPT_SMTP_FROM": "cpt@example.com",
        "CPT_NOTIFY_EMAILS": "pm@example.com, site@example.com",
    }
    settings = SmtpSettings.from_env(env)
    assert settings is not None and settings.port == 2525
    FakeSMTP.instances.clear()
    EmailNotifier(settings, smtp_factory=FakeSMTP).send("subject", "body text")
    smtp = FakeSMTP.instances[0]
    assert smtp.host == "smtp.example.com"
    assert smtp.calls == ["starttls", "login:bot", "quit"]
    message = smtp.messages[0]
    assert message["To"] == "pm@example.com, site@example.com"
    assert message.get_content().strip() == "body text"


def test_email_is_disabled_without_configuration() -> None:
    assert SmtpSettings.from_env({}) is None
    notifier = notifier_from_env({})
    assert isinstance(notifier, MultiNotifier)
    assert [type(n) for n in notifier.notifiers] == [LogNotifier]


def test_multi_notifier_survives_a_failing_notifier() -> None:
    class Broken:
        def send(self, subject: str, body: str) -> None:
            raise OSError("network down")

    log = LogNotifier()
    MultiNotifier([Broken(), log]).send("s", "b")
    assert log.sent == [("s", "b")]


def test_no_progress_message_mentions_site_and_report() -> None:
    subject, body = no_progress_message("A", "2026-04-13", 55.0, 0.993, 0.0, "out/r.html")
    assert "site A" in subject
    assert "55.0%" in body and "out/r.html" in body
