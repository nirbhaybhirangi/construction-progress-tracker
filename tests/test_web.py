"""Django app tests with the committed SYNTHETIC sample images."""

from __future__ import annotations

from pathlib import Path

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from cpt.notify import LogNotifier

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "synthetic_site_A"


@pytest.fixture(autouse=True)
def media_root(settings, tmp_path: Path) -> Path:
    settings.MEDIA_ROOT = tmp_path / "media"
    return settings.MEDIA_ROOT


@pytest.fixture
def notifier(monkeypatch: pytest.MonkeyPatch) -> LogNotifier:
    fake = LogNotifier()
    monkeypatch.setattr("tracker.services.get_notifier", lambda: fake)
    return fake


@pytest.fixture
def site(db):
    from tracker.models import Site

    return Site.objects.create(name="Site A", slug="site-a", location="synthetic")


def upload(client, site, filename: str, stage: str = "", when: str = "2026-01-05T10:00"):
    data = (SAMPLE / filename).read_bytes()
    return client.post(
        reverse("tracker:upload", args=[site.slug]),
        {
            "image": SimpleUploadedFile(filename, data, content_type="image/jpeg"),
            "stage": stage,
            "captured_at": when,
        },
    )


@pytest.mark.django_db
def test_site_list_and_create(client) -> None:
    response = client.post(reverse("tracker:site_list"), {"name": "Tower B", "slug": "tower-b"})
    assert response.status_code == 302
    page = client.get(reverse("tracker:site_list"))
    assert b"Tower B" in page.content


@pytest.mark.django_db
def test_upload_flow_creates_reports_and_timeline(client, site, notifier) -> None:
    from tracker.models import Capture, ProgressReport

    first = upload(client, site, "synthetic_01_foundation.jpg", "foundation", "2026-01-05T10:00")
    assert first.status_code == 302
    second = upload(client, site, "synthetic_02_framework.jpg", "framework", "2026-02-02T10:00")
    report = ProgressReport.objects.latest("id")
    assert second["Location"] == report.get_absolute_url()
    assert report.stage == "framework"
    assert report.percent > 15.0
    assert report.html_file and report.pdf_file and report.comparison_image
    assert Path(report.pdf_file.path).read_bytes().startswith(b"%PDF")

    detail = client.get(report.get_absolute_url())
    assert detail.status_code == 200
    assert b"R4 change-magnitude" in detail.content

    timeline = client.get(site.get_absolute_url())
    assert b"progress-chart" in timeline.content
    assert Capture.objects.filter(site=site).count() == 2
    assert notifier.sent == []


@pytest.mark.django_db
def test_blurred_upload_is_rejected_with_message(client, site) -> None:
    from tracker.models import Capture, ProgressReport

    response = upload(client, site, "synthetic_invalid_blurred.jpg", "brickwork")
    assert response.status_code == 400
    assert b"Please upload a clearer image" in response.content
    capture = Capture.objects.get()
    assert capture.decision == "rejected" and not capture.is_valid
    assert ProgressReport.objects.count() == 0


@pytest.mark.django_db
def test_no_progress_shows_previous_report_and_notifies(client, site, notifier) -> None:
    from tracker.models import ProgressReport

    upload(client, site, "synthetic_04_brickwork.jpg", "brickwork", "2026-03-30T10:00")
    previous = ProgressReport.objects.get()
    response = upload(client, site, "synthetic_05_brickwork_revisit.jpg", "", "2026-04-13T10:00")
    assert response.status_code == 302
    assert response["Location"] == previous.get_absolute_url()
    assert ProgressReport.objects.count() == 1
    assert len(notifier.sent) == 1
    assert "No progress detected" in notifier.sent[0][0]


@pytest.mark.django_db
def test_non_image_upload_is_rejected(client, site) -> None:
    response = client.post(
        reverse("tracker:upload", args=[site.slug]),
        {"image": SimpleUploadedFile("notes.txt", b"hello", content_type="text/plain")},
    )
    assert response.status_code == 400
    assert b"not a readable image" in response.content
