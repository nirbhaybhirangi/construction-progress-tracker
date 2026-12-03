from __future__ import annotations

from django.db import models
from django.urls import reverse
from django.utils import timezone

from cpt import STAGES

STAGE_CHOICES = [(s, s.capitalize()) for s in STAGES]
DECISION_CHOICES = [
    ("rejected", "Rejected (validation)"),
    ("baseline", "Baseline"),
    ("progress", "Progress detected"),
    ("no_progress", "No progress"),
]


def capture_upload_path(instance: Capture, filename: str) -> str:
    return f"captures/{instance.site.slug}/{timezone.now():%Y%m%d%H%M%S}_{filename}"


class Site(models.Model):
    name = models.CharField(max_length=120, unique=True)
    slug = models.SlugField(max_length=120, unique=True)
    location = models.CharField(max_length=200, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name"]

    def __str__(self) -> str:
        return self.name

    def get_absolute_url(self) -> str:
        return reverse("tracker:site_detail", args=[self.slug])

    @property
    def latest_report(self) -> ProgressReport | None:
        return self.reports.order_by("-capture__captured_at", "-id").first()


class Capture(models.Model):
    """One uploaded image and the outcome of the pipeline for it."""

    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="captures")
    image = models.FileField(upload_to=capture_upload_path)
    captured_at = models.DateTimeField(default=timezone.now)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    stage = models.CharField(max_length=20, blank=True)
    stage_source = models.CharField(max_length=40, blank=True)
    is_valid = models.BooleanField(default=False)
    validation = models.JSONField(default=dict)
    decision = models.CharField(max_length=20, choices=DECISION_CHOICES)
    message = models.TextField(blank=True)
    percent = models.FloatField(null=True, blank=True)
    elements = models.JSONField(null=True, blank=True)
    change_metrics = models.JSONField(null=True, blank=True)

    class Meta:
        ordering = ["captured_at", "id"]

    def __str__(self) -> str:
        return f"{self.site} @ {self.captured_at:%Y-%m-%d %H:%M} ({self.decision})"


class ProgressReport(models.Model):
    """Generated when progress is detected (or for the baseline capture)."""

    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="reports")
    capture = models.OneToOneField(Capture, on_delete=models.CASCADE, related_name="report")
    percent = models.FloatField(null=True, blank=True)
    stage = models.CharField(max_length=20, blank=True)
    progress_detected = models.BooleanField(default=True)
    rules = models.JSONField(default=list)
    warnings = models.JSONField(default=list)
    change_metrics = models.JSONField(null=True, blank=True)
    html_file = models.FileField(upload_to="reports/")
    pdf_file = models.FileField(upload_to="reports/")
    comparison_image = models.FileField(upload_to="reports/", blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Report {self.pk} for {self.site}"

    def get_absolute_url(self) -> str:
        return reverse("tracker:report_detail", args=[self.pk])
