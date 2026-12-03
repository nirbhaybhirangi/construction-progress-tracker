from __future__ import annotations

from django.contrib import messages
from django.http import HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render

from cpt.preprocessing import ImageLoadError

from . import services
from .forms import SiteForm, UploadForm
from .models import ProgressReport, Site


def site_list(request: HttpRequest) -> HttpResponse:
    form = SiteForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        site = form.save()
        messages.success(request, f"Site '{site.name}' created.")
        return redirect(site)
    return render(request, "tracker/site_list.html", {"sites": Site.objects.all(), "form": form})


def site_detail(request: HttpRequest, slug: str) -> HttpResponse:
    site = get_object_or_404(Site, slug=slug)
    captures = site.captures.select_related("report").order_by("-captured_at", "-id")
    accepted = site.captures.exclude(decision="rejected").exclude(percent=None)
    chart = {
        "labels": [c.captured_at.strftime("%Y-%m-%d") for c in accepted],
        "percent": [c.percent for c in accepted],
    }
    context = {
        "site": site,
        "captures": captures,
        "chart": chart,
        "latest": site.latest_report,
        "mode": services.get_pipeline().mode,
    }
    return render(request, "tracker/site_detail.html", context)


def upload(request: HttpRequest, slug: str) -> HttpResponse:
    site = get_object_or_404(Site, slug=slug)
    form = UploadForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        uploaded = form.cleaned_data["image"]
        try:
            outcome = services.process_upload(
                site,
                uploaded.name,
                uploaded.read(),
                form.cleaned_data["stage"],
                form.cleaned_data["captured_at"],
            )
        except ImageLoadError:
            form.add_error("image", "This file is not a readable image.")
        else:
            capture = outcome.capture
            if capture.decision == "rejected":
                form.add_error("image", capture.message)
            elif capture.decision == "no_progress":
                messages.warning(
                    request,
                    "No progress detected since the previous capture. Showing the previous "
                    "report; stakeholders have been notified.",
                )
                return redirect(outcome.report or site)
            else:
                messages.success(request, capture.message)
                return redirect(outcome.report)
    status = 400 if form.errors else 200
    return render(request, "tracker/upload.html", {"site": site, "form": form}, status=status)


def report_detail(request: HttpRequest, pk: int) -> HttpResponse:
    report = get_object_or_404(ProgressReport.objects.select_related("site", "capture"), pk=pk)
    return render(request, "tracker/report_detail.html", {"report": report, "site": report.site})
