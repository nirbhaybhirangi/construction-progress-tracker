from django.contrib import admin

from .models import Capture, ProgressReport, Site


@admin.register(Site)
class SiteAdmin(admin.ModelAdmin):
    list_display = ("name", "slug", "location", "created_at")
    prepopulated_fields = {"slug": ("name",)}


@admin.register(Capture)
class CaptureAdmin(admin.ModelAdmin):
    list_display = ("site", "captured_at", "stage", "decision", "percent")
    list_filter = ("site", "decision", "stage")


@admin.register(ProgressReport)
class ProgressReportAdmin(admin.ModelAdmin):
    list_display = ("site", "capture", "stage", "percent", "created_at")
    list_filter = ("site",)
