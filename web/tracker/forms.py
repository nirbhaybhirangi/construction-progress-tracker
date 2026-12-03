from django import forms
from django.utils import timezone

from .models import STAGE_CHOICES, Site


class SiteForm(forms.ModelForm):
    class Meta:
        model = Site
        fields = ["name", "slug", "location"]
        help_texts = {"slug": "Short identifier used in URLs, e.g. site-a."}


class UploadForm(forms.Form):
    image = forms.FileField(help_text="JPEG or PNG photo of the site.")
    stage = forms.ChoiceField(
        choices=[("", "Unknown (use classifier or previous stage)"), *STAGE_CHOICES],
        required=False,
        help_text="Optional. Needed for a percentage when no classifier weights are loaded.",
    )
    captured_at = forms.DateTimeField(
        required=False,
        widget=forms.DateTimeInput(attrs={"type": "datetime-local"}),
        help_text="When the photo was taken (default: now).",
    )

    def clean_captured_at(self):
        return self.cleaned_data.get("captured_at") or timezone.now()
