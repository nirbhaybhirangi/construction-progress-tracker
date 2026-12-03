"""File-based site history used by the CLI (the Django app keeps the same data in its database).

Layout::

    <store>/<site_id>/history.json
    <store>/<site_id>/captures/<n>_<image name>
    <store>/<site_id>/reports/<n>_<date>/report.html|report.pdf|comparison.jpg|...
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from cpt.pipeline import AssessmentResult, PreviousCapture
from cpt.preprocessing import load_image
from cpt.rules import PreviousState

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(value: str) -> str:
    """File-system safe version of a site id or file name."""
    cleaned = _SAFE.sub("_", value).strip("._")
    if not cleaned:
        raise ValueError(f"Invalid name: {value!r}")
    return cleaned


class CaptureRecord(BaseModel):
    index: int
    image: str  # relative to the site folder
    captured_at: datetime
    decision: str
    stage: str | None = None
    percent: float | None = None
    elements: list[str] | None = None
    report_dir: str | None = None  # relative to the site folder
    result: AssessmentResult


class SiteHistory:
    """Captures and reports of one site, persisted as JSON."""

    def __init__(self, store: str | Path, site_id: str) -> None:
        self.site_id = site_id
        self.root = Path(store) / safe_name(site_id)
        self.records: list[CaptureRecord] = []
        path = self.root / "history.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.records = [CaptureRecord.model_validate(item) for item in data]

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = [record.model_dump(mode="json") for record in self.records]
        (self.root / "history.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @property
    def next_index(self) -> int:
        return len(self.records) + 1

    def last_accepted(self) -> CaptureRecord | None:
        accepted = [r for r in self.records if r.decision != "rejected"]
        return accepted[-1] if accepted else None

    def last_report(self) -> CaptureRecord | None:
        reported = [r for r in self.records if r.report_dir]
        return reported[-1] if reported else None

    def report_path(self, record: CaptureRecord | None) -> Path | None:
        if record is None or record.report_dir is None:
            return None
        return self.root / record.report_dir / "report.html"

    def previous_capture(self) -> PreviousCapture | None:
        """The last accepted capture, loaded for comparison."""
        record = self.last_accepted()
        if record is None:
            return None
        report = self.report_path(self.last_report())
        return PreviousCapture(
            image=load_image(self.root / record.image),
            state=PreviousState(
                stage=record.stage,
                percent=record.percent,
                elements=set(record.elements) if record.elements is not None else None,
            ),
            captured_at=record.captured_at,
            report_path=str(report) if report else None,
        )

    def store_image(self, source: Path) -> str:
        """Copy the uploaded image into the site folder; returns the relative path."""
        relative = Path("captures") / f"{self.next_index:03d}_{safe_name(source.name)}"
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return relative.as_posix()

    def report_dir_for(self, captured_at: datetime) -> str:
        return (Path("reports") / f"{self.next_index:03d}_{captured_at:%Y%m%d}").as_posix()

    def add(self, result: AssessmentResult, image: str, report_dir: str | None) -> CaptureRecord:
        estimate = result.estimate
        # Elements seen before are remembered, so a detector miss followed by a re-detection is
        # not counted as new work.
        last = self.last_accepted()
        elements = set(last.elements) if last and last.elements is not None else None
        if result.detections is not None:
            elements = (elements or set()) | {d.label for d in result.detections}
        record = CaptureRecord(
            index=self.next_index,
            image=image,
            captured_at=result.captured_at,
            decision=result.decision,
            stage=estimate.stage if estimate else None,
            percent=estimate.percent if estimate else None,
            elements=sorted(elements) if elements is not None else None,
            report_dir=report_dir,
            result=result,
        )
        self.records.append(record)
        self.save()
        return record
