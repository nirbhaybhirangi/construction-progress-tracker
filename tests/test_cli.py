from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cpt.cli import app
from cpt.preprocessing import save_image

runner = CliRunner()


@pytest.fixture
def files(images: dict[str, np.ndarray], tmp_path: Path) -> dict[str, Path]:
    names = ["01_foundation", "02_framework", "04_brickwork", "05_brickwork_revisit"]
    names += ["invalid_blurred"]
    return {n: save_image(tmp_path / "in" / f"synthetic_{n}.jpg", images[n]) for n in names}


def test_validate_exit_codes(files: dict[str, Path]) -> None:
    ok = runner.invoke(app, ["validate", str(files["02_framework"])])
    assert ok.exit_code == 0 and "VALID" in ok.output
    bad = runner.invoke(app, ["validate", str(files["invalid_blurred"])])
    assert bad.exit_code == 1
    assert "Please upload a clearer image" in bad.output


def test_validate_missing_file_is_a_usage_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["validate", str(tmp_path / "nope.jpg")])
    assert result.exit_code == 2


def test_compare_writes_outputs(files: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "cmp"
    result = runner.invoke(
        app, ["compare", str(files["01_foundation"]), str(files["02_framework"]), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "SSIM" in result.output
    for name in ("aligned.jpg", "heatmap.jpg", "comparison.jpg", "metrics.json"):
        assert (out / name).is_file()
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["alignment_method"] == "orb_ransac"


def test_assess_sequence_with_history(files: dict[str, Path], tmp_path: Path) -> None:
    store = tmp_path / "sites"

    def run(key: str, *extra: str):
        return runner.invoke(
            app,
            ["assess", "--site", "A", "--image", str(files[key]), "--store", str(store), *extra],
        )

    first = run("01_foundation", "--stage", "foundation")
    assert first.exit_code == 0 and "[baseline]" in first.output
    second = run("04_brickwork", "--stage", "brickwork")
    assert "[progress]" in second.output
    rejected = run("invalid_blurred")
    assert rejected.exit_code == 1 and "[rejected]" in rejected.output
    revisit = run("05_brickwork_revisit")
    assert "[no_progress]" in revisit.output
    assert "carried forward" in revisit.output
    assert "report:" in revisit.output  # previous report is shown

    history = json.loads((store / "A" / "history.json").read_text(encoding="utf-8"))
    assert [r["decision"] for r in history] == ["baseline", "progress", "rejected", "no_progress"]
    assert (store / "A" / history[1]["report_dir"] / "report.pdf").is_file()


def test_assess_rejects_unknown_stage(files: dict[str, Path], tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "assess",
            "--site",
            "A",
            "--image",
            str(files["01_foundation"]),
            "--stage",
            "roofing",
            "--store",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 2


def test_demo_renders_sequence_when_sample_folder_is_missing(tmp_path: Path) -> None:
    out = tmp_path / "demo"
    result = runner.invoke(
        app, ["demo", "--out", str(out), "--sample-dir", str(tmp_path / "missing")]
    )
    assert result.exit_code == 0, result.output
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    decisions = [row["decision"] for row in summary]
    assert decisions.count("rejected") == 2
    assert decisions.count("no_progress") == 1
    assert decisions[0] == "baseline"
    percents = [row["percent"] for row in summary if row["percent"] is not None]
    assert percents == sorted(percents)  # never decreases
    assert "SYNTHETIC" in result.output
