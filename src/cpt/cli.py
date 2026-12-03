"""Command line interface: ``cpt validate | compare | assess | demo``."""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from cpt.comparison import compare_images
from cpt.config import load_pipeline_config
from cpt.history import SiteHistory
from cpt.notify import notifier_from_env
from cpt.preprocessing import ImageLoadError, load_image, save_image, validate_image
from cpt.service import assess_file, build_pipeline
from cpt.synthetic import generate_sequence, read_manifest

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Construction progress tracking: validation, comparison, rules and reports.",
)

ConfigDir = Annotated[
    Path | None, typer.Option("--config-dir", help="folder with pipeline.yaml and rules.yaml")
]
SYNTHETIC_NOTE = (
    "SYNTHETIC demo data rendered procedurally; it demonstrates the pipeline, not accuracy."
)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )


def _load(path: Path):
    try:
        return load_image(path)
    except ImageLoadError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def validate(
    image: Path,
    config_dir: ConfigDir = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Check blur (variance of the Laplacian) and brightness. Exit code 1 when rejected."""
    _setup_logging(verbose)
    result = validate_image(_load(image), load_pipeline_config(config_dir).validation)
    typer.echo(f"{image.name}: {'VALID' if result.valid else 'REJECTED'}")
    typer.echo(
        f"  Laplacian variance {result.blur_variance:.1f} (threshold {result.blur_threshold})"
    )
    low, high = result.brightness_range
    typer.echo(f"  mean brightness    {result.mean_brightness:.1f} (accepted {low:g}-{high:g})")
    if not result.valid:
        typer.echo(f"  {result.message}")
        raise typer.Exit(code=1)


@app.command()
def compare(
    previous: Path,
    current: Path,
    out: Annotated[Path, typer.Option("--out", help="output folder")] = Path("out/compare"),
    config_dir: ConfigDir = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Align CURRENT onto PREVIOUS and report SSIM, edge density and changed regions."""
    _setup_logging(verbose)
    comparison = compare_images(
        _load(previous), _load(current), load_pipeline_config(config_dir).comparison
    )
    m = comparison.metrics
    out.mkdir(parents=True, exist_ok=True)
    save_image(out / "aligned.jpg", comparison.aligned)
    save_image(out / "heatmap.jpg", comparison.heatmap())
    save_image(out / "comparison.jpg", comparison.panel())
    (out / "metrics.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")
    typer.echo(f"alignment      {m.alignment_method} ({m.alignment_inliers} inliers)")
    if m.alignment_warning:
        typer.echo(f"warning        {m.alignment_warning}")
    typer.echo(f"SSIM           {m.ssim:.4f}")
    typer.echo(f"changed area   {m.change_ratio:.2%} in {len(m.changed_regions)} regions")
    typer.echo(
        f"edge density   {m.edge_density_previous:.4f} -> {m.edge_density_current:.4f} "
        f"({m.edge_density_change:+.4f})"
    )
    typer.echo(f"template cells {m.template_cells_changed}/{m.template_cells_total} changed")
    typer.echo(f"wrote {out / 'comparison.jpg'}, heatmap.jpg, aligned.jpg, metrics.json")


@app.command()
def assess(
    site: Annotated[str, typer.Option("--site", help="site identifier")],
    image: Annotated[Path, typer.Option("--image", help="new capture")],
    stage: Annotated[
        str | None, typer.Option("--stage", help="manual stage, e.g. brickwork")
    ] = None,
    captured_at: Annotated[
        datetime | None, typer.Option("--captured-at", help="capture time (default: now)")
    ] = None,
    store: Annotated[Path, typer.Option("--store", help="site history folder")] = Path("out/sites"),
    classifier_weights: Annotated[Path | None, typer.Option(help="stage classifier .pt")] = None,
    detector_weights: Annotated[Path | None, typer.Option(help="YOLOv8 weights .pt")] = None,
    config_dir: ConfigDir = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Full pipeline for one capture: validate, compare with the previous capture, rules, report."""
    _setup_logging(verbose)
    pipeline = build_pipeline(config_dir, classifier_weights, detector_weights)
    history = SiteHistory(store, site)
    try:
        stored = assess_file(
            history, pipeline, image, notifier_from_env(), stage, captured_at=captured_at
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    result = stored.record.result
    typer.echo(f"[{result.decision}] {result.message}")
    if result.estimate is not None:
        e = result.estimate
        percent = "n/a" if e.percent is None else f"{e.percent:.1f}%"
        typer.echo(f"stage {e.stage or 'unknown'} ({e.stage_source}), completion {percent}")
        for warning in e.warnings:
            typer.echo(f"warning: {warning}")
    if stored.shown_report:
        typer.echo(f"report: {stored.shown_report}")
    if result.decision == "rejected":
        raise typer.Exit(code=1)


@app.command()
def demo(
    out: Annotated[Path, typer.Option("--out", help="output folder")] = Path("out/demo"),
    sample_dir: Annotated[
        Path, typer.Option("--sample-dir", help="synthetic sequence with manifest.csv")
    ] = Path("data/sample/synthetic_site_A"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run the whole pipeline offline on the SYNTHETIC site A sequence."""
    _setup_logging(verbose)
    if not (sample_dir / "manifest.csv").is_file():
        sample_dir = out / "synthetic_site_A"
        typer.echo(f"Sample folder not found; rendering the synthetic sequence to {sample_dir}")
        generate_sequence(sample_dir)
    store = out / "sites"
    if (store / "A").exists():
        shutil.rmtree(store / "A")
    history = SiteHistory(store, "A")
    pipeline = build_pipeline()
    notifier = notifier_from_env()
    rows = sorted(read_manifest(sample_dir), key=lambda r: r["captured_at"])
    summary = []
    for row in rows:
        stored = assess_file(
            history,
            pipeline,
            sample_dir / row["filename"],
            notifier,
            manual_stage=row["stage"],
            captured_at=datetime.fromisoformat(row["captured_at"]),
            data_note=SYNTHETIC_NOTE,
        )
        r = stored.record.result
        m, e = r.comparison, r.estimate
        summary.append(
            {
                "image": row["filename"],
                "captured_at": row["captured_at"],
                "stage_label": row["stage"],
                "valid": r.validation.valid,
                "laplacian_variance": r.validation.blur_variance,
                "mean_brightness": r.validation.mean_brightness,
                "alignment": f"{m.alignment_method} ({m.alignment_inliers})" if m else None,
                "ssim": m.ssim if m else None,
                "change_ratio": m.change_ratio if m else None,
                "edge_density_change": m.edge_density_change if m else None,
                "template_cells_changed": (
                    f"{m.template_cells_changed}/{m.template_cells_total}" if m else None
                ),
                "decision": r.decision,
                "percent": e.percent if e else None,
                "report": str(stored.shown_report) if stored.shown_report else None,
            }
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "| capture | stage label | valid | Var(Lap) | brightness | SSIM | changed area "
        "| edge density change | decision | completion |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['image']} | {s['stage_label']} | {'yes' if s['valid'] else 'no'} "
            f"| {s['laplacian_variance']:.1f} | {s['mean_brightness']:.1f} "
            f"| {_fmt(s['ssim'], '.4f')} | {_fmt(s['change_ratio'], '.2%')} "
            f"| {_fmt(s['edge_density_change'], '+.4f')} | {s['decision']} "
            f"| {_fmt(s['percent'], '.1f')}{'%' if s['percent'] is not None else ''} |"
        )
    table = "\n".join(lines)
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    typer.echo(f"SYNTHETIC demo, site A, pipeline mode: {pipeline.mode}\n")
    typer.echo(table)
    typer.echo(f"\nReports and history: {history.root}\nSummary: {out / 'summary.md'}")


def _fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


if __name__ == "__main__":  # pragma: no cover
    app()
