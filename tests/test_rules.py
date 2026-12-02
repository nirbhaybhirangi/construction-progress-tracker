from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from cpt.comparison import ComparisonMetrics
from cpt.config import load_yaml
from cpt.rules import PreviousState, RulesConfig, evaluate_progress, load_rules_config


def metrics(change_ratio: float, ssim: float) -> ComparisonMetrics:
    return ComparisonMetrics(
        alignment_method="orb_ransac",
        alignment_inliers=500,
        alignment_warning=None,
        ssim=ssim,
        change_ratio=change_ratio,
        edge_density_previous=0.05,
        edge_density_current=0.06,
        edge_density_change=0.01,
        changed_regions=[],
        template_cells_changed=0,
        template_cells_total=48,
        template_cells=[],
    )


def fired(estimate, rule_prefix: str) -> bool:
    return any(r.rule.startswith(rule_prefix) and r.fired for r in estimate.rules)


def test_shipped_rules_yaml_matches_defaults(config_dir: Path) -> None:
    assert RulesConfig.model_validate(load_yaml(config_dir / "rules.yaml")) == RulesConfig()
    assert load_rules_config(config_dir) == RulesConfig()


def test_stage_bands_are_consecutive() -> None:
    cfg = RulesConfig()
    assert cfg.band("foundation") == (0, 15)
    assert cfg.band("framework") == (15, 40)
    assert cfg.band("finishing") == (85, 100)


def test_shares_must_sum_to_100() -> None:
    with pytest.raises(ValidationError, match="add up to 100"):
        RulesConfig(stages=[{"name": "a", "share": 50}, {"name": "b", "share": 40}])


def test_weights_must_not_exceed_one() -> None:
    with pytest.raises(ValidationError, match="<= 1"):
        RulesConfig(weights={"new_elements": 0.7, "change_magnitude": 0.6})


def test_baseline_capture_starts_at_band_start() -> None:
    estimate = evaluate_progress(
        stage="framework",
        stage_source="manual",
        previous=None,
        metrics=None,
        detected_elements=None,
    )
    assert estimate.is_baseline and estimate.progress_detected
    assert estimate.percent == 15.0
    assert fired(estimate, "R6")


def test_stage_advance_with_change_adds_change_credit() -> None:
    estimate = evaluate_progress(
        stage="brickwork",
        stage_source="manual",
        previous=PreviousState(stage="framework", percent=30.0),
        metrics=metrics(change_ratio=0.125, ssim=0.9),
        detected_elements=None,
    )
    # band 40-65, share 25; no detector -> change weight 1.0; magnitude 0.125 / 0.25 = 0.5
    assert estimate.percent == pytest.approx(40 + 1.0 * 0.5 * 25)
    assert fired(estimate, "R2") and fired(estimate, "R4")
    assert any("No element detector" in r.explanation for r in estimate.rules)


def test_same_stage_accumulates_and_is_capped_at_band_end() -> None:
    estimate = evaluate_progress(
        stage="brickwork",
        stage_source="manual",
        previous=PreviousState(stage="brickwork", percent=60.0),
        metrics=metrics(change_ratio=0.5, ssim=0.8),
        detected_elements=None,
    )
    assert estimate.percent == 65.0
    assert any("Capped" in r.explanation for r in estimate.rules)


def test_no_change_means_no_progress_and_previous_percent_kept() -> None:
    estimate = evaluate_progress(
        stage="brickwork",
        stage_source="manual",
        previous=PreviousState(stage="brickwork", percent=55.0),
        metrics=metrics(change_ratio=0.0, ssim=0.995),
        detected_elements=None,
    )
    assert not estimate.progress_detected
    assert estimate.percent == 55.0
    decision = next(r for r in estimate.rules if r.rule.startswith("R6"))
    assert decision.effect == "notify"


def test_new_elements_add_credit_and_count_as_progress() -> None:
    estimate = evaluate_progress(
        stage="framework",
        stage_source="manual",
        previous=PreviousState(stage="framework", percent=20.0, elements={"slab"}),
        metrics=metrics(change_ratio=0.0, ssim=0.99),
        detected_elements={"slab", "column", "scaffolding", "person"},
    )
    assert estimate.progress_detected
    assert estimate.new_elements == ["column", "scaffolding"]
    # 2 of 4 expected elements are new: 0.4 * 0.5 * 25 = 5 points
    assert estimate.percent == pytest.approx(25.0)


def test_stage_regression_is_flagged_and_percent_never_drops() -> None:
    estimate = evaluate_progress(
        stage="framework",
        stage_source="classifier",
        previous=PreviousState(stage="plastering", percent=70.0),
        metrics=metrics(change_ratio=0.02, ssim=0.97),
        detected_elements=None,
    )
    assert estimate.stage == "plastering"
    assert any("order violation" in w for w in estimate.warnings)
    assert estimate.percent >= 70.0


def test_stage_is_carried_forward_when_missing() -> None:
    estimate = evaluate_progress(
        stage=None,
        stage_source="none",
        previous=PreviousState(stage="plastering", percent=70.0),
        metrics=metrics(change_ratio=0.05, ssim=0.9),
        detected_elements=None,
    )
    assert estimate.stage == "plastering"
    assert estimate.stage_source == "carried forward"
    assert estimate.warnings


def test_comparison_only_mode_has_no_percentage() -> None:
    estimate = evaluate_progress(
        stage=None,
        stage_source="none",
        previous=PreviousState(stage=None, percent=None),
        metrics=metrics(change_ratio=0.05, ssim=0.9),
        detected_elements=None,
    )
    assert estimate.percent is None
    assert estimate.progress_detected
    assert any("Comparison-only" in r.explanation for r in estimate.rules)


def test_unknown_stage_raises() -> None:
    with pytest.raises(ValueError, match="Unknown stage"):
        evaluate_progress(
            stage="demolition",
            stage_source="manual",
            previous=None,
            metrics=None,
            detected_elements=None,
        )
