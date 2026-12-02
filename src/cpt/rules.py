"""Transparent rules engine that turns evidence into an approximate percent complete.

Evidence: the construction stage (manual, CNN classifier or carried forward), elements found by
the detector, and the change measured against the previous capture. Every rule that runs records
an explanation so the report can say exactly why a number was produced.

How the percentage is built (see ``configs/rules.yaml``):

* Each stage owns a share of the project (``share``); stages are consecutive bands on 0-100 %.
* A capture starts at the beginning of its stage band when the stage is new, otherwise at the
  previous capture's percentage.
* Within the band, credit is added for newly detected expected elements (``weights.new_elements``)
  and for the magnitude of visual change (``weights.change_magnitude``), both scaled by the share.
* The result is capped at the end of the band and never decreases between captures.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cpt import STAGES
from cpt.comparison import ComparisonMetrics
from cpt.config import RULES_FILE, find_config_dir, load_yaml

logger = logging.getLogger(__name__)


class StageRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    share: float = Field(gt=0, description="Percent of the whole project this stage represents.")
    expected_elements: list[str] = Field(default_factory=list)


class Weights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_elements: float = Field(0.4, ge=0, le=1)
    change_magnitude: float = Field(0.6, ge=0, le=1)

    @model_validator(mode="after")
    def _sum_at_most_one(self) -> Weights:
        if self.new_elements + self.change_magnitude > 1.0 + 1e-9:
            raise ValueError("weights.new_elements + weights.change_magnitude must be <= 1")
        return self


class ProgressDetection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_change_ratio: float = Field(
        0.01, ge=0, le=1, description="Changed area fraction needed to call it progress."
    )
    max_ssim: float = Field(
        0.98, ge=-1, le=1, description="SSIM must be at or below this to call it progress."
    )


def _default_stages() -> list[StageRule]:
    shares = {"foundation": 15, "framework": 25, "brickwork": 25, "plastering": 20, "finishing": 15}
    elements = {
        "foundation": ["slab", "rebar"],
        "framework": ["column", "slab", "scaffolding", "rebar"],
        "brickwork": ["wall", "brick", "column", "scaffolding"],
        "plastering": ["wall"],
        "finishing": ["wall"],
    }
    return [StageRule(name=s, share=shares[s], expected_elements=elements[s]) for s in STAGES]


class RulesConfig(BaseModel):
    """Rules loaded from ``rules.yaml``; defaults mirror the shipped file."""

    model_config = ConfigDict(extra="forbid")

    stages: list[StageRule] = Field(default_factory=_default_stages)
    weights: Weights = Field(default_factory=Weights)
    change_saturation: float = Field(
        0.25,
        gt=0,
        le=1,
        description="Changed-area fraction at which the change credit reaches its maximum. "
        "Depends on how much of the frame the building occupies.",
    )
    progress_detection: ProgressDetection = Field(default_factory=ProgressDetection)

    @model_validator(mode="after")
    def _check_stages(self) -> RulesConfig:
        names = [stage.name for stage in self.stages]
        if not names:
            raise ValueError("at least one stage is required")
        if len(set(names)) != len(names):
            raise ValueError(f"stage names must be unique, got {names}")
        total = sum(stage.share for stage in self.stages)
        if abs(total - 100.0) > 1e-6:
            raise ValueError(f"stage shares must add up to 100, got {total}")
        return self

    @property
    def stage_names(self) -> list[str]:
        return [stage.name for stage in self.stages]

    def index(self, stage: str) -> int:
        try:
            return self.stage_names.index(stage)
        except ValueError as exc:
            raise ValueError(
                f"Unknown stage {stage!r}; expected one of {self.stage_names}"
            ) from exc

    def band(self, stage: str) -> tuple[float, float]:
        """(start, end) percent of the stage band."""
        idx = self.index(stage)
        start = sum(s.share for s in self.stages[:idx])
        return start, start + self.stages[idx].share

    def rule_for(self, stage: str) -> StageRule:
        return self.stages[self.index(stage)]


def load_rules_config(config_dir: str | Path | None = None) -> RulesConfig:
    """Load ``rules.yaml`` from the config directory, or return the defaults."""
    directory = find_config_dir(config_dir)
    if directory is None or not (directory / RULES_FILE).is_file():
        logger.debug("No %s found; using built-in defaults", RULES_FILE)
        return RulesConfig()
    return RulesConfig.model_validate(load_yaml(directory / RULES_FILE))


# ------------------------------------------------------------------------------ evaluation ---


class RuleOutcome(BaseModel):
    """One rule and what it did."""

    rule: str
    fired: bool
    effect: str
    explanation: str


class ProgressEstimate(BaseModel):
    """Result of the rules engine for one capture."""

    stage: str | None
    stage_source: str
    percent: float | None
    previous_percent: float | None
    progress_detected: bool
    is_baseline: bool
    new_elements: list[str]
    rules: list[RuleOutcome]
    warnings: list[str]


@dataclass
class PreviousState:
    """What the engine needs to know about the previous accepted capture of the site."""

    stage: str | None
    percent: float | None
    elements: set[str] | None = field(default=None)


def _fmt(value: float) -> str:
    return f"{value:.1f}%"


class _RuleLog:
    """Collects rule outcomes and warnings while the engine runs."""

    def __init__(self) -> None:
        self.rules: list[RuleOutcome] = []
        self.warnings: list[str] = []

    def add(self, rule: str, fired: bool, effect: str, explanation: str) -> RuleOutcome:
        outcome = RuleOutcome(rule=rule, fired=fired, effect=effect, explanation=explanation)
        self.rules.append(outcome)
        return outcome


def evaluate_progress(
    *,
    stage: str | None,
    stage_source: str,
    previous: PreviousState | None,
    metrics: ComparisonMetrics | None,
    detected_elements: set[str] | None,
    config: RulesConfig | None = None,
) -> ProgressEstimate:
    """Apply the rules to one capture.

    ``stage_source`` describes where ``stage`` came from ("manual", "classifier", ...).
    ``previous`` is ``None`` for the first capture of a site; ``metrics`` is ``None`` then too.
    ``detected_elements`` is ``None`` when no detector is configured.
    """
    cfg = config or RulesConfig()
    log = _RuleLog()
    prev_stage = previous.stage if previous else None
    prev_percent = previous.percent if previous else None
    prev_elements = (previous.elements if previous else None) or set()
    is_baseline = previous is None

    # R0: where the stage comes from.
    if stage is None and prev_stage is not None:
        stage, stage_source = prev_stage, "carried forward"
        log.warnings.append(
            "No stage was supplied and no classifier is loaded; the previous stage "
            f"'{prev_stage}' was carried forward."
        )
        log.add(
            "R0 stage-source",
            True,
            f"stage = {stage}",
            "Carried forward from the previous capture.",
        )
    elif stage is None:
        log.add(
            "R0 stage-source",
            False,
            "no percentage",
            "Comparison-only mode: no stage "
            "supplied, no classifier weights and no earlier stage to carry forward.",
        )
    else:
        cfg.index(stage)  # raises ValueError on an unknown stage
        log.add(
            "R0 stage-source", True, f"stage = {stage}", f"Stage '{stage}' from {stage_source}."
        )

    # R1: significant visual change against the previous capture.
    significant_change = False
    if metrics is not None:
        det = cfg.progress_detection
        significant_change = (
            metrics.change_ratio >= det.min_change_ratio and metrics.ssim <= det.max_ssim
        )
        verdict = "significant change" if significant_change else "no significant change"
        log.add(
            "R1 visual-change",
            significant_change,
            f"{metrics.change_ratio:.1%} of area changed",
            f"SSIM {metrics.ssim:.3f} (progress needs <= {det.max_ssim}) and changed area "
            f"{metrics.change_ratio:.1%} (needs >= {det.min_change_ratio:.0%}): {verdict}.",
        )

    # R2: stage order foundation -> framework -> brickwork -> plastering -> finishing.
    stage_advanced = False
    if stage is not None and prev_stage is not None and stage_source != "carried forward":
        step = cfg.index(stage) - cfg.index(prev_stage)
        if step > 0:
            stage_advanced = True
            log.add(
                "R2 stage-order",
                True,
                f"+{step} stage(s)",
                f"Stage advanced {prev_stage} -> {stage}.",
            )
            if step > 1:
                log.warnings.append(
                    f"Stage jumped {step} steps ({prev_stage} -> {stage}); check the stage label "
                    "or whether captures are missing."
                )
        elif step < 0:
            log.warnings.append(
                f"Stage order violation: '{stage}' comes before the previous stage "
                f"'{prev_stage}'. The previous stage is kept."
            )
            log.add(
                "R2 stage-order",
                True,
                "stage kept",
                f"'{stage}' is earlier than '{prev_stage}'; construction does not move backwards.",
            )
            stage = prev_stage
        else:
            log.add("R2 stage-order", False, "same stage", f"Still in stage '{stage}'.")

    # R3: newly detected elements that the stage expects.
    weight_elements = cfg.weights.new_elements
    weight_change = cfg.weights.change_magnitude
    new_elements: list[str] = []
    element_fraction = 0.0
    element_rule: RuleOutcome | None = None
    if detected_elements is None:
        weight_change += weight_elements
        weight_elements = 0.0
        log.add(
            "R3 new-elements",
            False,
            "skipped",
            "No element detector loaded; its weight was given to the change-magnitude rule.",
        )
    elif stage is not None:
        expected = cfg.rule_for(stage).expected_elements
        new_elements = sorted((detected_elements & set(expected)) - prev_elements)
        element_fraction = len(new_elements) / len(expected) if expected else 0.0
        element_rule = log.add(
            "R3 new-elements",
            bool(new_elements),
            f"{len(new_elements)}/{len(expected)} expected",
            f"Expected for {stage}: {', '.join(expected) or '-'}; newly detected: "
            f"{', '.join(new_elements) or 'none'}.",
        )

    progress_detected = is_baseline or stage_advanced or bool(new_elements) or significant_change

    # R4 + R5: percentage within the stage band.
    percent: float | None = prev_percent
    if stage is not None:
        percent = _percent_in_band(
            cfg,
            log,
            stage=stage,
            prev_stage=prev_stage,
            prev_percent=prev_percent,
            change_ratio=metrics.change_ratio if metrics and significant_change else 0.0,
            weight_change=weight_change,
            element_credit=weight_elements * element_fraction * cfg.rule_for(stage).share,
            element_rule=element_rule,
            progress_detected=progress_detected,
        )

    # R6: the decision from the paper's flow chart.
    if is_baseline:
        log.add(
            "R6 decision",
            True,
            "baseline report",
            "First accepted capture of this site: a baseline report is generated.",
        )
    elif progress_detected:
        log.add("R6 decision", True, "report", "Progress detected: a new report is generated.")
    else:
        log.add(
            "R6 decision",
            False,
            "notify",
            "No progress detected: the previous report stays "
            "current and stakeholders are notified.",
        )
    if stage_advanced and metrics is not None and not significant_change:
        log.warnings.append(
            "The stage advanced but little visual change was measured; check that the photo "
            "shows the same area as the previous capture."
        )

    return ProgressEstimate(
        stage=stage,
        stage_source=stage_source if stage is not None else "none",
        percent=percent,
        previous_percent=prev_percent,
        progress_detected=progress_detected,
        is_baseline=is_baseline,
        new_elements=new_elements,
        rules=log.rules,
        warnings=log.warnings,
    )


def _percent_in_band(
    cfg: RulesConfig,
    log: _RuleLog,
    *,
    stage: str,
    prev_stage: str | None,
    prev_percent: float | None,
    change_ratio: float,
    weight_change: float,
    element_credit: float,
    element_rule: RuleOutcome | None,
    progress_detected: bool,
) -> float:
    """R4 (change credit) and R5 (band placement, cap and monotonicity)."""
    start, end = cfg.band(stage)
    share = cfg.rule_for(stage).share
    same_stage = prev_stage == stage and prev_percent is not None
    base = prev_percent if same_stage and prev_percent is not None else start

    if element_rule is not None and element_credit > 0:
        element_rule.effect += f", +{_fmt(element_credit)}"

    change_credit = 0.0
    if change_ratio > 0:
        magnitude = min(change_ratio / cfg.change_saturation, 1.0)
        change_credit = weight_change * magnitude * share
        log.add(
            "R4 change-magnitude",
            True,
            f"+{_fmt(change_credit)}",
            f"Changed area {change_ratio:.1%} is {magnitude:.0%} of the saturation level "
            f"({cfg.change_saturation:.0%}); credit = {weight_change:.2f} x {magnitude:.2f} x "
            f"{share:g}% stage share.",
        )

    if not progress_detected:
        estimate = prev_percent if prev_percent is not None else start
        log.add(
            "R5 stage-band",
            True,
            _fmt(estimate),
            "No progress detected; the previous estimate is kept.",
        )
        return round(estimate, 1)

    origin = (
        f"the previous estimate {_fmt(base)}" if same_stage else f"the band start {_fmt(start)}"
    )
    raw = base + element_credit + change_credit
    estimate = min(raw, end)
    explanation = (
        f"Stage '{stage}' covers {_fmt(start)}-{_fmt(end)}; started from {origin} and added "
        f"{_fmt(element_credit + change_credit)}."
    )
    if raw > end:
        explanation += f" Capped at the end of the band ({_fmt(end)})."
    if prev_percent is not None and estimate < prev_percent:
        estimate = prev_percent
        explanation += f" Kept at the previous {_fmt(prev_percent)} (never decreases)."
    log.add("R5 stage-band", True, _fmt(estimate), explanation)
    return round(estimate, 1)
