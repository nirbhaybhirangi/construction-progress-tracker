"""Configuration models and loaders.

Every threshold used by the pipeline lives in a pydantic model with a documented default, so the
library works without any config file. ``configs/pipeline.yaml`` and ``configs/rules.yaml`` in the
repository mirror these defaults and can be edited (or pointed to with ``CPT_CONFIG_DIR``).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

CONFIG_DIR_ENV = "CPT_CONFIG_DIR"
PIPELINE_FILE = "pipeline.yaml"
RULES_FILE = "rules.yaml"


class ValidationConfig(BaseModel):
    """Thresholds for the upload validation step (paper eqs. 2-4)."""

    model_config = ConfigDict(extra="forbid")

    input_size: tuple[int, int] = Field(
        (224, 224), description="(width, height) the CNN expects; images are resized to this."
    )
    analysis_width: int = Field(
        640,
        description="Quality checks run on a copy resized to this width, so the blur threshold "
        "does not depend on the camera resolution.",
    )
    blur_threshold: float = Field(
        100.0, description="T in eq. (4): reject when Var(Laplacian(I)) < T."
    )
    brightness_low: float = Field(40.0, description="Reject when mean grey level is below this.")
    brightness_high: float = Field(220.0, description="Reject when mean grey level is above this.")


class ComparisonConfig(BaseModel):
    """Parameters of the rule-based comparison with the previous capture."""

    model_config = ConfigDict(extra="forbid")

    work_width: int = Field(640, description="Both images are resized to this width first.")
    orb_features: int = Field(3000, description="Maximum ORB keypoints per image.")
    match_ratio: float = Field(0.75, description="Lowe ratio test for ORB matches.")
    min_inliers: int = Field(25, description="Minimum RANSAC inliers to accept a homography.")
    ransac_reproj_threshold: float = Field(4.0, description="RANSAC reprojection error (px).")
    ecc_iterations: int = Field(100, description="Iterations for the ECC fallback alignment.")
    pre_blur_sigma: float = Field(1.0, description="Gaussian blur before SSIM to suppress noise.")
    ssim_window_size: int = Field(11, description="Gaussian window size for SSIM (eq. 5).")
    ssim_sigma: float = Field(1.5, description="Gaussian window sigma for SSIM (eq. 5).")
    change_threshold: float = Field(
        0.2,
        description="A pixel is 'changed' when its local dissimilarity (1 - SSIM) / 2 exceeds "
        "this value.",
    )
    min_region_area: int = Field(
        300, description="Changed regions smaller than this (px at work_width) are ignored."
    )
    canny_low: int = Field(50, description="Lower Canny hysteresis threshold.")
    canny_high: int = Field(150, description="Upper Canny hysteresis threshold.")
    template_grid: tuple[int, int] = Field(
        (6, 8), description="(rows, cols) grid of template-matching cells."
    )
    template_margin: int = Field(
        16, description="Search margin (px) around each cell for template matching."
    )
    template_change_threshold: float = Field(
        0.4, description="A cell is 'changed' when 1 - best normalised correlation exceeds this."
    )


class PipelineConfig(BaseModel):
    """Validation and comparison settings, loaded from ``pipeline.yaml``."""

    model_config = ConfigDict(extra="forbid")

    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    comparison: ComparisonConfig = Field(default_factory=ComparisonConfig)


def find_config_dir(explicit: str | Path | None = None) -> Path | None:
    """Return the config directory: explicit argument, then ``CPT_CONFIG_DIR``, then ./configs."""
    if explicit is not None:
        path = Path(explicit)
        if not path.is_dir():
            raise FileNotFoundError(f"Config directory not found: {path}")
        return path
    env_value = os.environ.get(CONFIG_DIR_ENV)
    if env_value:
        path = Path(env_value)
        if not path.is_dir():
            raise FileNotFoundError(f"{CONFIG_DIR_ENV} points to a missing directory: {path}")
        return path
    local = Path.cwd() / "configs"
    return local if local.is_dir() else None


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping from ``path``."""
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return data


def load_pipeline_config(config_dir: str | Path | None = None) -> PipelineConfig:
    """Load ``pipeline.yaml`` if a config directory is available, else use the defaults."""
    directory = find_config_dir(config_dir)
    if directory is None or not (directory / PIPELINE_FILE).is_file():
        logger.debug("No %s found; using built-in defaults", PIPELINE_FILE)
        return PipelineConfig()
    return PipelineConfig.model_validate(load_yaml(directory / PIPELINE_FILE))
