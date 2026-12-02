"""Shared fixtures. All images are SYNTHETIC and rendered in memory (deterministic)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cpt.synthetic import DEFAULT_SEQUENCE, Shot, render_shot

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "data" / "sample" / "synthetic_site_A"


@pytest.fixture(scope="session")
def shots() -> dict[str, Shot]:
    """Synthetic shots keyed by a short name such as '04_brickwork' or 'invalid_blurred'."""
    return {shot.filename.removeprefix("synthetic_").removesuffix(".jpg"): shot
            for shot in DEFAULT_SEQUENCE}  # fmt: skip


@pytest.fixture(scope="session")
def images(shots: dict[str, Shot]) -> dict[str, np.ndarray]:
    """Rendered BGR images for every synthetic shot."""
    return {name: render_shot(shot) for name, shot in shots.items()}


@pytest.fixture
def config_dir() -> Path:
    return REPO_ROOT / "configs"
