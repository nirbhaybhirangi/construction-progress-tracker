from __future__ import annotations

import cv2
import numpy as np
import pytest

from cpt.comparison import (
    align_images,
    change_regions,
    compare_images,
    edge_density,
    edge_map,
    ssim,
    template_match_grid,
)
from cpt.config import ComparisonConfig
from cpt.preprocessing import resize_to_width


def _shift(image: np.ndarray, dx: float, dy: float, angle: float = 0.0) -> np.ndarray:
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    matrix[:, 2] += (dx, dy)
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def test_ssim_of_identical_images_is_one() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    value, ssim_map = ssim(image, image)
    assert value == pytest.approx(1.0)
    assert ssim_map.shape == image.shape


def test_ssim_drops_with_noise() -> None:
    rng = np.random.default_rng(1)
    image = cv2.GaussianBlur(rng.integers(0, 256, size=(96, 96), dtype=np.uint8), (0, 0), 2)
    noisy = np.clip(image + rng.normal(0, 25, image.shape), 0, 255).astype(np.uint8)
    value, _ = ssim(image, noisy)
    assert 0.0 < value < 0.9


def test_ssim_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        ssim(np.zeros((10, 10)), np.zeros((10, 11)))


def test_ssim_matches_scikit_image() -> None:
    metrics = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(2)
    x = cv2.GaussianBlur(rng.integers(0, 256, size=(120, 160), dtype=np.uint8), (0, 0), 1.5)
    y = np.clip(x.astype(np.float64) * 0.8 + rng.normal(0, 12, x.shape) + 20, 0, 255)
    y = y.astype(np.uint8)
    ours, _ = ssim(x, y)
    reference = metrics.structural_similarity(
        x,
        y,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
        data_range=255,
    )
    assert ours == pytest.approx(reference, abs=1e-6)


def test_alignment_recovers_a_camera_shift(images: dict[str, np.ndarray]) -> None:
    reference = resize_to_width(images["04_brickwork"], 640)
    moved = _shift(reference, 14, -9, angle=1.5)
    result = align_images(reference, moved)
    assert result.method == "orb_ransac"
    assert result.inliers >= 25
    diff = cv2.absdiff(result.aligned, reference).astype(np.float32).mean(axis=2)
    assert float(diff[result.valid_mask].mean()) < 6.0


def test_alignment_falls_back_with_a_warning_on_featureless_images() -> None:
    flat = np.full((240, 320, 3), 128, np.uint8)
    result = align_images(flat, flat.copy())
    assert result.method == "none"
    assert result.warning and "could not align" in result.warning.lower()
    assert result.valid_mask.all()


def test_edge_density_counts_edges_inside_mask() -> None:
    image = np.zeros((100, 100), np.uint8)
    image[:, 50:] = 255
    edges = edge_map(image)
    assert edge_density(edges) > 0
    left_only = np.zeros_like(edges)
    left_only[:, :30] = True
    assert edge_density(edges, left_only) == 0.0


def test_template_grid_flags_the_changed_cell() -> None:
    rng = np.random.default_rng(3)
    previous = cv2.GaussianBlur(rng.integers(0, 256, size=(120, 160), dtype=np.uint8), (0, 0), 1)
    current = previous.copy()
    current[0:60, 0:80] = cv2.GaussianBlur(
        rng.integers(0, 256, size=(60, 80), dtype=np.uint8), (0, 0), 1
    )
    cells = template_match_grid(previous, current, np.ones_like(previous, bool), grid=(2, 2))
    changed = {(cell.row, cell.col) for cell in cells if cell.changed}
    assert changed == {(0, 0)}


def test_change_regions_drops_small_blobs() -> None:
    dissimilarity = np.zeros((100, 100))
    dissimilarity[10:40, 10:50] = 0.8  # 1200 px region
    dissimilarity[80:83, 80:83] = 0.8  # tiny blob
    mask, regions = change_regions(dissimilarity, np.ones((100, 100), bool), 0.2, min_area=100)
    assert len(regions) == 1
    region = regions[0]
    assert (region.x, region.y, region.w, region.h) == (10, 10, 40, 30)
    assert mask.sum() == region.area


def test_compare_detects_new_walls(images: dict[str, np.ndarray]) -> None:
    result = compare_images(images["03_brickwork_partial"], images["04_brickwork"])
    metrics = result.metrics
    assert metrics.alignment_method == "orb_ransac"
    assert metrics.change_ratio > 0.05
    assert metrics.ssim < 0.95
    assert metrics.changed_regions
    heatmap = result.heatmap()
    assert heatmap.shape == result.aligned.shape
    assert result.panel().shape[1] == 3 * result.aligned.shape[1]


def test_compare_reports_no_change_for_a_revisit(images: dict[str, np.ndarray]) -> None:
    metrics = compare_images(images["04_brickwork"], images["05_brickwork_revisit"]).metrics
    assert metrics.alignment_method == "orb_ransac"
    assert metrics.change_ratio < 0.01
    assert metrics.ssim > 0.98
    assert metrics.template_cells_changed == 0


def test_compare_handles_different_resolutions(images: dict[str, np.ndarray]) -> None:
    larger = cv2.resize(images["05_brickwork_revisit"], (1280, 960))
    metrics = compare_images(images["04_brickwork"], larger, ComparisonConfig()).metrics
    assert metrics.change_ratio < 0.01
