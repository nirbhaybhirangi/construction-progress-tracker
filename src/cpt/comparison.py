"""Rule-based comparison of a capture with the previous capture of the same site.

This is the core of the paper's "construction progress analysis" block and needs no trained model:

1. align the current image onto the previous one (ORB features + RANSAC homography, falling back
   to ECC, then to no alignment with a warning);
2. compute SSIM (paper eq. 5) between the two aligned images, globally and as a per-pixel map;
3. compare Canny edge density before and after;
4. template-match a grid of cells to find region-level change;
5. threshold the SSIM dissimilarity into a change mask and report bounding boxes of changed regions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from pydantic import BaseModel

from cpt.config import ComparisonConfig
from cpt.preprocessing import resize_to_width, to_gray

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------- alignment ---


@dataclass
class AlignmentResult:
    """The moving image warped into the reference frame."""

    aligned: np.ndarray
    valid_mask: np.ndarray  # bool, True where the warped image has data
    homography: np.ndarray | None
    method: str  # "orb_ransac", "ecc" or "none"
    inliers: int
    warning: str | None = None


def _homography_is_plausible(homography: np.ndarray, shape: tuple[int, int]) -> bool:
    """Reject degenerate warps: the image must stay convex and keep roughly its size."""
    h, w = shape
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    if not np.all(np.isfinite(warped)):
        return False
    if not cv2.isContourConvex(warped.astype(np.float32).reshape(-1, 1, 2)):
        return False
    area_ratio = cv2.contourArea(warped.astype(np.float32)) / float(w * h)
    return 0.5 <= area_ratio <= 2.0


def _warp(
    moving: np.ndarray, homography: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    aligned = cv2.warpPerspective(moving, homography, (w, h), flags=cv2.INTER_LINEAR)
    coverage = cv2.warpPerspective(
        np.full(moving.shape[:2], 255, np.uint8), homography, (w, h), flags=cv2.INTER_NEAREST
    )
    coverage = cv2.erode(coverage, np.ones((5, 5), np.uint8))
    return aligned, coverage > 0


def _align_orb(
    ref_gray: np.ndarray, mov_gray: np.ndarray, cfg: ComparisonConfig
) -> tuple[np.ndarray | None, int]:
    orb = cv2.ORB_create(nfeatures=cfg.orb_features)
    kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)
    kp_mov, des_mov = orb.detectAndCompute(mov_gray, None)
    if des_ref is None or des_mov is None or len(kp_ref) < 4 or len(kp_mov) < 4:
        return None, 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = []
    for pair in matcher.knnMatch(des_mov, des_ref, k=2):
        if len(pair) == 2 and pair[0].distance < cfg.match_ratio * pair[1].distance:
            good.append(pair[0])
    if len(good) < cfg.min_inliers:
        return None, len(good)
    src = np.float32([kp_mov[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_reproj_threshold)
    if homography is None or inlier_mask is None:
        return None, 0
    inliers = int(inlier_mask.sum())
    if inliers < cfg.min_inliers or not _homography_is_plausible(homography, ref_gray.shape):
        return None, inliers
    return homography, inliers


def _align_ecc(
    ref_gray: np.ndarray, mov_gray: np.ndarray, cfg: ComparisonConfig
) -> np.ndarray | None:
    warp = np.eye(3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_iterations, 1e-5)
    try:
        _, warp = cv2.findTransformECC(
            ref_gray.astype(np.float32),
            mov_gray.astype(np.float32),
            warp,
            cv2.MOTION_HOMOGRAPHY,
            criteria,
            None,
            5,
        )
    except cv2.error as exc:
        logger.debug("ECC alignment failed: %s", exc)
        return None
    # ECC returns the map from reference to moving coordinates; invert it for warpPerspective.
    try:
        homography = np.linalg.inv(warp.astype(np.float64))
    except np.linalg.LinAlgError:
        return None
    return homography if _homography_is_plausible(homography, ref_gray.shape) else None


def align_images(
    reference: np.ndarray, moving: np.ndarray, config: ComparisonConfig | None = None
) -> AlignmentResult:
    """Warp ``moving`` into the frame of ``reference`` (both BGR, already at work size)."""
    cfg = config or ComparisonConfig()
    ref_gray, mov_gray = to_gray(reference), to_gray(moving)
    shape = ref_gray.shape[:2]

    homography, inliers = _align_orb(ref_gray, mov_gray, cfg)
    if homography is not None:
        aligned, mask = _warp(moving, homography, shape)
        return AlignmentResult(aligned, mask, homography, "orb_ransac", inliers)

    logger.info("ORB alignment failed (%d inliers); trying ECC", inliers)
    homography = _align_ecc(ref_gray, mov_gray, cfg)
    if homography is not None:
        aligned, mask = _warp(moving, homography, shape)
        return AlignmentResult(
            aligned,
            mask,
            homography,
            "ecc",
            0,
            warning="Feature matching failed; aligned with ECC (intensity-based) instead.",
        )

    warning = (
        "Could not align the images; the comparison assumes the camera did not move, so the "
        "change estimate may be inflated."
    )
    logger.warning(warning)
    if moving.shape[:2] != shape:
        moving = cv2.resize(moving, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return AlignmentResult(moving, np.ones(shape, bool), None, "none", 0, warning=warning)


# ------------------------------------------------------------------------------------ SSIM ---


def ssim(
    x: np.ndarray,
    y: np.ndarray,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 255.0,
    k1: float = 0.01,
    k2: float = 0.03,
) -> tuple[float, np.ndarray]:
    """Structural similarity, paper eq. (5), with a Gaussian window (Wang et al., 2004).

    ``SSIM = ((2 mu_x mu_y + C1)(2 sigma_xy + C2)) / ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 +
    sigma_y^2 + C2))`` with ``C1 = (k1 L)^2`` and ``C2 = (k2 L)^2``. Local statistics are Gaussian
    weighted. Returns the mean over the image (excluding a border of half a window, as
    scikit-image does) and the full per-pixel SSIM map.
    """
    if x.shape != y.shape:
        raise ValueError(f"SSIM inputs must have the same shape, got {x.shape} and {y.shape}")
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    def window(a: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(
            a, (window_size, window_size), sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT
        )

    mu_x, mu_y = window(x), window(y)
    var_x = window(x * x) - mu_x * mu_x
    var_y = window(y * y) - mu_y * mu_y
    cov_xy = window(x * y) - mu_x * mu_y

    numerator = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    ssim_map = numerator / denominator
    pad = (window_size - 1) // 2
    return float(ssim_map[pad:-pad, pad:-pad].mean()), ssim_map


# ---------------------------------------------------------------------- edges and templates ---


def edge_map(gray: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    """Canny edges as a bool array."""
    return cv2.Canny(gray, low, high) > 0


def edge_density(edges: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Fraction of pixels (inside ``mask``) that are edges."""
    if mask is None:
        return float(edges.mean())
    return float(edges[mask].mean()) if mask.any() else 0.0


class CellScore(BaseModel):
    """Template-matching result for one grid cell of the previous image."""

    row: int
    col: int
    bbox: tuple[int, int, int, int]  # x, y, w, h in work coordinates
    correlation: float
    changed: bool


def template_match_grid(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
    valid_mask: np.ndarray,
    grid: tuple[int, int] = (4, 4),
    margin: int = 16,
    change_threshold: float = 0.5,
    flat_std: float = 4.0,
) -> list[CellScore]:
    """Split the previous image into a grid and look for each cell in the aligned current image.

    Each cell is used as a template and searched for within ``margin`` pixels of its original
    position with normalised cross-correlation. A low best correlation means the region changed.
    Cells that are mostly outside the aligned area are skipped.
    """
    h, w = previous_gray.shape[:2]
    rows, cols = grid
    cells: list[CellScore] = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * h // rows, (r + 1) * h // rows
            x0, x1 = c * w // cols, (c + 1) * w // cols
            if valid_mask[y0:y1, x0:x1].mean() < 0.8:
                continue
            template = previous_gray[y0:y1, x0:x1]
            sy0, sy1 = max(0, y0 - margin), min(h, y1 + margin)
            sx0, sx1 = max(0, x0 - margin), min(w, x1 + margin)
            search = current_gray[sy0:sy1, sx0:sx1]
            if template.std() < flat_std:
                # A flat template (sky, bare wall) has no structure to correlate; call it changed
                # only if clear structure has appeared in the same area of the current image.
                correlation = 0.0 if current_gray[y0:y1, x0:x1].std() > 3 * flat_std else 1.0
            else:
                result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
                correlation = float(np.nan_to_num(result.max(), nan=0.0))
            changed = (1.0 - max(correlation, 0.0)) > change_threshold
            cells.append(
                CellScore(
                    row=r,
                    col=c,
                    bbox=(x0, y0, x1 - x0, y1 - y0),
                    correlation=round(correlation, 4),
                    changed=changed,
                )
            )
    return cells


# ----------------------------------------------------------------------------- change mask ---


class ChangedRegion(BaseModel):
    """Bounding box of a connected changed area (work coordinates)."""

    x: int
    y: int
    w: int
    h: int
    area: int
    mean_dissimilarity: float


def change_regions(
    dissimilarity: np.ndarray,
    valid_mask: np.ndarray,
    threshold: float,
    min_area: int,
) -> tuple[np.ndarray, list[ChangedRegion]]:
    """Threshold the dissimilarity map, clean it up and return the mask plus region boxes."""
    raw = ((dissimilarity > threshold) & valid_mask).astype(np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    mask = np.zeros_like(raw, dtype=bool)
    regions: list[ChangedRegion] = []
    for label in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < min_area:
            continue
        component = labels == label
        mask |= component
        regions.append(
            ChangedRegion(
                x=x,
                y=y,
                w=w,
                h=h,
                area=area,
                mean_dissimilarity=round(float(dissimilarity[component].mean()), 4),
            )
        )
    regions.sort(key=lambda region: region.area, reverse=True)
    return mask, regions


# ------------------------------------------------------------------------------ comparison ---


class ComparisonMetrics(BaseModel):
    """Serializable comparison summary."""

    alignment_method: str
    alignment_inliers: int
    alignment_warning: str | None
    ssim: float
    change_ratio: float
    edge_density_previous: float
    edge_density_current: float
    edge_density_change: float
    changed_regions: list[ChangedRegion]
    template_cells_changed: int
    template_cells_total: int
    template_cells: list[CellScore]


@dataclass
class ComparisonResult:
    """Metrics plus the intermediate images used for visualisation."""

    metrics: ComparisonMetrics
    previous: np.ndarray
    aligned: np.ndarray
    valid_mask: np.ndarray
    ssim_map: np.ndarray
    change_mask: np.ndarray

    def heatmap(self) -> np.ndarray:
        """Dissimilarity heatmap blended over the aligned current image, with region boxes."""
        dissimilarity = np.clip((1.0 - self.ssim_map) / 2.0, 0.0, 1.0)
        scaled = np.clip(dissimilarity / 0.5, 0.0, 1.0)  # saturate at SSIM = 0
        colour = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)
        blended = cv2.addWeighted(self.aligned, 0.55, colour, 0.45, 0)
        blended[~self.valid_mask] = (blended[~self.valid_mask] * 0.3).astype(np.uint8)
        for region in self.metrics.changed_regions:
            cv2.rectangle(
                blended,
                (region.x, region.y),
                (region.x + region.w, region.y + region.h),
                (0, 255, 0),
                2,
            )
        return blended

    def panel(self) -> np.ndarray:
        """Side-by-side image: previous | aligned current | change heatmap."""
        tiles = [self.previous, self.aligned, self.heatmap()]
        titles = ["previous capture", "current (aligned)", "change heatmap (1 - SSIM)"]
        labelled = []
        for tile, title in zip(tiles, titles, strict=True):
            bar = np.full((30, tile.shape[1], 3), 255, np.uint8)
            cv2.putText(
                bar, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA
            )
            labelled.append(np.vstack([bar, tile]))
        return np.hstack(labelled)


def _match_photometry(source: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Shift and scale ``source`` so its mean/std inside ``mask`` match ``target`` (eq. 2 idea)."""
    src = source.astype(np.float64)
    tgt = target.astype(np.float64)
    if not mask.any():
        return source
    s_mu, s_sd = src[mask].mean(), src[mask].std()
    t_mu, t_sd = tgt[mask].mean(), tgt[mask].std()
    matched = (src - s_mu) / max(s_sd, 1e-6) * t_sd + t_mu
    return np.clip(matched, 0, 255).astype(np.uint8)


def compare_images(
    previous: np.ndarray, current: np.ndarray, config: ComparisonConfig | None = None
) -> ComparisonResult:
    """Compare the current capture (BGR) with the previous capture (BGR) of the same site."""
    cfg = config or ComparisonConfig()
    prev = resize_to_width(previous, cfg.work_width)
    curr = resize_to_width(current, cfg.work_width)

    alignment = align_images(prev, curr, cfg)
    mask = alignment.valid_mask

    prev_gray = to_gray(prev)
    curr_gray = _match_photometry(to_gray(alignment.aligned), prev_gray, mask)
    # Outside the warped area there is no current data; copy the previous pixels there so that
    # the border never counts as change.
    curr_gray = np.where(mask, curr_gray, prev_gray).astype(np.uint8)
    if cfg.pre_blur_sigma > 0:
        prev_smooth = cv2.GaussianBlur(prev_gray, (0, 0), cfg.pre_blur_sigma)
        curr_smooth = cv2.GaussianBlur(curr_gray, (0, 0), cfg.pre_blur_sigma)
    else:
        prev_smooth, curr_smooth = prev_gray, curr_gray

    _, ssim_map = ssim(prev_smooth, curr_smooth, cfg.ssim_window_size, cfg.ssim_sigma)
    ssim_value = float(ssim_map[mask].mean()) if mask.any() else 0.0
    dissimilarity = np.clip((1.0 - ssim_map) / 2.0, 0.0, 1.0)
    change_mask, regions = change_regions(
        dissimilarity, mask, cfg.change_threshold, cfg.min_region_area
    )
    change_ratio = float(change_mask[mask].mean()) if mask.any() else 0.0

    edges_prev = edge_map(prev_smooth, cfg.canny_low, cfg.canny_high)
    edges_curr = edge_map(curr_smooth, cfg.canny_low, cfg.canny_high)
    density_prev = edge_density(edges_prev, mask)
    density_curr = edge_density(edges_curr, mask)

    cells = template_match_grid(
        prev_smooth,
        curr_smooth,
        mask,
        cfg.template_grid,
        cfg.template_margin,
        cfg.template_change_threshold,
    )

    metrics = ComparisonMetrics(
        alignment_method=alignment.method,
        alignment_inliers=alignment.inliers,
        alignment_warning=alignment.warning,
        ssim=round(ssim_value, 4),
        change_ratio=round(change_ratio, 4),
        edge_density_previous=round(density_prev, 4),
        edge_density_current=round(density_curr, 4),
        edge_density_change=round(density_curr - density_prev, 4),
        changed_regions=regions,
        template_cells_changed=sum(cell.changed for cell in cells),
        template_cells_total=len(cells),
        template_cells=cells,
    )
    logger.info(
        "Comparison: method=%s ssim=%.3f change_ratio=%.3f regions=%d",
        metrics.alignment_method,
        metrics.ssim,
        metrics.change_ratio,
        len(regions),
    )
    return ComparisonResult(
        metrics=metrics,
        previous=prev,
        aligned=alignment.aligned,
        valid_mask=mask,
        ssim_map=ssim_map,
        change_mask=change_mask,
    )
