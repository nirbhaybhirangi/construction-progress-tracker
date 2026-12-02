"""Procedural SYNTHETIC construction-site scenes for offline demos and tests.

These images are drawn with OpenCV primitives. They are not photographs and carry no information
about real-world accuracy; they exist so that validation, alignment, comparison, rules and
reporting can be exercised end to end without any dataset or trained model.

A scene is rendered on a fixed canvas (static surroundings: a neighbouring building, a site office,
a tree, a fence and a road) with the building under construction in the middle. Each shot then
applies a small random camera homography, a lighting change and sensor noise.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from cpt.preprocessing import save_image

logger = logging.getLogger(__name__)

CANVAS_W, CANVAS_H = 760, 570
OUT_W, OUT_H = 640, 480
SCENE_SEED = 7

# Order of the scene states that make up the synthetic sequence.
SCENE_STATES: tuple[str, ...] = (
    "foundation",
    "framework",
    "brickwork_partial",
    "brickwork",
    "plastering",
    "finishing",
)

# Building geometry on the canvas.
GROUND_Y = 430
COLUMN_XS = (232, 298, 364, 430, 496, 562)
COLUMN_W = 14
FLOOR_BEAM_Y = 330
ROOF_BEAM_Y = 236
BEAM_H = 12
WINDOW_BAYS = {1, 3}  # bays (0-based) with window openings on both floors


@dataclass(frozen=True)
class Shot:
    """One synthetic capture in the demo sequence."""

    filename: str
    state: str
    stage: str
    captured_at: str
    expected_valid: bool
    note: str
    pose_seed: int
    gain: float = 1.0
    bias: float = 0.0
    blur_sigma: float = 0.0


DEFAULT_SEQUENCE: tuple[Shot, ...] = (
    Shot(
        "synthetic_01_foundation.jpg",
        "foundation",
        "foundation",
        "2026-01-05",
        True,
        "Foundation slab with rebar starters",
        pose_seed=11,
        gain=1.00,
        bias=4,
    ),
    Shot(
        "synthetic_02_framework.jpg",
        "framework",
        "framework",
        "2026-02-02",
        True,
        "Column grid, beams and scaffolding",
        pose_seed=12,
        gain=0.94,
        bias=-6,
    ),
    Shot(
        "synthetic_03_brickwork_partial.jpg",
        "brickwork_partial",
        "brickwork",
        "2026-03-02",
        True,
        "Ground-floor walls half built",
        pose_seed=13,
        gain=1.06,
        bias=2,
    ),
    Shot(
        "synthetic_04_brickwork.jpg",
        "brickwork",
        "brickwork",
        "2026-03-30",
        True,
        "Brick walls complete on both floors",
        pose_seed=14,
        gain=0.97,
        bias=-3,
    ),
    Shot(
        "synthetic_05_brickwork_revisit.jpg",
        "brickwork",
        "brickwork",
        "2026-04-13",
        True,
        "Same state re-photographed: no construction change",
        pose_seed=15,
        gain=1.08,
        bias=6,
    ),
    Shot(
        "synthetic_06_plastering.jpg",
        "plastering",
        "plastering",
        "2026-05-11",
        True,
        "Walls and frame plastered, scaffolding removed",
        pose_seed=16,
        gain=0.95,
        bias=0,
    ),
    Shot(
        "synthetic_07_finishing.jpg",
        "finishing",
        "finishing",
        "2026-06-08",
        True,
        "Painted facade with window frames and door",
        pose_seed=17,
        gain=1.03,
        bias=3,
    ),
    Shot(
        "synthetic_invalid_blurred.jpg",
        "brickwork",
        "brickwork",
        "2026-04-01",
        False,
        "Deliberately blurred (validation demo)",
        pose_seed=18,
        blur_sigma=6.0,
    ),
    Shot(
        "synthetic_invalid_too_dark.jpg",
        "plastering",
        "plastering",
        "2026-05-12",
        False,
        "Deliberately under-exposed (validation demo)",
        pose_seed=19,
        gain=0.13,
        bias=-2,
    ),
)


# ---------------------------------------------------------------------------- scene drawing ---


def _noise_texture(rng: np.random.Generator, shape: tuple[int, int], sigma: float) -> np.ndarray:
    """Smooth random texture with zero mean."""
    noise = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 1.2)
    return noise / (noise.std() + 1e-6) * sigma


def _fill_textured(
    canvas: np.ndarray,
    rect: tuple[int, int, int, int],
    color: tuple[int, int, int],
    rng: np.random.Generator,
    sigma: float,
) -> None:
    x0, y0, x1, y1 = rect
    h, w = y1 - y0, x1 - x0
    if h <= 0 or w <= 0:
        return
    tex = _noise_texture(rng, (h, w), sigma)[..., None]
    patch = np.clip(np.asarray(color, np.float32) + tex, 0, 255).astype(np.uint8)
    canvas[y0:y1, x0:x1] = patch


def _draw_background(canvas: np.ndarray, rng: np.random.Generator) -> None:
    """Static surroundings shared by every scene state."""
    # Sky gradient.
    for y in range(0, 205):
        t = y / 205
        canvas[y, :] = (235 - 35 * t, 205 - 20 * t, 160 - 10 * t)
    for cx, cy, ax, ay in ((150, 50, 60, 16), (420, 35, 80, 18), (640, 70, 55, 14)):
        cv2.ellipse(canvas, (cx, cy), (ax, ay), 0, 0, 360, (245, 245, 245), -1)
    # Distant hills.
    hills = np.array(
        [
            [0, 205],
            [0, 175],
            [120, 160],
            [260, 182],
            [420, 158],
            [600, 178],
            [760, 162],
            [760, 205],
        ],
        np.int32,
    )
    cv2.fillPoly(canvas, [hills], (95, 120, 105))
    # Ground with gravel texture.
    _fill_textured(canvas, (0, 200, CANVAS_W, CANVAS_H), (95, 120, 140), rng, 14)
    # Road with lane markings.
    _fill_textured(canvas, (0, 538, CANVAS_W, CANVAS_H), (85, 85, 85), rng, 6)
    for x in range(10, CANVAS_W, 70):
        cv2.rectangle(canvas, (x, 552), (x + 35, 556), (230, 230, 230), -1)

    # Neighbouring building (left) with a window grid.
    _fill_textured(canvas, (20, 70, 180, 440), (160, 175, 190), rng, 5)
    cv2.rectangle(canvas, (20, 70), (180, 440), (90, 100, 110), 2)
    for row in range(7):
        for col in range(4):
            x, y = 32 + col * 37, 85 + row * 48
            cv2.rectangle(canvas, (x, y), (x + 24, y + 30), (110, 70, 40), -1)
            cv2.rectangle(canvas, (x, y), (x + 24, y + 30), (230, 230, 230), 2)
            cv2.line(canvas, (x + 12, y), (x + 12, y + 30), (230, 230, 230), 1)

    # Site office container (right) with signage.
    _fill_textured(canvas, (600, 330, 745, 420), (150, 95, 40), rng, 4)
    for x in range(606, 742, 9):
        cv2.line(canvas, (x, 334), (x, 416), (120, 70, 25), 2)
    cv2.rectangle(canvas, (612, 344), (735, 372), (240, 240, 240), -1)
    cv2.putText(
        canvas, "SITE A", (622, 366), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 160), 2, cv2.LINE_AA
    )
    cv2.rectangle(canvas, (700, 380), (725, 418), (60, 60, 60), -1)

    # Tree (right, behind the office).
    cv2.rectangle(canvas, (668, 230), (680, 335), (40, 60, 90), -1)
    for cx, cy, r in ((674, 215, 38), (648, 240, 26), (700, 240, 28), (674, 180, 26)):
        cv2.circle(canvas, (cx, cy), r, (50, 115, 60), -1)
    leaves = _noise_texture(rng, (130, 110), 18)
    region = canvas[150:280, 620:730].astype(np.float32)
    mask = (region[..., 1] > 100) & (region[..., 0] < 70)
    region[mask] += leaves[mask][:, None]
    canvas[150:280, 620:730] = np.clip(region, 0, 255).astype(np.uint8)

    # Hoarding fence along the front with a banner.
    for x in range(0, CANVAS_W, 38):
        cv2.rectangle(canvas, (x, 470), (x + 5, 532), (70, 70, 70), -1)
    for y in (478, 500, 522):
        cv2.line(canvas, (0, y), (CANVAS_W, y), (150, 150, 150), 1)
    cv2.rectangle(canvas, (40, 488), (250, 516), (40, 160, 230), -1)
    cv2.putText(
        canvas,
        "SYNTHETIC SCENE",
        (50, 508),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )


def _draw_slab(canvas: np.ndarray, rng: np.random.Generator) -> None:
    top = np.array([[205, 418], [590, 418], [600, 432], [195, 432]], np.int32)
    cv2.fillPoly(canvas, [top], (175, 178, 180))
    _fill_textured(canvas, (195, 432, 600, 446), (125, 128, 130), rng, 4)


def _draw_rebar(canvas: np.ndarray) -> None:
    for x in COLUMN_XS:
        for dx in (-4, 0, 4):
            cv2.line(
                canvas,
                (x + dx + COLUMN_W // 2, 396),
                (x + dx + COLUMN_W // 2, 420),
                (40, 60, 95),
                2,
            )


def _bays() -> list[tuple[int, int]]:
    """Horizontal extents between adjacent columns."""
    return [(a + COLUMN_W, b) for a, b in pairwise(COLUMN_XS)]


def _draw_frame(canvas: np.ndarray, color: tuple[int, int, int], rng: np.random.Generator) -> None:
    for x in COLUMN_XS:
        _fill_textured(canvas, (x, ROOF_BEAM_Y, x + COLUMN_W, GROUND_Y - 6), color, rng, 5)
    for y in (ROOF_BEAM_Y, FLOOR_BEAM_Y):
        _fill_textured(
            canvas, (COLUMN_XS[0], y, COLUMN_XS[-1] + COLUMN_W, y + BEAM_H), color, rng, 5
        )


def _draw_scaffolding(canvas: np.ndarray) -> None:
    color = (40, 170, 220)
    x0, x1 = 580, 596
    for x in (x0, x1):
        cv2.line(canvas, (x, 220), (x, 428), color, 2)
    for y in range(228, 428, 34):
        cv2.line(canvas, (x0, y), (x1, y), color, 2)
        cv2.line(canvas, (x0, y), (x1, y + 34), color, 1)


def _bay_rows() -> list[tuple[int, int]]:
    """Vertical extents of the two storeys."""
    return [(ROOF_BEAM_Y + BEAM_H, FLOOR_BEAM_Y), (FLOOR_BEAM_Y + BEAM_H, GROUND_Y - 6)]


def _window_rect(x0: int, x1: int, y0: int, y1: int) -> tuple[int, int, int, int]:
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    return cx - 16, cy - 22, cx + 16, cy + 18


def _draw_bricks(
    canvas: np.ndarray, rect: tuple[int, int, int, int], rng: np.random.Generator
) -> None:
    x0, y0, x1, y1 = rect
    canvas[y0:y1, x0:x1] = (150, 160, 165)  # mortar
    brick_w, brick_h = 15, 6
    for row, y in enumerate(range(y1 - brick_h, y0 - brick_h, -(brick_h + 1))):
        offset = 0 if row % 2 == 0 else brick_w // 2
        for x in range(x0 - offset, x1, brick_w + 1):
            shade = rng.integers(-18, 18)
            color = (int(55 + shade), int(80 + shade), int(165 + shade))
            bx0, by0 = max(x, x0), max(y, y0)
            bx1, by1 = min(x + brick_w, x1), min(y + brick_h, y1)
            if bx1 > bx0 and by1 > by0:
                canvas[by0:by1, bx0:bx1] = color


def _draw_walls(
    canvas: np.ndarray, finish: str, rng: np.random.Generator, partial: bool = False
) -> None:
    """Fill the bays with bricks, plaster or paint, keeping window openings."""
    rows = _bay_rows()
    if partial:
        lower_y0, lower_y1 = rows[1]
        rows = [((lower_y0 + lower_y1) // 2, lower_y1)]
    for row_index, (y0, y1) in enumerate(rows):
        for bay, (x0, x1) in enumerate(_bays()):
            if finish == "brick":
                _draw_bricks(canvas, (x0, y0, x1, y1), rng)
            elif finish == "plaster":
                _fill_textured(canvas, (x0, y0, x1, y1), (188, 192, 196), rng, 6)
            else:  # paint
                _fill_textured(canvas, (x0, y0, x1, y1), (150, 205, 238), rng, 2)
            if bay in WINDOW_BAYS and not partial:
                wx0, wy0, wx1, wy1 = _window_rect(x0, x1, y0, y1)
                if finish == "paint":
                    cv2.rectangle(canvas, (wx0, wy0), (wx1, wy1), (150, 110, 70), -1)
                    cv2.rectangle(canvas, (wx0, wy0), (wx1, wy1), (250, 250, 250), 3)
                    cv2.line(
                        canvas, ((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), (250, 250, 250), 2
                    )
                else:
                    cv2.rectangle(canvas, (wx0, wy0), (wx1, wy1), (45, 45, 50), -1)
            if finish == "paint" and bay == 2 and row_index == len(rows) - 1:
                cv2.rectangle(canvas, (x0 + 18, y1 - 54), (x1 - 18, y1), (40, 70, 120), -1)


def render_state(state: str) -> np.ndarray:
    """Render the canvas for one scene state (deterministic, no camera effects)."""
    if state not in SCENE_STATES:
        raise ValueError(f"Unknown scene state {state!r}; expected one of {SCENE_STATES}")
    rng = np.random.default_rng(SCENE_SEED)
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), np.uint8)
    _draw_background(canvas, rng)
    _draw_slab(canvas, rng)

    level = SCENE_STATES.index(state)
    if level == 0:
        _draw_rebar(canvas)
        return canvas
    frame_color = {1: (150, 152, 155), 2: (150, 152, 155), 3: (150, 152, 155)}.get(
        level, (188, 192, 196) if state == "plastering" else (235, 240, 242)
    )
    _draw_frame(canvas, frame_color, np.random.default_rng(SCENE_SEED + 1))
    wall_rng = np.random.default_rng(SCENE_SEED + 2)
    if state == "brickwork_partial":
        _draw_walls(canvas, "brick", wall_rng, partial=True)
    elif state == "brickwork":
        _draw_walls(canvas, "brick", wall_rng)
    elif state == "plastering":
        _draw_walls(canvas, "plaster", wall_rng)
    elif state == "finishing":
        _draw_walls(canvas, "paint", wall_rng)
        cv2.rectangle(
            canvas,
            (COLUMN_XS[0] - 6, ROOF_BEAM_Y - 14),
            (COLUMN_XS[-1] + COLUMN_W + 6, ROOF_BEAM_Y),
            (90, 110, 150),
            -1,
        )
    if state in {"framework", "brickwork_partial", "brickwork"}:
        _draw_scaffolding(canvas)
    return canvas


# ------------------------------------------------------------------------- camera effects ---


def camera_homography(pose_seed: int, jitter: float = 12.0) -> np.ndarray:
    """Homography mapping canvas coordinates to output pixels for a slightly moved camera."""
    rng = np.random.default_rng(pose_seed)
    margin_x, margin_y = (CANVAS_W - OUT_W) / 2, (CANVAS_H - OUT_H) / 2
    base = np.array(
        [
            [margin_x, margin_y],
            [CANVAS_W - margin_x, margin_y],
            [CANVAS_W - margin_x, CANVAS_H - margin_y],
            [margin_x, CANVAS_H - margin_y],
        ],
        np.float32,
    )
    shift = rng.uniform(-jitter, jitter, size=2)
    src = base + shift + rng.uniform(-jitter / 2, jitter / 2, size=base.shape)
    dst = np.array([[0, 0], [OUT_W, 0], [OUT_W, OUT_H], [0, OUT_H]], np.float32)
    return cv2.getPerspectiveTransform(src.astype(np.float32), dst)


def photograph(
    canvas: np.ndarray,
    pose_seed: int,
    gain: float = 1.0,
    bias: float = 0.0,
    blur_sigma: float = 0.0,
    noise_sigma: float = 1.5,
) -> np.ndarray:
    """Apply camera pose, optional defocus blur, lighting change and sensor noise."""
    homography = camera_homography(pose_seed)
    image = cv2.warpPerspective(
        canvas, homography, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    rng = np.random.default_rng(pose_seed + 1000)
    if blur_sigma > 0:
        image = cv2.GaussianBlur(image, (0, 0), blur_sigma)
    tint = rng.uniform(0.96, 1.04, size=3).astype(np.float32)
    data = image.astype(np.float32) * gain * tint + bias
    data += rng.normal(0.0, noise_sigma, size=data.shape).astype(np.float32)
    return np.clip(data, 0, 255).astype(np.uint8)


def render_shot(shot: Shot) -> np.ndarray:
    """Render one synthetic capture."""
    return photograph(
        render_state(shot.state), shot.pose_seed, shot.gain, shot.bias, shot.blur_sigma
    )


MANIFEST_NAME = "manifest.csv"
MANIFEST_FIELDS = ("filename", "captured_at", "stage", "expected_valid", "synthetic", "note")


def generate_sequence(out_dir: str | Path, quality: int = 85) -> list[Path]:
    """Write the synthetic capture sequence and its ``manifest.csv`` to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for shot in DEFAULT_SEQUENCE:
        paths.append(save_image(out_dir / shot.filename, render_shot(shot), quality=quality))
    with (out_dir / MANIFEST_NAME).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        for shot in DEFAULT_SEQUENCE:
            writer.writerow(
                {
                    "filename": shot.filename,
                    "captured_at": shot.captured_at,
                    "stage": shot.stage,
                    "expected_valid": str(shot.expected_valid).lower(),
                    "synthetic": "true",
                    "note": shot.note,
                }
            )
    logger.info("Wrote %d synthetic images to %s", len(paths), out_dir)
    return paths


def read_manifest(sample_dir: str | Path) -> list[dict[str, str]]:
    """Read ``manifest.csv`` from a synthetic sample directory."""
    path = Path(sample_dir) / MANIFEST_NAME
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
