"""Dataset preparation (paper Section III): manifest, site-grouped split, augmentation, VOC to YOLO.

Expected folder layout for stage classification::

    <root>/<site_id>/<stage>/<image>.jpg

The 70/15/15 split is grouped by site so that no site appears in two splits; otherwise near
duplicate photos of the same building would leak from training into evaluation.
"""

from __future__ import annotations

import csv
import logging
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from cpt import STAGES
from cpt.preprocessing import load_image, save_image

logger = logging.getLogger(__name__)

MANIFEST_COLUMNS: tuple[str, ...] = ("path", "site_id", "stage", "split")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS: tuple[str, ...] = ("train", "val", "test")


@dataclass(frozen=True)
class ManifestRow:
    path: str  # relative to the dataset root, POSIX separators
    site_id: str
    stage: str
    split: str = ""


# -------------------------------------------------------------------------------- manifest ---


def scan_dataset(root: str | Path, stages: Sequence[str] = STAGES) -> list[ManifestRow]:
    """Collect ``<root>/<site_id>/<stage>/<image>`` files into manifest rows."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    rows: list[ManifestRow] = []
    skipped: Counter[str] = Counter()
    for path in sorted(root.glob("*/*/*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
            continue
        site_id, stage = path.parent.parent.name, path.parent.name
        if stage not in stages:
            skipped[stage] += 1
            continue
        rows.append(ManifestRow(path.relative_to(root).as_posix(), site_id, stage))
    if skipped:
        logger.warning("Skipped images in unknown stage folders: %s", dict(skipped))
    return rows


def write_manifest(rows: Iterable[ManifestRow], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    return path


def read_manifest(path: str | Path) -> list[ManifestRow]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = set(MANIFEST_COLUMNS[:3]) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing manifest columns: {sorted(missing)}")
        return [
            ManifestRow(r["path"], r["site_id"], r["stage"], r.get("split") or "") for r in reader
        ]


# --------------------------------------------------------------------------- grouped split ---


def split_by_site(
    rows: Sequence[ManifestRow],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> list[ManifestRow]:
    """Assign train/val/test by site so that no site is shared between splits.

    Sites are whole units, so the image ratios are approximate. With three or more sites, val and
    test each receive at least one site (the two smallest, to keep train large); the remaining
    sites go, largest first, to whichever split is furthest below its target image count.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1, got {ratios}")
    counts = Counter(row.site_id for row in rows)
    if not counts:
        return []
    rng = np.random.default_rng(seed)
    sites = list(counts)
    rng.shuffle(sites)  # random tie-breaking between equal-sized sites
    total = sum(counts.values())
    targets = {name: ratio * total for name, ratio in zip(SPLITS, ratios, strict=True)}
    current = dict.fromkeys(SPLITS, 0)
    assignment: dict[str, str] = {}

    if len(sites) >= 3:
        smallest = sorted(sites, key=lambda s: counts[s])
        for split_name, site in zip(("val", "test"), smallest[:2], strict=True):
            assignment[site] = split_name
            current[split_name] += counts[site]

    for site in sorted((s for s in sites if s not in assignment), key=lambda s: -counts[s]):
        split_name = max(SPLITS, key=lambda name: targets[name] - current[name])
        assignment[site] = split_name
        current[split_name] += counts[site]

    logger.info("Split image counts: %s (sites: %d)", current, len(sites))
    return [replace(row, split=assignment[row.site_id]) for row in rows]


# ---------------------------------------------------------------------------- augmentation ---


def augment_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Paper augmentations: rotation, scaling, random crop, Gaussian blur, brightness/contrast."""
    h, w = image.shape[:2]
    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.9, 1.1)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    out = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    crop = rng.uniform(0.8, 1.0)
    ch, cw = int(h * crop), int(w * crop)
    y0, x0 = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    out = cv2.resize(out[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.5))

    alpha = rng.uniform(0.8, 1.2)  # contrast
    beta = rng.uniform(-25, 25)  # brightness
    return cv2.convertScaleAbs(out, alpha=alpha, beta=beta)


def augment_dataset(
    rows: Sequence[ManifestRow],
    root: str | Path,
    out_root: str | Path,
    copies: int = 2,
    seed: int = 0,
    split: str = "train",
) -> list[ManifestRow]:
    """Write ``copies`` augmented versions of every image in ``split``.

    Only the training split is augmented by default so evaluation stays on real captures. The
    new rows keep the site id and split of their source image, so the grouping still holds.
    """
    root, out_root = Path(root), Path(out_root)
    rng = np.random.default_rng(seed)
    new_rows: list[ManifestRow] = []
    for row in rows:
        if row.split != split:
            continue
        image = load_image(root / row.path)
        stem = Path(row.path).stem
        for k in range(copies):
            rel = Path(row.site_id) / row.stage / f"{stem}_aug{k}.jpg"
            save_image(out_root / rel, augment_image(image, rng))
            new_rows.append(ManifestRow(rel.as_posix(), row.site_id, row.stage, row.split))
    logger.info("Wrote %d augmented images to %s", len(new_rows), out_root)
    return new_rows


# ------------------------------------------------------------------------------ VOC to YOLO ---


def voc_to_yolo_lines(
    xml_text: str,
    class_names: Sequence[str],
    class_map: Mapping[str, str] | None = None,
) -> list[str]:
    """Convert one Pascal VOC annotation to YOLO lines ``class cx cy w h`` (normalised).

    ``class_map`` renames source labels (for example SODA ``scaffold`` -> ``scaffolding``);
    objects whose (mapped) label is not in ``class_names`` are dropped.
    """
    mapping = dict(class_map or {})
    root = ET.fromstring(xml_text)
    size = root.find("size")
    if size is None:
        raise ValueError("VOC annotation has no <size> element")
    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError("VOC annotation has an invalid image size")
    lines: list[str] = []
    for obj in root.iter("object"):
        label = mapping.get(obj.findtext("name", "").strip(), obj.findtext("name", "").strip())
        if label not in class_names:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        x1, y1 = float(box.findtext("xmin", "0")), float(box.findtext("ymin", "0"))
        x2, y2 = float(box.findtext("xmax", "0")), float(box.findtext("ymax", "0"))
        x1, x2 = max(0.0, min(x1, x2)), min(width, max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(height, max(y1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{class_names.index(label)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines
