from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from cpt.dataset import (
    ManifestRow,
    augment_dataset,
    augment_image,
    read_manifest,
    scan_dataset,
    split_by_site,
    voc_to_yolo_lines,
    write_manifest,
)
from cpt.preprocessing import save_image


def make_rows(site_sizes: dict[str, int]) -> list[ManifestRow]:
    return [
        ManifestRow(f"{site}/brickwork/{i}.jpg", site, "brickwork")
        for site, n in site_sizes.items()
        for i in range(n)
    ]


def test_split_never_shares_a_site_between_splits() -> None:
    rng = np.random.default_rng(0)
    rows = make_rows({f"site{i:02d}": int(rng.integers(5, 60)) for i in range(25)})
    split = split_by_site(rows, seed=7)
    splits_per_site: dict[str, set[str]] = defaultdict(set)
    for row in split:
        splits_per_site[row.site_id].add(row.split)
    assert all(len(s) == 1 for s in splits_per_site.values())
    assert len(split) == len(rows)


def test_split_ratios_are_close_to_70_15_15() -> None:
    rows = make_rows({f"site{i:02d}": 20 for i in range(40)})
    counts = Counter(row.split for row in split_by_site(rows))
    total = sum(counts.values())
    assert counts["train"] / total == pytest.approx(0.70, abs=0.05)
    assert counts["val"] / total == pytest.approx(0.15, abs=0.05)
    assert counts["test"] / total == pytest.approx(0.15, abs=0.05)


def test_split_with_three_sites_fills_every_split() -> None:
    counts = Counter(row.split for row in split_by_site(make_rows({"a": 50, "b": 10, "c": 12})))
    assert set(counts) == {"train", "val", "test"}
    assert counts["train"] == 50


def test_split_is_deterministic_for_a_seed() -> None:
    rows = make_rows({f"s{i}": 10 + i for i in range(10)})
    assert split_by_site(rows, seed=3) == split_by_site(rows, seed=3)


def test_split_rejects_bad_ratios() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        split_by_site(make_rows({"a": 1}), ratios=(0.5, 0.5, 0.5))


def test_scan_and_manifest_roundtrip(tmp_path: Path) -> None:
    image = np.zeros((32, 32, 3), np.uint8)
    save_image(tmp_path / "siteA" / "foundation" / "1.jpg", image)
    save_image(tmp_path / "siteA" / "plastering" / "2.jpg", image)
    save_image(tmp_path / "siteB" / "unknown_stage" / "3.jpg", image)
    rows = scan_dataset(tmp_path)
    assert [(r.site_id, r.stage) for r in rows] == [
        ("siteA", "foundation"),
        ("siteA", "plastering"),
    ]
    path = write_manifest(split_by_site(rows), tmp_path / "manifest.csv")
    assert read_manifest(path)[0].path == "siteA/foundation/1.jpg"


def test_augment_image_keeps_shape_and_changes_pixels(images: dict[str, np.ndarray]) -> None:
    original = images["04_brickwork"]
    augmented = augment_image(original, np.random.default_rng(0))
    assert augmented.shape == original.shape
    assert not np.array_equal(augmented, original)


def test_augment_dataset_only_touches_train_split(tmp_path: Path) -> None:
    image = np.full((40, 40, 3), 100, np.uint8)
    rows = []
    for split in ("train", "test"):
        rel = f"s_{split}/framework/img.jpg"
        save_image(tmp_path / "src" / rel, image)
        rows.append(ManifestRow(rel, f"s_{split}", "framework", split))
    new_rows = augment_dataset(rows, tmp_path / "src", tmp_path / "aug", copies=2)
    assert len(new_rows) == 2
    assert {row.site_id for row in new_rows} == {"s_train"}
    assert all((tmp_path / "aug" / row.path).is_file() for row in new_rows)


VOC = """<annotation>
  <size><width>200</width><height>100</height><depth>3</depth></size>
  <object><name>scaffold</name><bndbox><xmin>0</xmin><ymin>0</ymin>
    <xmax>100</xmax><ymax>50</ymax></bndbox></object>
  <object><name>helmet</name><bndbox><xmin>10</xmin><ymin>10</ymin>
    <xmax>20</xmax><ymax>20</ymax></bndbox></object>
  <object><name>rebar</name><bndbox><xmin>150</xmin><ymin>50</ymin>
    <xmax>250</xmax><ymax>100</ymax></bndbox></object>
</annotation>"""


def test_voc_to_yolo_maps_filters_and_clips() -> None:
    names = ["wall", "slab", "column", "scaffolding", "rebar", "brick"]
    lines = voc_to_yolo_lines(VOC, names, {"scaffold": "scaffolding"})
    assert lines == [
        "3 0.250000 0.250000 0.500000 0.500000",
        "4 0.875000 0.750000 0.250000 0.500000",  # clipped at the right border
    ]


def test_voc_without_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="size"):
        voc_to_yolo_lines("<annotation></annotation>", ["wall"])
