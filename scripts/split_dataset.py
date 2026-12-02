"""Assign a 70/15/15 train/val/test split grouped by site (no site in two splits).

Usage:
    python scripts/split_dataset.py --manifest datasets/stages/manifest.csv
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from cpt.dataset import read_manifest, split_by_site, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="defaults to overwriting --manifest")
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = split_by_site(read_manifest(args.manifest), tuple(args.ratios), args.seed)
    write_manifest(rows, args.out or args.manifest)
    images = Counter(row.split for row in rows)
    sites = Counter(split for _, split in {(row.site_id, row.split) for row in rows})
    for split in ("train", "val", "test"):
        share = images[split] / max(len(rows), 1)
        print(f"{split:<5} {images[split]:>6} images ({share:.0%})")
    print(f"sites per split: {dict(sites)}")


if __name__ == "__main__":
    main()
