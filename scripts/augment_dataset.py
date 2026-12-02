"""Offline augmentation of the training split (rotation, scale, crop, blur, brightness/contrast).

Writes augmented copies under --out-root and a manifest that lists the original rows plus the new
ones (augmented rows keep their site id, so the site grouping of the split still holds).

Usage:
    python scripts/augment_dataset.py --manifest datasets/stages/manifest.csv \
        --root datasets/stages --out-root datasets/stages_aug --copies 2
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from cpt.dataset import augment_dataset, read_manifest, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="root of the original images")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--copies", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = read_manifest(args.manifest)
    new_rows = augment_dataset(rows, args.root, args.out_root, args.copies, args.seed)
    # Original rows get absolute paths, so the combined manifest works with --root <out-root>.
    originals = [replace(row, path=Path(args.root.resolve(), row.path).as_posix()) for row in rows]
    out_manifest = args.out_root / "manifest.csv"
    write_manifest([*originals, *new_rows], out_manifest)
    print(f"{len(new_rows)} augmented images; combined manifest: {out_manifest}")


if __name__ == "__main__":
    main()
