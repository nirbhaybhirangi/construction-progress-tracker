"""Build a dataset manifest CSV from a <root>/<site_id>/<stage>/<image> folder tree.

Usage:
    python scripts/build_manifest.py --root datasets/stages --out datasets/stages/manifest.csv
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from cpt.dataset import scan_dataset, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="dataset root folder")
    parser.add_argument("--out", type=Path, required=True, help="manifest CSV to write")
    args = parser.parse_args()

    rows = scan_dataset(args.root)
    write_manifest(rows, args.out)
    sites = len({row.site_id for row in rows})
    print(f"{len(rows)} images from {sites} sites -> {args.out}")
    for stage, count in sorted(Counter(row.stage for row in rows).items()):
        print(f"  {stage:<12} {count}")


if __name__ == "__main__":
    main()
