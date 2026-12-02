"""Render the SYNTHETIC demo sequence for site A.

Usage:
    python scripts/make_synthetic_site.py --out data/sample/synthetic_site_A

The scenes are procedurally drawn with OpenCV (see src/cpt/synthetic.py). They demonstrate the
pipeline offline; they are not photographs and say nothing about real-world accuracy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cpt.synthetic import generate_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, default=Path("data/sample/synthetic_site_A"))
    parser.add_argument("--quality", type=int, default=85, help="JPEG quality (default 85)")
    args = parser.parse_args()

    paths = generate_sequence(args.out, quality=args.quality)
    total_kb = sum(path.stat().st_size for path in paths) / 1024
    print(f"Wrote {len(paths)} synthetic images ({total_kb:.0f} KB) and manifest.csv to {args.out}")


if __name__ == "__main__":
    main()
