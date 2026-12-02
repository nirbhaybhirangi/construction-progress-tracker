"""Convert a Pascal VOC dataset (for example SODA) into YOLO label files.

Usage (SODA keeps only the classes this project uses):
    python scripts/voc_to_yolo.py --annotations datasets/SODA/Annotations \
        --out datasets/construction_elements/labels/all --map scaffold=scaffolding

Objects whose label is not in --classes (after --map) are dropped. Only the standard library
XML parser is used; run it on annotation files you trust.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cpt.dataset import voc_to_yolo_lines
from cpt.element_detector import ELEMENT_CLASSES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, required=True, help="folder of VOC .xml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", default=list(ELEMENT_CLASSES))
    parser.add_argument("--map", nargs="*", default=[], help="rename labels: source=target")
    args = parser.parse_args()

    mapping = dict(pair.split("=", 1) for pair in args.map)
    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.annotations.glob("*.xml"))
    kept = 0
    for xml_path in files:
        lines = voc_to_yolo_lines(xml_path.read_text(encoding="utf-8"), args.classes, mapping)
        (args.out / f"{xml_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        kept += len(lines)
    print(f"Converted {len(files)} annotations, kept {kept} boxes -> {args.out}")


if __name__ == "__main__":
    main()
