"""Semi-automatic labelling: run a YOLO model over a folder and write YOLO pre-annotations.

The paper proposes letting a model draw first-pass boxes that people then correct in an
annotation tool. This script writes one ``<image>.txt`` per image plus ``classes.txt``, the
"YOLO 1.1" layout that CVAT imports and that Roboflow accepts when uploaded with the images.

Requires the yolo extra: pip install -e ".[yolo]"

Usage:
    python scripts/prelabel.py --images datasets/raw/site_photos --weights best.pt \
        --out datasets/prelabels --conf 0.3 --map scaffold=scaffolding

Pre-labels are only as good as the model: a COCO-pretrained model knows no construction elements,
so start from weights fine-tuned on a construction dataset (docs/datasets.md) and review every box.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cpt.dataset import IMAGE_EXTENSIONS
from cpt.element_detector import ELEMENT_CLASSES, YoloElementDetector, to_yolo_lines
from cpt.preprocessing import load_image


def parse_map(pairs: list[str]) -> dict[str, str]:
    mapping = {}
    for pair in pairs:
        source, _, target = pair.partition("=")
        if not source or not target:
            raise SystemExit(f"--map expects source=target, got {pair!r}")
        mapping[source] = target
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--weights", required=True, help="YOLO weights (.pt)")
    parser.add_argument("--out", type=Path, required=True, help="folder for .txt labels")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--classes", nargs="+", default=list(ELEMENT_CLASSES))
    parser.add_argument("--map", nargs="*", default=[], help="rename labels: model=dataset")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    detector = YoloElementDetector(args.weights, args.conf, parse_map(args.map), args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "classes.txt").write_text("\n".join(args.classes) + "\n", encoding="utf-8")
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    boxes = 0
    for path in images:
        image = load_image(path)
        height, width = image.shape[:2]
        lines = to_yolo_lines(detector.detect(image), width, height, args.classes)
        (args.out / f"{path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        boxes += len(lines)
    print(f"Pre-labelled {len(images)} images with {boxes} boxes -> {args.out}")


if __name__ == "__main__":
    main()
