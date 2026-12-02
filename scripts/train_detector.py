"""Fine-tune YOLOv8 for construction elements (walls, slabs, columns, scaffolding, rebar, brick).

Requires the yolo extra: pip install -e ".[yolo]"

Usage:
    python scripts/train_detector.py --data configs/detector_data.yaml --model yolov8n.pt \
        --epochs 50 --imgsz 640 --device cpu

Ultralytics downloads the starting weights (e.g. yolov8n.pt, COCO-pretrained) on first use and
writes results, including mAP50 and mAP50-95 on the val split, under runs/detector/<name>.
See docs/datasets.md for candidate datasets and the semi-automatic labelling workflow.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cpt.element_detector import train_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="Ultralytics data YAML")
    parser.add_argument("--model", default="yolov8n.pt", help="starting weights or model YAML")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", type=Path, default=Path("runs/detector"))
    parser.add_argument("--name", default="train")
    args = parser.parse_args()

    train_detector(
        args.data,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )
    print(f"Done. Best weights: {args.project / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
