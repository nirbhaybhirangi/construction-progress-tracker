"""Train VGG16 and/or ResNet50 stage classifiers and compare them head-to-head on the test split.

Requires the ml extra: pip install -e ".[ml]"

Usage:
    python scripts/train_classifier.py --manifest datasets/stages/manifest.csv \
        --root datasets/stages --arch vgg16 resnet50 --epochs 15 --out runs/classifier

The manifest needs a split column (scripts/split_dataset.py). Do not train on the synthetic demo
images and report the result as accuracy: they are five drawings of one scene.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from cpt import STAGES
from cpt.classifier_training import evaluate_checkpoint, train_classifier
from cpt.dataset import read_manifest
from cpt.metrics import format_confusion_matrix
from cpt.stage_classifier import ARCHITECTURES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="image root (default: manifest folder)")
    parser.add_argument("--arch", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests)")
    parser.add_argument("--fine-tune", action="store_true", help="train all layers, not just head")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/classifier"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    rows = read_manifest(args.manifest)
    root = args.root or args.manifest.parent
    summary = {}
    for arch in args.arch:
        checkpoint = train_classifier(
            rows,
            root,
            arch,
            args.out / arch,
            STAGES,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            pretrained=not args.no_pretrained,
            freeze_backbone=not args.fine_tune,
            device=args.device,
            num_workers=args.num_workers,
        )
        metrics = evaluate_checkpoint(checkpoint, rows, root, "test", args.batch_size, args.device)
        summary[arch] = metrics.model_dump()
        print(f"\n[{arch}] test accuracy={metrics.accuracy:.4f} macro-F1={metrics.macro_f1:.4f}")
        print(format_confusion_matrix(metrics))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n| model | accuracy | macro precision | macro recall | macro F1 |")
    print("|---|---|---|---|---|")
    for arch, m in summary.items():
        print(
            f"| {arch} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | "
            f"{m['macro_recall']:.4f} | {m['macro_f1']:.4f} |"
        )


if __name__ == "__main__":
    main()
