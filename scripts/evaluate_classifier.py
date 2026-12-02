"""Evaluate stage-classifier checkpoints: accuracy, macro P/R/F1 and confusion matrix.

Requires the ml extra: pip install -e ".[ml]"

Usage:
    python scripts/evaluate_classifier.py --manifest datasets/stages/manifest.csv \
        --checkpoint runs/classifier/vgg16/best.pt runs/classifier/resnet50/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cpt.classifier_training import evaluate_checkpoint
from cpt.dataset import read_manifest
from cpt.metrics import format_confusion_matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="image root (default: manifest folder)")
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", type=Path, help="optional path for a JSON report")
    args = parser.parse_args()

    rows = read_manifest(args.manifest)
    root = args.root or args.manifest.parent
    report = {}
    for checkpoint in args.checkpoint:
        metrics = evaluate_checkpoint(checkpoint, rows, root, args.split, device=args.device)
        report[str(checkpoint)] = metrics.model_dump()
        print(f"\n{checkpoint} on {args.split} ({metrics.n_samples} images)")
        print(f"accuracy        {metrics.accuracy:.4f}")
        print(f"macro precision {metrics.macro_precision:.4f}")
        print(f"macro recall    {metrics.macro_recall:.4f}")
        print(f"macro F1        {metrics.macro_f1:.4f}")
        print(format_confusion_matrix(metrics))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
