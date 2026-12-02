"""Training and evaluation loops for the stage classifier (requires the ``[ml]`` extra).

Used by ``scripts/train_classifier.py`` and ``scripts/evaluate_classifier.py``. Augmentations
follow the paper: rotation, scaling with random crop, Gaussian blur, brightness and contrast.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from cpt.dataset import ManifestRow
from cpt.metrics import ClassificationMetrics, classification_metrics
from cpt.preprocessing import IMAGENET_MEAN, IMAGENET_STD, load_image, preprocess_for_model
from cpt.stage_classifier import build_model, save_checkpoint

logger = logging.getLogger(__name__)


def train_transforms(size: int = 224) -> v2.Compose:
    """Online augmentation for training images (RGB uint8 HWC numpy in, tensor out)."""
    return v2.Compose(
        [
            v2.ToImage(),
            v2.RandomResizedCrop(size, scale=(0.6, 1.0), antialias=True),  # scale + random crop
            v2.RandomRotation(10),
            v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
            v2.ColorJitter(brightness=0.3, contrast=0.3),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class StageDataset(Dataset):
    """Images listed in a manifest, labelled by stage index."""

    def __init__(
        self,
        rows: Sequence[ManifestRow],
        root: Path,
        class_names: Sequence[str],
        train: bool,
        size: int = 224,
    ) -> None:
        self.rows = list(rows)
        self.root = root
        self.class_names = list(class_names)
        self.size = size
        self.transform = train_transforms(size) if train else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image = load_image(self.root / row.path)
        label = self.class_names.index(row.stage)
        if self.transform is None:
            # Exactly the preprocessing used at inference time (StageClassifier.predict).
            array = preprocess_for_model(image, (self.size, self.size), imagenet_stats=True)
            return torch.from_numpy(array.transpose(2, 0, 1).copy()), label
        rgb = image[:, :, ::-1].copy()
        return self.transform(rgb), label


def _rows(rows: Sequence[ManifestRow], split: str) -> list[ManifestRow]:
    selected = [row for row in rows if row.split == split]
    if not selected:
        raise ValueError(f"No rows in split '{split}'; run scripts/split_dataset.py first")
    return selected


@torch.no_grad()
def predict_labels(
    model: torch.nn.Module, loader: DataLoader, device: str
) -> tuple[list[int], list[int]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in loader:
        logits = model(images.to(device))
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_true.extend(labels.tolist())
    return y_true, y_pred


def train_classifier(
    rows: Sequence[ManifestRow],
    root: Path,
    arch: str,
    out_dir: Path,
    class_names: Sequence[str],
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    device: str = "cpu",
    num_workers: int = 0,
    seed: int = 0,
) -> Path:
    """Train one architecture; keep the checkpoint with the best validation accuracy."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_loader = DataLoader(
        StageDataset(_rows(rows, "train"), root, class_names, train=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        StageDataset(_rows(rows, "val"), root, class_names, train=False),
        batch_size=batch_size,
        num_workers=num_workers,
    )
    model = build_model(arch, len(class_names), pretrained, freeze_backbone).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best_acc = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        start, total_loss, seen = time.time(), 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(labels)
            seen += len(labels)
        y_true, y_pred = predict_labels(model, val_loader, device)
        val_acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(seen, 1),
                "val_accuracy": val_acc,
                "seconds": round(time.time() - start, 1),
            }
        )
        logger.info(
            "[%s] epoch %d/%d loss=%.4f val_acc=%.4f",
            arch,
            epoch,
            epochs,
            history[-1]["train_loss"],
            val_acc,
        )
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(
                best_path,
                model,
                arch,
                list(class_names),
                extra={"epoch": epoch, "val_accuracy": val_acc},
            )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return best_path


def evaluate_checkpoint(
    checkpoint: Path,
    rows: Sequence[ManifestRow],
    root: Path,
    split: str = "test",
    batch_size: int = 16,
    device: str = "cpu",
) -> ClassificationMetrics:
    """Accuracy, macro P/R/F1 and confusion matrix of a checkpoint on one split."""
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    class_names = payload["class_names"]
    model = build_model(payload["arch"], len(class_names), pretrained=False, freeze_backbone=False)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    loader = DataLoader(
        StageDataset(_rows(rows, split), root, class_names, train=False), batch_size=batch_size
    )
    y_true, y_pred = predict_labels(model, loader, device)
    return classification_metrics(y_true, y_pred, class_names)
