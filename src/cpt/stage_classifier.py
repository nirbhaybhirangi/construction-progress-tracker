"""Construction stage classification with transfer learning (VGG16 or ResNet50).

The paper proposes CNNs pretrained on ImageNet, with the classification head replaced to predict
the five stages (foundation, framework, brickwork, plastering, finishing). torch/torchvision are
optional (``pip install -e ".[ml]"``); this module can be imported without them, and the pipeline
runs without a classifier by using a manually supplied stage (or comparison-only mode).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from pydantic import BaseModel

from cpt import STAGES
from cpt.preprocessing import preprocess_for_model

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

ARCHITECTURES: tuple[str, ...] = ("vgg16", "resnet50")


class MissingDependencyError(ImportError):
    """An optional extra is needed for this feature."""


def require_torch() -> tuple[Any, Any]:
    """Import torch and torchvision or explain how to install them."""
    try:
        import torch
        import torchvision
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise MissingDependencyError(
            'The stage classifier needs PyTorch. Install the extra with: pip install -e ".[ml]"'
        ) from exc
    return torch, torchvision


class StagePrediction(BaseModel):
    stage: str
    confidence: float
    probabilities: dict[str, float]


class StagePredictor(Protocol):
    """Anything that can predict a construction stage from a BGR image."""

    def predict(self, image: np.ndarray) -> StagePrediction: ...


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


def probabilities_to_prediction(probs: np.ndarray, class_names: list[str]) -> StagePrediction:
    """Map a probability vector to the most likely stage."""
    if len(probs) != len(class_names):
        raise ValueError(f"Got {len(probs)} probabilities for {len(class_names)} classes")
    best = int(np.argmax(probs))
    return StagePrediction(
        stage=class_names[best],
        confidence=round(float(probs[best]), 4),
        probabilities={
            name: round(float(p), 4) for name, p in zip(class_names, probs, strict=True)
        },
    )


def build_model(
    arch: str,
    num_classes: int = len(STAGES),
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> torch.nn.Module:
    """Create VGG16 or ResNet50 with a new ``num_classes`` head (transfer learning).

    With ``pretrained`` the ImageNet weights are downloaded by torchvision on first use. With
    ``freeze_backbone`` only the new head is trained, which suits small labelled datasets.
    """
    torch, torchvision = require_torch()
    models = torchvision.models
    if arch == "vgg16":
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        model.classifier[6] = torch.nn.Linear(model.classifier[6].in_features, num_classes)
    elif arch == "resnet50":
        model = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture {arch!r}; choose one of {ARCHITECTURES}")
    return model


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    arch: str,
    class_names: list[str],
    input_size: tuple[int, int] = (224, 224),
    extra: dict[str, Any] | None = None,
) -> Path:
    torch, _ = require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": arch,
        "class_names": list(class_names),
        "input_size": list(input_size),
        "state_dict": model.state_dict(),
        "extra": extra or {},
    }
    torch.save(payload, path)
    return path


class StageClassifier:
    """Inference wrapper around a trained checkpoint."""

    def __init__(
        self,
        model: torch.nn.Module,
        class_names: list[str],
        arch: str,
        input_size: tuple[int, int] = (224, 224),
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.class_names = list(class_names)
        self.arch = arch
        self.input_size = input_size
        self.device = device

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> StageClassifier:
        torch, _ = require_torch()
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        model = build_model(
            payload["arch"], len(payload["class_names"]), pretrained=False, freeze_backbone=False
        )
        model.load_state_dict(payload["state_dict"])
        logger.info("Loaded %s stage classifier from %s", payload["arch"], path)
        input_size = (int(payload["input_size"][0]), int(payload["input_size"][1]))
        return cls(model, payload["class_names"], payload["arch"], input_size, device)

    def predict(self, image: np.ndarray) -> StagePrediction:
        """Predict the stage of a BGR image."""
        torch, _ = require_torch()
        array = preprocess_for_model(image, self.input_size, imagenet_stats=True)
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)[0].cpu().numpy()
        return probabilities_to_prediction(softmax(logits), self.class_names)
