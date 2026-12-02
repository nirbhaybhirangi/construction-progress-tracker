"""Stage classifier: numpy post-processing always; model code only when torch is installed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cpt import STAGES
from cpt.stage_classifier import probabilities_to_prediction, softmax


def test_softmax_is_a_distribution() -> None:
    probs = softmax(np.array([1.0, 2.0, 3.0, 1000.0]))
    assert probs.sum() == pytest.approx(1.0)
    assert int(np.argmax(probs)) == 3


def test_prediction_maps_argmax_to_stage() -> None:
    probs = np.array([0.05, 0.1, 0.7, 0.1, 0.05])
    prediction = probabilities_to_prediction(probs, list(STAGES))
    assert prediction.stage == "brickwork"
    assert prediction.confidence == pytest.approx(0.7)
    assert set(prediction.probabilities) == set(STAGES)


def test_prediction_rejects_wrong_length() -> None:
    with pytest.raises(ValueError, match="probabilities"):
        probabilities_to_prediction(np.array([0.5, 0.5]), list(STAGES))


def test_missing_torch_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from cpt import stage_classifier

    real_import = builtins.__import__

    def fake_import(name: str, *args, **kwargs):
        if name in {"torch", "torchvision"}:
            raise ImportError(f"No module named {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(stage_classifier.MissingDependencyError, match=r"\.\[ml\]"):
        stage_classifier.require_torch()


@pytest.mark.parametrize("arch", ["resnet50", "vgg16"])
def test_build_model_replaces_head(arch: str) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from cpt.stage_classifier import build_model

    model = build_model(arch, num_classes=5, pretrained=False, freeze_backbone=True)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(name.startswith(("fc.", "classifier.6.")) for name in trainable)


def test_checkpoint_roundtrip_predicts_a_stage(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from cpt.stage_classifier import StageClassifier, build_model, save_checkpoint

    model = build_model("resnet50", 5, pretrained=False)
    path = save_checkpoint(tmp_path / "best.pt", model, "resnet50", list(STAGES))
    classifier = StageClassifier.from_checkpoint(path)
    prediction = classifier.predict(np.zeros((120, 160, 3), np.uint8))
    assert prediction.stage in STAGES
    assert 0.0 <= prediction.confidence <= 1.0
