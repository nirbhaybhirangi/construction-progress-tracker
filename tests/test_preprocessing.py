from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from cpt.config import (
    CONFIG_DIR_ENV,
    PipelineConfig,
    ValidationConfig,
    load_pipeline_config,
    load_yaml,
)
from cpt.preprocessing import (
    CLEARER_IMAGE_MESSAGE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageLoadError,
    laplacian_variance,
    load_image,
    preprocess_for_model,
    save_image,
    validate_image,
    zscore_normalize,
)


def test_zscore_uses_image_statistics_by_default() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    normalized = zscore_normalize(image)
    assert normalized.dtype == np.float32
    assert abs(float(normalized.mean())) < 1e-4
    assert float(normalized.std()) == pytest.approx(1.0, abs=1e-4)


def test_zscore_with_dataset_statistics() -> None:
    image = np.full((4, 4, 3), 255, np.uint8)
    normalized = zscore_normalize(image, IMAGENET_MEAN, IMAGENET_STD)
    expected = (1.0 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    np.testing.assert_allclose(normalized[0, 0], expected, rtol=1e-5)


def test_zscore_constant_image_does_not_divide_by_zero() -> None:
    normalized = zscore_normalize(np.full((8, 8), 120, np.uint8))
    assert np.all(np.isfinite(normalized))
    assert np.all(normalized == 0)


def test_laplacian_variance_matches_equation_3() -> None:
    rng = np.random.default_rng(1)
    gray = rng.integers(0, 256, size=(40, 40), dtype=np.uint8)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    manual = np.sum((lap - lap.mean()) ** 2) / lap.size
    assert laplacian_variance(gray) == pytest.approx(manual)


def test_blurring_lowers_laplacian_variance(images: dict[str, np.ndarray]) -> None:
    gray = cv2.cvtColor(images["04_brickwork"], cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (0, 0), 3)
    assert laplacian_variance(blurred) < laplacian_variance(gray) / 5


def test_sharp_synthetic_frames_are_accepted(images: dict[str, np.ndarray]) -> None:
    for name, image in images.items():
        if name.startswith("invalid"):
            continue
        result = validate_image(image)
        assert result.valid, (name, result.reasons)
        assert result.message == "Image accepted"


def test_blurred_frame_is_rejected_with_reason(images: dict[str, np.ndarray]) -> None:
    result = validate_image(images["invalid_blurred"])
    assert not result.valid
    assert result.message.startswith(CLEARER_IMAGE_MESSAGE)
    assert any("blurred" in reason for reason in result.reasons)
    assert result.blur_variance < result.blur_threshold


def test_dark_frame_is_rejected_for_brightness(images: dict[str, np.ndarray]) -> None:
    result = validate_image(images["invalid_too_dark"])
    assert not result.valid
    assert any("too dark" in reason for reason in result.reasons)


def test_overexposed_frame_is_rejected() -> None:
    bright = np.full((480, 640, 3), 250, np.uint8)
    bright[::8, :] = 200  # some structure so only brightness fails
    result = validate_image(bright)
    assert any("too bright" in reason for reason in result.reasons)


def test_thresholds_are_configurable(images: dict[str, np.ndarray]) -> None:
    strict = ValidationConfig(blur_threshold=1e9)
    assert not validate_image(images["04_brickwork"], strict).valid
    lenient = ValidationConfig(blur_threshold=0.0, brightness_low=0.0)
    assert validate_image(images["invalid_too_dark"], lenient).valid


def test_preprocess_for_model_shape() -> None:
    image = np.zeros((480, 640, 3), np.uint8)
    tensor = preprocess_for_model(image, size=(224, 224))
    assert tensor.shape == (224, 224, 3)
    assert tensor.dtype == np.float32


def test_save_and_load_roundtrip_with_non_ascii_path(tmp_path: Path) -> None:
    image = np.zeros((20, 30, 3), np.uint8)
    image[5:15, 10:20] = (0, 128, 255)
    path = save_image(tmp_path / "साइट" / "frame.png", image)
    np.testing.assert_array_equal(load_image(path), image)


def test_load_image_errors(tmp_path: Path) -> None:
    with pytest.raises(ImageLoadError, match="not found"):
        load_image(tmp_path / "missing.jpg")
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image", encoding="utf-8")
    with pytest.raises(ImageLoadError, match="decode"):
        load_image(bad)


def test_shipped_pipeline_yaml_matches_defaults(config_dir: Path) -> None:
    from_file = PipelineConfig.model_validate(load_yaml(config_dir / "pipeline.yaml"))
    assert from_file == PipelineConfig()


def test_config_dir_from_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "pipeline.yaml").write_text("validation:\n  blur_threshold: 42\n", "utf-8")
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    assert load_pipeline_config().validation.blur_threshold == 42


def test_unknown_config_keys_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "pipeline.yaml").write_text("validation:\n  blur_treshold: 42\n", "utf-8")
    with pytest.raises(ValueError, match="blur_treshold"):
        load_pipeline_config(tmp_path)
