"""Upload validation and pre-processing (paper Section IV, eqs. 2-4).

The first block of the paper's Fig. 2 flow: resize and normalise the image, reject it when it is
blurred (low variance of the Laplacian) or badly exposed (mean brightness out of range).
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from cpt.config import ValidationConfig

logger = logging.getLogger(__name__)

CLEARER_IMAGE_MESSAGE = "Please upload a clearer image"

# ImageNet statistics in RGB order, used when the CNN expects them (transfer learning).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageLoadError(ValueError):
    """Raised when a file cannot be decoded as an image."""


class ValidationResult(BaseModel):
    """Outcome of the upload validation step."""

    valid: bool
    message: str
    reasons: list[str]
    blur_variance: float
    mean_brightness: float
    blur_threshold: float
    brightness_range: tuple[float, float]


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as a BGR uint8 array.

    ``cv2.imread`` cannot open non-ASCII paths on Windows, so the bytes are read with numpy and
    decoded in memory.
    """
    path = Path(path)
    if not path.is_file():
        raise ImageLoadError(f"Image not found: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    return decode_image(data.tobytes(), source=str(path))


def decode_image(data: bytes, source: str = "<bytes>") -> np.ndarray:
    """Decode encoded image bytes (JPEG, PNG, ...) to a BGR uint8 array."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise ImageLoadError(f"Could not decode image: {source}")
    return image


def save_image(path: str | Path, image: np.ndarray, quality: int = 90) -> Path:
    """Write ``image`` to ``path`` (format from the extension); works with non-ASCII paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in {".jpg", ".jpeg"} else []
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise ValueError(f"Could not encode image as {ext}")
    encoded.tofile(str(path))
    return path


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert BGR (or already grey) to a single-channel uint8 image."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    """Resize keeping the aspect ratio so that the result is ``width`` pixels wide."""
    h, w = image.shape[:2]
    if w == width:
        return image
    height = max(1, round(h * width / w))
    interpolation = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def resize_to_input(image: np.ndarray, size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Resize to the model input size ``(width, height)``."""
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def zscore_normalize(
    image: np.ndarray,
    mean: float | tuple[float, ...] | None = None,
    std: float | tuple[float, ...] | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Eq. (2): ``I_norm = (I - mu) / sigma``.

    With ``mean``/``std`` left as ``None`` the image's own statistics are used (per-image
    standardisation, as written in the paper). Passing dataset statistics (for example ImageNet
    per-channel values on a 0-1 scale) gives the normalisation pretrained CNNs expect.
    """
    data = image.astype(np.float32)
    if mean is None or std is None:
        mu = float(data.mean())
        sigma = float(data.std())
        return (data - mu) / max(sigma, eps)
    data = data / 255.0
    mu_arr = np.asarray(mean, dtype=np.float32)
    sigma_arr = np.maximum(np.asarray(std, dtype=np.float32), eps)
    return (data - mu_arr) / sigma_arr


def laplacian_variance(gray: np.ndarray) -> float:
    """Eq. (3): variance of the Laplacian, ``1/N * sum_i (lap_i - mean(lap))^2``."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.mean((lap - lap.mean()) ** 2))


def mean_brightness(gray: np.ndarray) -> float:
    """Mean grey level (0-255)."""
    return float(gray.mean())


def validate_image(image: np.ndarray, config: ValidationConfig | None = None) -> ValidationResult:
    """Run the blur (eq. 4) and brightness checks on a BGR image."""
    cfg = config or ValidationConfig()
    gray = to_gray(resize_to_width(image, cfg.analysis_width))
    blur_var = laplacian_variance(gray)
    brightness = mean_brightness(gray)

    reasons: list[str] = []
    if blur_var < cfg.blur_threshold:
        reasons.append(
            f"image is blurred: Laplacian variance {blur_var:.1f} is below the threshold "
            f"T = {cfg.blur_threshold:.1f}"
        )
    if brightness < cfg.brightness_low:
        reasons.append(
            f"image is too dark: mean brightness {brightness:.1f} is below {cfg.brightness_low:.1f}"
        )
    elif brightness > cfg.brightness_high:
        reasons.append(
            f"image is too bright: mean brightness {brightness:.1f} is above "
            f"{cfg.brightness_high:.1f}"
        )

    valid = not reasons
    message = "Image accepted" if valid else f"{CLEARER_IMAGE_MESSAGE}: {'; '.join(reasons)}."
    if not valid:
        logger.info("Validation rejected image: %s", "; ".join(reasons))
    return ValidationResult(
        valid=valid,
        message=message,
        reasons=reasons,
        blur_variance=round(blur_var, 2),
        mean_brightness=round(brightness, 2),
        blur_threshold=cfg.blur_threshold,
        brightness_range=(cfg.brightness_low, cfg.brightness_high),
    )


def preprocess_for_model(
    image: np.ndarray,
    size: tuple[int, int] = (224, 224),
    imagenet_stats: bool = True,
) -> np.ndarray:
    """Resize and z-score normalise a BGR image; returns an RGB float32 HWC array."""
    rgb = cv2.cvtColor(resize_to_input(image, size), cv2.COLOR_BGR2RGB)
    if imagenet_stats:
        return zscore_normalize(rgb, IMAGENET_MEAN, IMAGENET_STD)
    return zscore_normalize(rgb)
