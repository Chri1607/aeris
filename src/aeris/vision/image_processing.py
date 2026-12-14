"""Load, describe, convert, resize, crop, and save images.

Images in this module are NumPy arrays. A color image has shape
``(height, width, channels)``, written H × W × C. Pixel values loaded and
saved here are ``uint8``: each channel is an integer from 0 to 255.

OpenCV loads color images in BGR order, so channel 0 is blue, channel 1 is
green, and channel 2 is red. RGB reverses that order. The array itself does
not record which order it uses; the caller has to track it. ``save_image``
writes the array unchanged, and OpenCV interprets a 3-channel array as BGR.

The origin is the top-left pixel. ``x`` increases to the right and selects a
column. ``y`` increases downward and selects a row. NumPy indexing is
therefore ``image[y, x]``. OpenCV size arguments use the opposite order,
``(width, height)``.

Resizing builds a new sampling grid of the requested width and height. It does
not keep a one-pixel-to-one-pixel mapping, and it does not preserve aspect
ratio unless the requested size has the same ratio as the source. A point or
box measured on the original image must be scaled before it is used on the
resized image.

Cropping uses NumPy slicing ``image[y_min:y_max, x_min:x_max]``. The interval
is half-open: the pixel at ``x_min`` is included and the pixel at ``x_max`` is
not. The returned crop is a copy, so later writes do not modify the source.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class ImageError(Exception):
    """Raised when an image cannot be loaded, validated, transformed, or saved."""


@dataclass(frozen=True)
class ImageInfo:
    """Basic properties of an H × W or H × W × C image."""

    width: int
    height: int
    channels: int
    shape: tuple[int, ...]
    dtype: str


def validate_image(image: np.ndarray) -> None:
    """Raise ``ImageError`` unless ``image`` is a non-empty uint8 image array.

    Accepted shapes are H × W (one channel) and H × W × C with 1, 3, or 4
    channels.
    """
    if not isinstance(image, np.ndarray):
        raise ImageError("Expected a NumPy array.")
    if image.ndim not in (2, 3) or image.size == 0:
        raise ImageError("Expected a non-empty array of shape H x W or H x W x C.")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ImageError(
            f"Expected 1, 3, or 4 channels, received {image.shape[2]}."
        )
    if image.dtype != np.uint8:
        raise ImageError(f"Expected uint8 pixel values, received dtype {image.dtype}.")


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from ``path`` as a NumPy array.

    The file is read with ``cv2.IMREAD_UNCHANGED``, so a color photo stays
    BGR, a grayscale file stays a 2-D array, and an alpha channel is kept.
    Missing files and undecodable bytes raise ``ImageError``.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageError(f"Image file not found: {file_path}")
    image = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ImageError(f"Could not decode image: {file_path}")
    try:
        validate_image(image)
    except ImageError as exc:
        raise ImageError(f"Decoded image is not usable ({file_path}): {exc}") from exc
    return image


def describe_image(image: np.ndarray) -> ImageInfo:
    """Return width, height, channel count, shape, and dtype.

    Width is the number of columns and height is the number of rows. A 2-D
    array is reported as one channel.
    """
    validate_image(image)
    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    return ImageInfo(
        width=int(width),
        height=int(height),
        channels=channels,
        shape=tuple(int(value) for value in image.shape),
        dtype=str(image.dtype),
    )


def _require_bgr_or_rgb(image: np.ndarray) -> None:
    """Require a 3-channel uint8 array before a channel swap."""
    validate_image(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ImageError("Color conversion requires an H x W x 3 array.")


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Return a new array with BGR channels reordered to RGB.

    The input is not modified. This function cannot detect whether ``image``
    is actually BGR; it only swaps channel 0 with channel 2.
    """
    _require_bgr_or_rgb(image)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Return a new array with RGB channels reordered to BGR.

    The input is not modified. Apply this before ``save_image`` when the
    array is RGB, because OpenCV writes channel 0 as blue.
    """
    _require_bgr_or_rgb(image)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def _require_positive_int(value: object, name: str) -> int:
    """Return ``value`` when it is a positive integer and not a boolean."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ImageError(f"{name} must be a positive integer.")
    return value


def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize ``image`` to ``width`` by ``height`` pixels.

    OpenCV receives the size as ``(width, height)``. The returned shape is
    ``(height, width)`` or ``(height, width, channels)``. Interpolation is
    bilinear (``cv2.INTER_LINEAR``), so new pixel values are sampled from the
    source rather than copied one-for-one. Aspect ratio is not preserved
    unless ``width / height`` matches the source.
    """
    validate_image(image)
    target_width = _require_positive_int(width, "Resize width")
    target_height = _require_positive_int(height, "Resize height")
    return cv2.resize(
        image,
        (target_width, target_height),
        interpolation=cv2.INTER_LINEAR,
    )


def crop_image(
    image: np.ndarray,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
) -> np.ndarray:
    """Crop the half-open rectangle ``[x_min, x_max) × [y_min, y_max)``.

    Coordinates are integer pixel indices. They must satisfy
    ``0 <= x_min < x_max <= width`` and ``0 <= y_min < y_max <= height``.
    The slice is copied so the crop does not share memory with ``image``.
    """
    validate_image(image)
    coords = {
        "x_min": x_min,
        "y_min": y_min,
        "x_max": x_max,
        "y_max": y_max,
    }
    for name, value in coords.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ImageError(f"Crop coordinate {name} must be an integer.")
    height, width = image.shape[:2]
    if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
        raise ImageError(
            "Crop coordinates must satisfy "
            "0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height. "
            f"Received {(x_min, y_min, x_max, y_max)} for width {width} and height {height}."
        )
    return image[y_min:y_max, x_min:x_max].copy()


def save_image(image: np.ndarray, path: str | Path) -> None:
    """Save ``image`` to ``path``, creating parent directories if needed.

    A 3-channel array is written as BGR. Convert RGB arrays with
    ``rgb_to_bgr`` first. The write fails with ``ImageError`` when OpenCV
    rejects the path or the encoding.
    """
    validate_image(image)
    file_path = Path(path)
    if file_path.exists() and file_path.is_dir():
        raise ImageError(f"Output path is a directory: {file_path}")
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ImageError(f"Could not create output directory for {file_path}: {exc}") from exc
    if not cv2.imwrite(str(file_path), image):
        raise ImageError(f"Could not save image: {file_path}")
