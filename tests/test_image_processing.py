"""Tests for image loading, color order, resize, crop, and saving."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from aeris.vision.image_processing import (
    ImageError,
    bgr_to_rgb,
    crop_image,
    describe_image,
    load_image,
    resize_image,
    rgb_to_bgr,
    save_image,
)


def _color_image() -> np.ndarray:
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[1, 2] = (10, 20, 30)
    return image


def test_load_and_save_round_trip(tmp_path: Path) -> None:
    source = _color_image()
    path = tmp_path / "sample.png"
    save_image(source, path)

    loaded = load_image(path)
    info = describe_image(loaded)

    assert np.array_equal(loaded, source)
    assert info.width == 8
    assert info.height == 6
    assert info.channels == 3
    assert info.shape == (6, 8, 3)
    assert info.dtype == "uint8"


def test_save_creates_parent_directory(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "image.png"
    save_image(_color_image(), path)
    assert path.is_file()


def test_missing_image_raises(tmp_path: Path) -> None:
    missing = tmp_path / "missing.png"
    with pytest.raises(ImageError, match="not found"):
        load_image(missing)


def test_corrupted_image_raises(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"this is not an image")
    with pytest.raises(ImageError, match="Could not decode"):
        load_image(path)


def test_bgr_rgb_conversion_uses_known_pixel() -> None:
    bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)
    original = bgr.copy()

    rgb = bgr_to_rgb(bgr)
    restored = rgb_to_bgr(rgb)

    assert rgb[0, 0].tolist() == [30, 20, 10]
    assert np.array_equal(bgr, original)
    assert np.array_equal(restored, bgr)
    assert rgb is not bgr


def test_color_conversion_rejects_grayscale() -> None:
    gray = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises(ImageError, match="H x W x 3"):
        bgr_to_rgb(gray)


def test_resize_shape_and_input_preservation() -> None:
    image = _color_image()
    before = image.copy()

    resized = resize_image(image, 4, 3)

    assert resized.shape == (3, 4, 3)
    assert resized.dtype == np.uint8
    assert np.array_equal(image, before)


@pytest.mark.parametrize(
    "width, height",
    [(0, 10), (-1, 10), (10, 0), (True, 10)],
)
def test_resize_rejects_invalid_dimensions(width: int, height: int) -> None:
    with pytest.raises(ImageError, match="positive integer"):
        resize_image(_color_image(), width, height)


def test_crop_values_are_half_open_and_independent() -> None:
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)

    cropped = crop_image(image, 1, 0, 3, 2)

    assert cropped.shape == (2, 2)
    assert np.array_equal(cropped, np.array([[1, 2], [5, 6]], dtype=np.uint8))
    cropped[:] = 0
    assert image[0, 1] == 1


@pytest.mark.parametrize(
    "coords",
    [
        (1, 0, 1, 2),
        (-1, 0, 2, 2),
        (0, 0, 5, 2),
        (0, 2, 2, 1),
        (0.5, 0, 2, 2),
    ],
)
def test_crop_rejects_invalid_coordinates(coords: tuple[float, float, float, float]) -> None:
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)
    with pytest.raises(ImageError):
        crop_image(image, *coords)  # type: ignore[arg-type]


def test_describe_grayscale_reports_one_channel() -> None:
    info = describe_image(np.zeros((5, 7), dtype=np.uint8))
    assert info.width == 7
    assert info.height == 5
    assert info.channels == 1
    assert info.shape == (5, 7)


def test_invalid_arrays_are_rejected() -> None:
    with pytest.raises(ImageError):
        describe_image(np.zeros((2, 2), dtype=np.float32))  # type: ignore[arg-type]
    with pytest.raises(ImageError):
        describe_image(np.zeros((0, 2, 3), dtype=np.uint8))
    with pytest.raises(ImageError):
        describe_image([1, 2, 3])  # type: ignore[arg-type]


def test_save_failure_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "aeris.vision.image_processing.cv2.imwrite",
        lambda *_args, **_kwargs: False,
    )
    with pytest.raises(ImageError, match="Could not save"):
        save_image(_color_image(), tmp_path / "failed.png")


def test_save_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(ImageError, match="directory"):
        save_image(_color_image(), tmp_path)


def test_load_grayscale_png(tmp_path: Path) -> None:
    path = tmp_path / "gray.png"
    gray = np.arange(20, dtype=np.uint8).reshape(4, 5)
    assert cv2.imwrite(str(path), gray)
    loaded = load_image(path)
    info = describe_image(loaded)
    assert info.channels == 1
    assert np.array_equal(loaded, gray)
