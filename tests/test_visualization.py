"""Tests for bounding-box drawing and the synthetic demonstration image."""

import numpy as np
import pytest

from aeris.vision.visualization import (
    _label_text,
    _pixel_corners,
    create_synthetic_image,
    draw_bounding_boxes,
    manual_shape_annotations,
)


def test_synthetic_image_has_expected_geometry_and_pixels() -> None:
    image = create_synthetic_image()

    assert image.shape == (480, 640, 3)
    assert image.dtype == np.uint8
    assert image[0, 0].tolist() == [32, 32, 32]
    assert image[100, 100].tolist() == [0, 0, 220]
    assert image[160, 400].tolist() == [220, 160, 0]
    assert image[350, 300].tolist() == [0, 180, 0]


def test_manual_annotations_match_drawn_shapes() -> None:
    labels = [label for _box, label in manual_shape_annotations()]
    assert labels == ["rectangle", "circle", "bar"]


def test_draw_preserves_the_original_image() -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    before = image.copy()

    drawn = draw_bounding_boxes(image, [(5, 5, 20, 25)], labels=["box"], confidences=[0.91])

    assert drawn is not image
    assert np.array_equal(image, before)
    assert not np.array_equal(drawn, image)


def test_empty_box_list_returns_an_equal_copy() -> None:
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    drawn = draw_bounding_boxes(image, [])
    assert drawn is not image
    assert np.array_equal(drawn, image)


def test_partially_out_of_bounds_box_is_clipped_and_drawn() -> None:
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    drawn = draw_bounding_boxes(image, [(-10.2, -4.4, 12.2, 15.6)])
    assert not np.array_equal(drawn, image)
    assert _pixel_corners((-10.2, -4.4, 12.2, 15.6), 50, 50) == (0, 0, 12, 16)


def test_fully_out_of_bounds_box_is_skipped() -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    drawn = draw_bounding_boxes(image, [(40.2, 25.2, 55.8, 40.4)])
    assert np.array_equal(drawn, image)
    assert _pixel_corners((40.2, 25.2, 55.8, 40.4), 30, 20) is None


def test_rounding_uses_nearest_integer_before_clipping() -> None:
    assert _pixel_corners((1.2, 1.2, 10.8, 15.1), 20, 20) == (1, 1, 11, 15)


@pytest.mark.parametrize(
    "box",
    [
        (10, 10, 10, 20),
        (5, 8, 4, 12),
        (0, 0, 5, float("nan")),
        (0, 0, float("inf"), 5),
    ],
)
def test_invalid_boxes_raise(box: tuple[float, float, float, float]) -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        draw_bounding_boxes(image, [box])


def test_single_flat_box_is_rejected() -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="sequence of xyxy"):
        draw_bounding_boxes(image, (1, 1, 5, 5))  # type: ignore[arg-type]


def test_label_and_confidence_lengths_must_match_boxes() -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    boxes = [(1, 1, 5, 5), (6, 6, 10, 10)]
    with pytest.raises(ValueError, match="labels"):
        draw_bounding_boxes(image, boxes, labels=["only-one"])
    with pytest.raises(ValueError, match="confidences"):
        draw_bounding_boxes(image, boxes, confidences=[0.5])


def test_label_near_the_right_edge_is_shifted_inside() -> None:
    image = np.zeros((80, 200, 3), dtype=np.uint8)
    drawn = draw_bounding_boxes(
        image,
        [(170, 30, 198, 70)],
        labels=["person"],
        confidences=[0.91],
    )
    white = np.all(drawn == (255, 255, 255), axis=2)
    text_columns = np.where(white)[1]
    assert text_columns.size > 0
    assert int(text_columns.min()) < 170


def test_label_text_formats_confidence_for_display() -> None:
    assert _label_text("person", 0.9123) == "person 0.91"
    assert _label_text("rectangle", None) == "rectangle"
    assert _label_text(None, 0.5) == "0.50"
    assert _label_text(None, None) == ""
