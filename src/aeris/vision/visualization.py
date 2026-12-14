"""Draw bounding boxes and build a deterministic demonstration image.

Box coordinates use the xyxy format ``(x_min, y_min, x_max, y_max)`` in the
image coordinate system: the origin is the top-left, ``x`` grows right, and
``y`` grows down. Values may be continuous. Detection models often return
fractional coordinates in this same original-image frame.

Rendering needs integer pixel corners. Each coordinate is rounded to the
nearest integer, then clipped to the inclusive range ``[0, width - 1]`` and
``[0, height - 1]``. OpenCV's rectangle includes both corners. A box that
falls completely outside the image, or that covers no pixel after clipping,
is skipped. A box with non-finite values or with ``x_max <= x_min`` or
``y_max <= y_min`` is rejected.

Drawing always copies the input. The source array is not changed. A label that
would extend past the top or right edge is shifted back inside the frame so
the text stays readable. OpenCV still clips any stroke that cannot fit.
"""

from collections.abc import Sequence

import cv2
import numpy as np

from aeris.vision.image_processing import validate_image

# BGR colors. The index follows box order so repeated calls look the same.
_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (0, 180, 255),
    (0, 200, 0),
    (255, 160, 0),
    (0, 0, 230),
    (200, 0, 200),
)

_SYNTHETIC_SHAPES: tuple[tuple[tuple[int, int, int, int], str, tuple[int, int, int]], ...] = (
    ((40, 60, 200, 220), "rectangle", (0, 0, 220)),
    ((330, 90, 470, 230), "circle", (220, 160, 0)),
    ((250, 300, 520, 430), "bar", (0, 180, 0)),
)


def create_synthetic_image() -> np.ndarray:
    """Return a 640 × 480 BGR image of three filled shapes.

    The image is built only from fixed coordinates and colors. It is a
    teaching fixture for shape, channels, resize, crop, and manual boxes.
    The shapes are not detections and the image is not an evaluation set.
    """
    image = np.full((480, 640, 3), 32, dtype=np.uint8)
    rectangle, _, rectangle_color = _SYNTHETIC_SHAPES[0]
    cv2.rectangle(
        image,
        (rectangle[0], rectangle[1]),
        (rectangle[2], rectangle[3]),
        rectangle_color,
        thickness=-1,
    )
    circle_box, _, circle_color = _SYNTHETIC_SHAPES[1]
    center = (
        (circle_box[0] + circle_box[2]) // 2,
        (circle_box[1] + circle_box[3]) // 2,
    )
    radius = (circle_box[2] - circle_box[0]) // 2
    cv2.circle(image, center, radius, circle_color, thickness=-1)
    bar, _, bar_color = _SYNTHETIC_SHAPES[2]
    cv2.rectangle(
        image,
        (bar[0], bar[1]),
        (bar[2], bar[3]),
        bar_color,
        thickness=-1,
    )
    return image


def manual_shape_annotations() -> list[tuple[tuple[float, float, float, float], str]]:
    """Return hand-measured boxes around the shapes in ``create_synthetic_image``.

    These boxes are part of the fixture. They are not model predictions.
    """
    return [
        ((float(box[0]), float(box[1]), float(box[2]), float(box[3])), label)
        for box, label, _color in _SYNTHETIC_SHAPES
    ]


def draw_bounding_boxes(
    image: np.ndarray,
    boxes: Sequence[Sequence[float]],
    labels: Sequence[str] | None = None,
    confidences: Sequence[float] | None = None,
) -> np.ndarray:
    """Draw xyxy boxes on a copy of ``image`` and return the copy.

    ``labels`` and ``confidences``, when given, must contain one entry per
    box. Confidence is formatted with two decimal places on the label only;
    the function does not change the caller's numeric values. See the module
    docstring for rounding and out-of-bounds clipping.
    """
    validate_image(image)
    box_list = _coerce_boxes(boxes)
    if labels is not None and len(labels) != len(box_list):
        raise ValueError("labels must contain one entry per bounding box.")
    if confidences is not None and len(confidences) != len(box_list):
        raise ValueError("confidences must contain one entry per bounding box.")

    canvas = image.copy()
    height, width = canvas.shape[:2]
    for index, box in enumerate(box_list):
        corners = _pixel_corners(box, width, height)
        if corners is None:
            continue
        color = _PALETTE_BGR[index % len(_PALETTE_BGR)]
        x1, y1, x2, y2 = corners
        thickness = _line_thickness(canvas)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness=thickness)
        text = _label_text(
            None if labels is None else labels[index],
            None if confidences is None else confidences[index],
        )
        if text:
            _draw_label(canvas, text, x1, y1, color, thickness)
    return canvas


def _coerce_boxes(boxes: Sequence[Sequence[float]]) -> list[Sequence[float]]:
    """Reject a flat 4-tuple so a single box is not iterated as four numbers."""
    box_list = list(boxes)
    if _is_flat_box(box_list):
        raise ValueError("boxes must be a sequence of xyxy boxes, not a single box.")
    return box_list


def _is_flat_box(boxes: Sequence[Sequence[float]]) -> bool:
    if len(boxes) != 4:
        return False
    return all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in boxes)


def _pixel_corners(
    box: Sequence[float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Round and clip one box. Return ``None`` when nothing remains to draw."""
    if len(box) != 4:
        raise ValueError("Each bounding box must contain four coordinates.")
    if any(isinstance(value, bool) for value in box):
        raise ValueError("Bounding box coordinates must be numbers.")
    try:
        x1, y1, x2, y2 = (float(value) for value in box)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bounding box coordinates must be numbers.") from exc
    if not all(np.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("Bounding box coordinates must be finite numbers.")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive width and height.")

    left = int(np.round(x1))
    top = int(np.round(y1))
    right = int(np.round(x2))
    bottom = int(np.round(y2))
    left = max(0, min(left, width - 1))
    right = max(0, min(right, width - 1))
    top = max(0, min(top, height - 1))
    bottom = max(0, min(bottom, height - 1))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _label_text(label: str | None, confidence: float | None) -> str:
    parts: list[str] = []
    if label:
        parts.append(str(label))
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("Confidence values must be numbers.")
        if not np.isfinite(confidence):
            raise ValueError("Confidence values must be finite numbers.")
        parts.append(f"{float(confidence):.2f}")
    return " ".join(parts)


def _line_thickness(image: np.ndarray) -> int:
    shortest = min(int(image.shape[0]), int(image.shape[1]))
    return max(1, shortest // 200)


def _font_scale(image: np.ndarray) -> float:
    shortest = min(int(image.shape[0]), int(image.shape[1]))
    return max(0.4, shortest / 800)


def _draw_label(
    canvas: np.ndarray,
    text: str,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw a filled label above the box, shifted inside the image when it would be clipped."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = _font_scale(canvas)
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    height, width = canvas.shape[:2]
    pad = 4
    label_width = text_width + pad
    label_height = text_height + baseline + pad
    left = x1
    if left + label_width >= width:
        left = max(0, width - label_width - 1)
    top = y1 - label_height
    if top < 0:
        top = min(y1 + 2, max(0, height - label_height - 1))
    right = min(width - 1, left + label_width)
    bottom = min(height - 1, top + label_height)
    cv2.rectangle(canvas, (left, max(0, top)), (right, bottom), color, thickness=-1)
    text_origin = (left + 2, min(height - 1, max(0, top) + text_height + 1))
    cv2.putText(
        canvas,
        text,
        text_origin,
        font,
        scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_8,
    )
