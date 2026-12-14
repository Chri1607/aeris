"""COCO-pretrained YOLO11n inference and structured detection records.

``ObjectDetector`` loads one Ultralytics YOLO11n checkpoint and reuses it for
every call. The default weights file is ``artifacts/models/yolo11n.pt``,
created on first use by Ultralytics' own downloader. A custom path is used
only when that file already exists.

The checkpoint stores the network and the COCO class names. Those names are
read from the model output at inference time. This module does not hardcode
them. YOLO11n was trained on COCO, a general object-detection dataset. It was
not trained to find cracks, corrosion, or other wind-turbine blade defects.

Color format: pass the BGR ``uint8`` H × W × 3 array returned by
``load_image``. Ultralytics documents NumPy inputs as BGR and converts them
to RGB inside its preprocessor. Converting to RGB before ``predict`` would
swap the colors the network sees.

What the library does during ``predict``, and what this module deliberately
does not reimplement:

- The original image keeps its own width and height.
- The preprocessor letterboxes a copy to the inference size (default 640).
  Letterboxing scales the image uniformly so it fits, then pads the remaining
  border. The network therefore does not see the original aspect ratio as a
  stretched rectangle.
- That copy is reordered from BGR to RGB, scaled from uint8 0–255 to float
  0–1, and arranged as an NCHW tensor.
- The network returns tensors of box candidates and class scores in the
  letterboxed frame. Ultralytics applies non-maximum suppression and maps the
  surviving boxes back onto the original image.
- ``result.boxes.xyxy`` is already in original-image pixels. AERIS copies
  those values into ``Detection.bbox_xyxy`` and does not scale them again.
- ``result.boxes.conf`` is the confidence of each surviving detection.
- ``result.boxes.cls`` is the class id, and ``result.names`` maps that id to
  a class name from the checkpoint.

An image with no detections produces an empty list.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aeris.vision.image_processing import ImageError, validate_image

DEFAULT_MODEL_PATH = Path("artifacts") / "models" / "yolo11n.pt"
DEFAULT_WEIGHTS_NAME = "yolo11n.pt"


class DetectorError(Exception):
    """Raised when the detector cannot load weights, run, or read a prediction."""


@dataclass(frozen=True)
class Detection:
    """One object detection in the original image's pixel coordinate system."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


class ObjectDetector:
    """YOLO11n detector that keeps a single loaded model."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        confidence: float = 0.25,
        image_size: int = 640,
        device: str = "cpu",
    ) -> None:
        self.confidence = _validate_confidence(confidence)
        self.image_size = _validate_image_size(image_size)
        self.device = _validate_device(device)
        self.model_path = _resolve_model_path(model_path)
        self._model = _load_yolo(self.model_path)

    def predict(self, image: np.ndarray) -> list[Detection]:
        """Run inference on one BGR image and return original-image detections.

        ``image`` must be H × W × 3 and ``uint8``. The array is passed through
        unchanged. Empty model output becomes an empty list.
        """
        _require_bgr_image(image)
        try:
            results = self._model.predict(
                source=image,
                conf=self.confidence,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
                save=False,
            )
        except DetectorError:
            raise
        except Exception as exc:
            raise DetectorError(f"Inference failed: {exc}") from exc
        if not results:
            return []
        return detections_from_result(results[0])


def extract_detections(
    boxes_xyxy: Sequence[Sequence[float]],
    confidences: Sequence[float],
    class_ids: Sequence[int | float],
    class_names: Mapping[int, str],
) -> list[Detection]:
    """Build detections from already decoded prediction arrays.

    Coordinates are stored as provided. Callers that read Ultralytics results
    must pass ``boxes.xyxy``, which refers to the original image. An empty
    input returns an empty list. Unknown class ids are rendered as their
    decimal id so this function does not depend on a fixed label list.
    """
    if not (len(boxes_xyxy) == len(confidences) == len(class_ids)):
        raise DetectorError("Prediction arrays must have the same length.")
    detections: list[Detection] = []
    for box, confidence, class_id in zip(boxes_xyxy, confidences, class_ids, strict=True):
        if len(box) != 4:
            raise DetectorError("Each bounding box must contain four coordinates.")
        try:
            x1, y1, x2, y2 = (float(value) for value in box)
            confidence_value = float(confidence)
            class_id_int = int(class_id)
        except (TypeError, ValueError) as exc:
            raise DetectorError("Detection values must be numeric.") from exc
        if not all(np.isfinite(value) for value in (x1, y1, x2, y2, confidence_value)):
            raise DetectorError("Detection coordinates and confidence must be finite.")
        if x2 <= x1 or y2 <= y1:
            raise DetectorError("Detection boxes must have positive width and height.")
        class_name = class_names.get(class_id_int, str(class_id_int))
        detections.append(
            Detection(
                class_id=class_id_int,
                class_name=str(class_name),
                confidence=confidence_value,
                bbox_xyxy=(x1, y1, x2, y2),
            )
        )
    return detections


def detections_from_result(result: Any) -> list[Detection]:
    """Read one Ultralytics ``Results`` object, or a compatible test double.

    A missing ``boxes`` attribute and a box collection of length zero both
    mean that nothing was detected.
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    names = getattr(result, "names", {}) or {}
    class_names = {int(key): str(value) for key, value in dict(names).items()}
    return extract_detections(
        boxes.xyxy.tolist(),
        boxes.conf.tolist(),
        boxes.cls.tolist(),
        class_names,
    )


def _require_bgr_image(image: np.ndarray) -> None:
    try:
        validate_image(image)
    except ImageError as exc:
        raise DetectorError(str(exc)) from exc
    if image.ndim != 3 or image.shape[2] != 3:
        raise DetectorError(
            "YOLO inference expects an H x W x 3 uint8 array in BGR channel order."
        )


def _validate_confidence(confidence: float) -> float:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("Confidence must be a number between 0 and 1.")
    value = float(confidence)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Confidence must be a finite number between 0 and 1.")
    return value


def _validate_image_size(image_size: int) -> int:
    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise ValueError("image_size must be a positive multiple of 32.")
    if image_size <= 0 or image_size % 32 != 0:
        raise ValueError("image_size must be a positive multiple of 32.")
    return image_size


def _validate_device(device: str) -> str:
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string. The supported default is cpu.")
    return device.strip()


def _resolve_model_path(model_path: str | Path | None) -> Path:
    if model_path is None:
        if DEFAULT_MODEL_PATH.is_file():
            return DEFAULT_MODEL_PATH
        return _download_yolo11n(DEFAULT_MODEL_PATH)
    path = Path(model_path)
    if not path.is_file():
        raise DetectorError(
            f"Model file not found: {path}. "
            "Pass an existing weights file, or omit the model path to download yolo11n.pt."
        )
    return path


def _download_yolo11n(destination: Path) -> Path:
    """Download the official YOLO11n weights to ``destination``.

    The Ultralytics downloader chooses the current release asset. Only the
    default ``yolo11n.pt`` name is requested.
    """
    if destination.name != DEFAULT_WEIGHTS_NAME:
        raise DetectorError(f"Refusing to download unexpected weights name '{destination.name}'.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics.utils.downloads import attempt_download_asset

        downloaded = Path(attempt_download_asset(str(destination)))
    except Exception as exc:
        raise DetectorError(f"Could not download {DEFAULT_WEIGHTS_NAME}: {exc}") from exc
    if downloaded.is_file() and downloaded.resolve() != destination.resolve():
        downloaded.replace(destination)
    if not destination.is_file():
        raise DetectorError(
            f"Weight download did not create '{destination}'. "
            "Check network access to the Ultralytics release assets."
        )
    return destination


def _load_yolo(path: Path) -> Any:
    try:
        from ultralytics import YOLO

        return YOLO(str(path))
    except Exception as exc:
        raise DetectorError(f"Could not load model '{path}': {exc}") from exc
