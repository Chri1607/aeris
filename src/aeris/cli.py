"""Command-line interface for AERIS computer-vision foundations.

Three commands are provided:

- ``inspect`` prints the shape and dtype of a local image.
- ``demo`` writes a synthetic-image demonstration under ``artifacts/demo``.
- ``detect`` runs YOLO11n on one image and saves an annotated copy.

Run the commands from the repository root so the relative ``artifacts`` and
``data`` paths resolve as documented.
"""

import argparse
import math
import sys
from pathlib import Path

from aeris.models.detector import Detection, DetectorError, ObjectDetector
from aeris.vision.image_processing import (
    ImageError,
    bgr_to_rgb,
    crop_image,
    describe_image,
    load_image,
    resize_image,
    save_image,
)
from aeris.vision.visualization import (
    create_synthetic_image,
    draw_bounding_boxes,
    manual_shape_annotations,
)

DEMO_DIR = Path("artifacts") / "demo"
_RED_RECTANGLE = (40, 60, 200, 220)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``aeris`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="aeris",
        description="AERIS computer vision foundations.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Print width, height, channels, shape, and dtype for an image.",
    )
    inspect_parser.add_argument("--image", required=True, help="Path to a local image.")

    subparsers.add_parser(
        "demo",
        help="Write a synthetic image demonstration to artifacts/demo.",
    )

    detect_parser = subparsers.add_parser(
        "detect",
        help="Run pretrained YOLO11n detection and save an annotated image.",
    )
    detect_parser.add_argument("--image", required=True, help="Path to a local image.")
    detect_parser.add_argument("--output", required=True, help="Path for the annotated image.")
    detect_parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum detection confidence, from 0 to 1. Default: 0.25.",
    )
    detect_parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size. Must be a positive multiple of 32. Default: 640.",
    )
    detect_parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device passed to Ultralytics. Default: cpu.",
    )
    detect_parser.add_argument(
        "--model",
        default=None,
        help="Optional path to local weights. Omit to use artifacts/models/yolo11n.pt.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one AERIS command and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            return _cmd_inspect(args.image)
        if args.command == "demo":
            return _cmd_demo()
        if args.command == "detect":
            return _cmd_detect(args)
    except (ImageError, DetectorError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"error: unknown command '{args.command}'", file=sys.stderr)
    return 2


def _cmd_inspect(image_path: str) -> int:
    image = load_image(image_path)
    info = describe_image(image)
    print(f"Path: {image_path}")
    print(f"Width: {info.width}")
    print(f"Height: {info.height}")
    print(f"Channels: {info.channels}")
    print(f"Shape: {info.shape}")
    print(f"Dtype: {info.dtype}")
    return 0


def _cmd_demo() -> int:
    original = create_synthetic_image()
    info = describe_image(original)
    rgb = bgr_to_rgb(original)
    resized = resize_image(original, info.width // 2, info.height // 2)
    cropped = crop_image(original, *_RED_RECTANGLE)
    annotations = manual_shape_annotations()
    annotated = draw_bounding_boxes(
        original,
        [box for box, _label in annotations],
        labels=[label for _box, label in annotations],
    )

    outputs = {
        "original": DEMO_DIR / "synthetic_original.png",
        "resized": DEMO_DIR / "synthetic_resized.png",
        "crop": DEMO_DIR / "synthetic_crop.png",
        "annotated": DEMO_DIR / "synthetic_manual_boxes.png",
    }
    save_image(original, outputs["original"])
    save_image(resized, outputs["resized"])
    save_image(cropped, outputs["crop"])
    save_image(annotated, outputs["annotated"])

    sample_x, sample_y = 100, 100
    resized_info = describe_image(resized)
    crop_info = describe_image(cropped)
    print("Synthetic demonstration")
    print(
        "The shapes and boxes below are drawn by hand. "
        "They are not model predictions."
    )
    print(f"Width: {info.width}")
    print(f"Height: {info.height}")
    print(f"Channels: {info.channels}")
    print(f"Shape: {info.shape}")
    print(f"Dtype: {info.dtype}")
    print(
        f"BGR pixel ({sample_x}, {sample_y}): "
        f"{_pixel(original, sample_x, sample_y)}"
    )
    print(
        f"RGB pixel ({sample_x}, {sample_y}): "
        f"{_pixel(rgb, sample_x, sample_y)}"
    )
    print(
        "OpenCV saves 3-channel arrays as BGR. "
        "The files below were saved from BGR arrays."
    )
    print(
        f"Resized shape: {resized_info.shape} "
        f"(width {resized_info.width}, height {resized_info.height}). "
        "This call halves both sides, so the aspect ratio happens to stay the same. "
        "resize_image itself does not preserve aspect ratio."
    )
    print(
        "Crop of the red rectangle uses the half-open interval "
        f"{_RED_RECTANGLE}. The drawn rectangle includes x=200 and y=220; "
        "the crop stops before those edges."
    )
    print(f"Crop shape: {crop_info.shape}")
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    _validate_confidence(args.confidence)
    _validate_image_size(args.imgsz)
    _validate_device(args.device)
    image = load_image(args.image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ImageError(
            "Detection requires a 3-channel BGR image. "
            f"Received shape {tuple(int(value) for value in image.shape)}."
        )
    detector = ObjectDetector(
        model_path=args.model,
        confidence=args.confidence,
        image_size=args.imgsz,
        device=args.device,
    )
    detections = detector.predict(image)
    annotated = draw_bounding_boxes(
        image,
        [detection.bbox_xyxy for detection in detections],
        labels=[detection.class_name for detection in detections],
        confidences=[detection.confidence for detection in detections],
    )
    save_image(annotated, args.output)
    _print_detections(detections, args.output)
    return 0


def _print_detections(detections: list[Detection], output_path: str) -> None:
    print(f"Detections: {len(detections)}")
    print(f"Output: {output_path}")
    if not detections:
        print("No objects were detected.")
        return
    for index, detection in enumerate(detections, start=1):
        x1, y1, x2, y2 = detection.bbox_xyxy
        print(
            f"{index}. {detection.class_name} "
            f"class_id={detection.class_id} "
            f"confidence={detection.confidence:.4f} "
            f"xyxy=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
        )


def _pixel(image, x: int, y: int) -> tuple[int, int, int]:
    return tuple(int(value) for value in image[y, x])


def _validate_confidence(confidence: float) -> None:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("Confidence must be a finite number between 0 and 1.")
    value = float(confidence)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Confidence must be a finite number between 0 and 1.")


def _validate_image_size(image_size: int) -> None:
    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise ValueError("imgsz must be a positive multiple of 32.")
    if image_size <= 0 or image_size % 32 != 0:
        raise ValueError("imgsz must be a positive multiple of 32.")


def _validate_device(device: str) -> None:
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string. The supported default is cpu.")
