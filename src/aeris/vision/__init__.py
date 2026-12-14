"""Image loading, geometry, and detection visualization."""

from aeris.vision.image_processing import (
    ImageError,
    ImageInfo,
    bgr_to_rgb,
    crop_image,
    describe_image,
    load_image,
    resize_image,
    rgb_to_bgr,
    save_image,
    validate_image,
)
from aeris.vision.visualization import (
    create_synthetic_image,
    draw_bounding_boxes,
    manual_shape_annotations,
)

__all__ = [
    "ImageError",
    "ImageInfo",
    "bgr_to_rgb",
    "create_synthetic_image",
    "crop_image",
    "describe_image",
    "draw_bounding_boxes",
    "load_image",
    "manual_shape_annotations",
    "resize_image",
    "rgb_to_bgr",
    "save_image",
    "validate_image",
]
