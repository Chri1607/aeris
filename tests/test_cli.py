"""Tests for CLI validation and offline command behavior."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from aeris.cli import main
from aeris.models.detector import Detection


def test_inspect_prints_image_properties(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "sample.png"
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)

    code = main(["inspect", "--image", str(path)])
    output = capsys.readouterr().out

    assert code == 0
    assert f"Path: {path}" in output
    assert "Width: 20" in output
    assert "Height: 10" in output
    assert "Channels: 3" in output
    assert "Shape: (10, 20, 3)" in output
    assert "Dtype: uint8" in output


def test_inspect_missing_file_returns_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["inspect", "--image", str(tmp_path / "missing.png")])
    error = capsys.readouterr().err
    assert code == 1
    assert "not found" in error


def test_demo_writes_teaching_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    code = main(["demo"])
    output = capsys.readouterr().out

    demo = tmp_path / "artifacts" / "demo"
    assert code == 0
    assert "not model predictions" in output
    assert "BGR pixel (100, 100): (0, 0, 220)" in output
    assert "RGB pixel (100, 100): (220, 0, 0)" in output
    for name in (
        "synthetic_original.png",
        "synthetic_resized.png",
        "synthetic_crop.png",
        "synthetic_manual_boxes.png",
    ):
        assert (demo / name).is_file()
        assert f"{name}" in output

    original_image = cv2.imread(str(demo / "synthetic_original.png"), cv2.IMREAD_COLOR)
    resized = cv2.imread(str(demo / "synthetic_resized.png"), cv2.IMREAD_COLOR)
    cropped = cv2.imread(str(demo / "synthetic_crop.png"), cv2.IMREAD_COLOR)
    assert original_image.shape == (480, 640, 3)
    assert resized.shape == (240, 320, 3)
    assert cropped.shape == (160, 160, 3)
    assert cropped[20, 20].tolist() == [0, 0, 220]


def test_missing_command_exits_nonzero() -> None:
    with pytest.raises(SystemExit) as caught:
        main([])
    assert caught.value.code != 0


@pytest.mark.parametrize(
    "extra",
    [
        ["--confidence", "1.5"],
        ["--confidence", "-0.1"],
        ["--imgsz", "100"],
        ["--imgsz", "0"],
        ["--device", " "],
    ],
)
def test_detect_rejects_invalid_arguments(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
) -> None:
    code = main(
        [
            "detect",
            "--image",
            str(tmp_path / "missing.png"),
            "--output",
            str(tmp_path / "out.png"),
            *extra,
        ]
    )
    assert code == 1
    assert capsys.readouterr().err.startswith("error:")


def test_detect_missing_image_returns_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "detect",
            "--image",
            str(tmp_path / "missing.png"),
            "--output",
            str(tmp_path / "out.png"),
        ]
    )
    assert code == 1
    assert "not found" in capsys.readouterr().err
    assert not (tmp_path / "out.png").exists()


def test_detect_rejects_grayscale_before_inference(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "gray.png"
    assert cv2.imwrite(str(path), np.zeros((8, 8), dtype=np.uint8))
    code = main(
        [
            "detect",
            "--image",
            str(path),
            "--output",
            str(tmp_path / "out.png"),
        ]
    )
    assert code == 1
    assert "3-channel" in capsys.readouterr().err


def test_detect_reports_zero_detections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image_path = tmp_path / "blank.png"
    output_path = tmp_path / "nested" / "blank_out.png"
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    image[0, 0] = (4, 5, 6)
    assert cv2.imwrite(str(image_path), image)

    class _FakeDetector:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            return None

        def predict(self, _image: np.ndarray) -> list[Detection]:
            return []

    monkeypatch.setattr("aeris.cli.ObjectDetector", _FakeDetector)
    code = main(
        [
            "detect",
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--confidence",
            "0.25",
            "--imgsz",
            "640",
            "--device",
            "cpu",
        ]
    )
    output = capsys.readouterr().out
    saved = cv2.imread(str(output_path), cv2.IMREAD_COLOR)

    assert code == 0
    assert "Detections: 0" in output
    assert "No objects were detected." in output
    assert np.array_equal(saved, image)


def test_detect_prints_mocked_prediction_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image_path = tmp_path / "scene.png"
    output_path = tmp_path / "scene_out.png"
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)

    class _FakeDetector:
        def __init__(self, *_args: object, **kwargs: object) -> None:
            assert kwargs["confidence"] == 0.4
            assert kwargs["image_size"] == 320
            assert kwargs["device"] == "cpu"

        def predict(self, _image: np.ndarray) -> list[Detection]:
            return [
                Detection(
                    class_id=5,
                    class_name="bus",
                    confidence=0.81234,
                    bbox_xyxy=(2.0, 3.5, 20.0, 28.0),
                )
            ]

    monkeypatch.setattr("aeris.cli.ObjectDetector", _FakeDetector)
    code = main(
        [
            "detect",
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--confidence",
            "0.4",
            "--imgsz",
            "320",
            "--device",
            "cpu",
        ]
    )
    output = capsys.readouterr().out

    assert code == 0
    assert output_path.is_file()
    assert "Detections: 1" in output
    assert "bus" in output
    assert "class_id=5" in output
    assert "confidence=0.8123" in output
    assert "xyxy=(2.0, 3.5, 20.0, 28.0)" in output


def test_detect_reports_detector_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image_path = tmp_path / "scene.png"
    assert cv2.imwrite(str(image_path), np.zeros((16, 16, 3), dtype=np.uint8))

    class _FailingDetector:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            return None

        def predict(self, _image: np.ndarray) -> list[Detection]:
            from aeris.models.detector import DetectorError

            raise DetectorError("Inference failed: backend unavailable")

    monkeypatch.setattr("aeris.cli.ObjectDetector", _FailingDetector)
    code = main(
        [
            "detect",
            "--image",
            str(image_path),
            "--output",
            str(tmp_path / "out.png"),
        ]
    )
    assert code == 1
    assert "Inference failed" in capsys.readouterr().err
