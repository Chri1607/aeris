"""Offline tests for structured detections. No weights are loaded."""

from pathlib import Path

import numpy as np
import pytest

from aeris.models import detector as detector_module
from aeris.models.detector import (
    Detection,
    DetectorError,
    ObjectDetector,
    detections_from_result,
    extract_detections,
)


class _Column:
    def __init__(self, values: list[object]) -> None:
        self._values = values

    def tolist(self) -> list[object]:
        return self._values


class _Boxes:
    def __init__(
        self,
        xyxy: list[list[float]],
        confidences: list[float],
        class_ids: list[float],
    ) -> None:
        self.xyxy = _Column(xyxy)
        self.conf = _Column(confidences)
        self.cls = _Column(class_ids)

    def __len__(self) -> int:
        return len(self.conf._values)


class _Result:
    def __init__(self, boxes: _Boxes | None, names: dict[int, str] | None) -> None:
        self.boxes = boxes
        self.names = names


def test_extract_detections_keeps_original_coordinates_and_names() -> None:
    detections = extract_detections(
        boxes_xyxy=[[10.5, 20.0, 40.25, 80.0], [1.0, 2.0, 3.0, 4.0]],
        confidences=[0.91, 0.2],
        class_ids=[0, 2],
        class_names={0: "person", 2: "car"},
    )

    assert detections == [
        Detection(0, "person", 0.91, (10.5, 20.0, 40.25, 80.0)),
        Detection(2, "car", 0.2, (1.0, 2.0, 3.0, 4.0)),
    ]


def test_unknown_class_id_is_not_replaced_with_a_hardcoded_name() -> None:
    detections = extract_detections(
        boxes_xyxy=[[0.0, 0.0, 2.0, 2.0]],
        confidences=[0.4],
        class_ids=[99],
        class_names={},
    )
    assert detections[0].class_name == "99"
    assert detections[0].class_id == 99


def test_empty_predictions_return_an_empty_list() -> None:
    assert extract_detections([], [], [], {}) == []
    assert detections_from_result(_Result(boxes=None, names={})) == []
    assert detections_from_result(_Result(boxes=_Boxes([], [], []), names={})) == []


def test_extract_rejects_inconsistent_or_invalid_predictions() -> None:
    with pytest.raises(DetectorError, match="same length"):
        extract_detections([[0, 0, 1, 1]], [0.5], [], {})
    with pytest.raises(DetectorError, match="positive width"):
        extract_detections([[5, 0, 1, 1]], [0.5], [0], {0: "person"})


def test_detections_from_mocked_result() -> None:
    result = _Result(
        boxes=_Boxes([[4.0, 5.0, 12.0, 18.5]], [0.75], [7]),
        names={7: "truck"},
    )
    detections = detections_from_result(result)
    assert detections == [Detection(7, "truck", 0.75, (4.0, 5.0, 12.0, 18.5))]


def _detector_with_model(model: object) -> ObjectDetector:
    detector = ObjectDetector.__new__(ObjectDetector)
    detector.confidence = 0.25
    detector.image_size = 640
    detector.device = "cpu"
    detector._model = model
    return detector


def test_predict_passes_bgr_image_through_and_reads_mock_results() -> None:
    image = np.zeros((16, 18, 3), dtype=np.uint8)
    image[0, 0] = (1, 2, 3)
    captured: dict[str, object] = {}

    class _Model:
        def predict(self, **kwargs: object) -> list[_Result]:
            captured.update(kwargs)
            return [
                _Result(
                    boxes=_Boxes([[1.0, 1.0, 4.0, 5.0]], [0.8], [0]),
                    names={0: "person"},
                )
            ]

    detector = _detector_with_model(_Model())

    detections = detector.predict(image)

    assert captured["source"] is image
    assert image[0, 0].tolist() == [1, 2, 3]
    assert captured["conf"] == 0.25
    assert captured["imgsz"] == 640
    assert captured["device"] == "cpu"
    assert captured["save"] is False
    assert detections == [Detection(0, "person", 0.8, (1.0, 1.0, 4.0, 5.0))]


def test_predict_empty_result_list() -> None:
    class _Model:
        def predict(self, **_kwargs: object) -> list[object]:
            return []

    detector = _detector_with_model(_Model())
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    assert detector.predict(image) == []


def test_predict_wraps_inference_failures() -> None:
    class _Model:
        def predict(self, **_kwargs: object) -> list[object]:
            raise RuntimeError("backend unavailable")

    detector = _detector_with_model(_Model())
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(DetectorError, match="backend unavailable"):
        detector.predict(image)


def test_predict_rejects_images_that_are_not_bgr() -> None:
    detector = _detector_with_model(object())
    with pytest.raises(DetectorError, match="H x W x 3"):
        detector.predict(np.zeros((8, 8), dtype=np.uint8))


def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("unit test tried to download or load real weights")

    monkeypatch.setattr(detector_module, "_download_yolo11n", _forbidden)
    monkeypatch.setattr(detector_module, "_load_yolo", _forbidden)


def test_missing_custom_model_raises_without_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    with pytest.raises(DetectorError, match="not found"):
        ObjectDetector(model_path=tmp_path / "missing.pt")


def test_invalid_detector_settings_raise_before_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    with pytest.raises(ValueError, match="Confidence"):
        ObjectDetector(confidence=1.5)
    with pytest.raises(ValueError, match="multiple of 32"):
        ObjectDetector(image_size=100)
    with pytest.raises(ValueError, match="device"):
        ObjectDetector(device="  ")


def test_default_weights_path_is_under_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    loaded: list[Path] = []

    def _fake_download(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not real weights")
        return path

    def _fake_load(path: Path) -> object:
        loaded.append(path)
        return object()

    monkeypatch.setattr(detector_module, "_download_yolo11n", _fake_download)
    monkeypatch.setattr(detector_module, "_load_yolo", _fake_load)

    detector = ObjectDetector(device=" cpu ")

    expected = tmp_path / "artifacts" / "models" / "yolo11n.pt"
    assert detector.model_path.resolve() == expected.resolve()
    assert expected.is_file()
    assert [path.resolve() for path in loaded] == [expected.resolve()]
    assert detector.device == "cpu"
    assert detector.image_size == 640
    assert detector.confidence == 0.25


def test_existing_model_is_loaded_once_without_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = tmp_path / "local.pt"
    weights.write_bytes(b"not real weights")
    loaded: list[Path] = []

    def _forbidden_download(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("existing weights should not be downloaded")

    def _fake_load(path: Path) -> object:
        loaded.append(path)
        return object()

    monkeypatch.setattr(detector_module, "_download_yolo11n", _forbidden_download)
    monkeypatch.setattr(detector_module, "_load_yolo", _fake_load)

    detector = ObjectDetector(weights, confidence=0.4, image_size=320, device="cpu")

    assert loaded == [weights]
    assert detector.model_path == weights
    assert detector.confidence == 0.4
    assert detector.image_size == 320
