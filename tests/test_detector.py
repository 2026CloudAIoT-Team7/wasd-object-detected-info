from types import SimpleNamespace

import numpy as np
import pytest

from object_detected_info.config import DetectorConfig
from object_detected_info.detector import (
    COCO_CLASSES,
    Detection,
    UltralyticsDetector,
    as_detections,
    class_name_of,
    decode_jpeg,
    detections_from_array,
    detections_from_ultralytics_result,
    to_tracker_inputs,
)


def test_coco_names():
    assert len(COCO_CLASSES) == 80
    assert class_name_of(0, None) == "person" and class_name_of(79, None) == "toothbrush"
    assert class_name_of(5, {5: "bollard"}) == "bollard"
    assert class_name_of(99, None) == "99"


def test_detection_dict_round_trip_keeps_key_order():
    src = {"track_id": 3, "class_id": 0, "class_name": "person", "confidence": 0.82, "bbox": [1, 2, 3, 4]}
    det = Detection.from_dict(src)
    assert det.to_dict() == src and list(det.to_dict()) == list(src)


def test_detections_from_array():
    dets = detections_from_array(np.array([[10, 20, 30, 40, 0.9, 2.0, 99.0]]))   # 7번째 열은 무시
    assert dets == [Detection((10.0, 20.0, 30.0, 40.0), 0.9, 2, "car")]
    assert detections_from_array(np.zeros((0, 6))) == []
    with pytest.raises(ValueError):
        detections_from_array([[1, 2, 3, 4, 0.5]])


def test_as_detections_accepts_many_forms_and_copies():
    original = Detection((0, 0, 10, 10), 0.9, 0, "person")
    copied = as_detections([original])[0]
    copied.track_id = 5
    assert original.track_id is None                                   # 입력은 바뀌지 않음

    assert as_detections(None) == []
    assert as_detections([[0, 0, 10, 10, 0.8, 0]])[0].class_name == "person"
    assert as_detections([{"class_id": 1, "confidence": 0.5, "bbox": [0, 0, 5, 5]}])[0].class_name == "1"
    bad = [[0, 0, 0, 10, 0.9, 0], [0, 0, float("nan"), 10, 0.9, 0], [5, 5, 4, 10, 0.9, 0]]
    assert as_detections(bad) == []                                     # 폭 0 / NaN / 뒤집힌 bbox


def test_to_tracker_inputs_shapes():
    boxes, scores, classes = to_tracker_inputs([Detection((0, 0, 10, 10), 0.9, 2, "car")])
    assert boxes.shape == (1, 4) and scores.tolist() == [0.9] and classes.tolist() == [2]
    boxes, scores, classes = to_tracker_inputs([])
    assert boxes.shape == (0, 4) and scores.shape == (0,) and classes.shape == (0,)


class _Boxes:
    """ultralytics Boxes 흉내 (len() 과 xyxy / conf / cls 속성)."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = np.array(conf, dtype=float)
        self.cls = np.array(cls, dtype=float)

    def __len__(self):
        return len(self.conf)


def fake_result(xyxy, conf, cls, names):
    """ultralytics Results 흉내."""
    return SimpleNamespace(boxes=_Boxes(xyxy, conf, cls), names=names)


def test_detections_from_ultralytics_result():
    result = fake_result([[1, 2, 3, 4]], [0.7], [0.0], {0: "person"})
    assert detections_from_ultralytics_result(result) == [Detection((1.0, 2.0, 3.0, 4.0), 0.7, 0, "person")]
    assert detections_from_ultralytics_result(fake_result(np.zeros((0, 4)), [], [], {})) == []


def test_ultralytics_detector_passes_config_to_predict():
    calls = {}

    class FakeModel:
        def predict(self, image, **kwargs):
            calls.update(kwargs)
            return [fake_result([[1, 2, 3, 4]], [0.7], [2.0], {2: "car"})]

    detector = UltralyticsDetector(DetectorConfig(imgsz=(256, 320), conf=0.1, device="cpu"), model=FakeModel())
    dets = detector(np.zeros((480, 640, 3), np.uint8))
    assert dets[0].class_name == "car"
    assert calls == {"imgsz": [256, 320], "conf": 0.1, "max_det": 100, "verbose": False, "device": "cpu"}


def test_decode_jpeg():
    cv2 = pytest.importorskip("cv2")
    ok, buf = cv2.imencode(".jpg", np.full((48, 64, 3), 128, np.uint8))
    assert ok
    image = decode_jpeg(buf.tobytes())
    assert image.shape == (48, 64, 3)
    assert decode_jpeg(b"") is None
    assert decode_jpeg(b"not a jpeg") is None
