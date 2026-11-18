import json

import numpy as np
import pytest

from object_detected_info import TRACK_FIELDS, HazardPipeline, to_jsonable
from object_detected_info.detector import Detection
from object_detected_info.output import (
    FrameWindow,
    detection_record,
    failure_output,
    frame_record,
    round_or_none,
)
from simulation import example_window


def test_example_output_matches_agreed_format():
    window = example_window()
    out = HazardPipeline().process_window(window)

    assert list(out) == ["frames", "image_width", "image_height", "success", "tracks"]
    assert (out["image_width"], out["image_height"], out["success"]) == (640, 480, True)

    # frames: 입력과 같은 프레임·검출이 그대로 나온다 (정수 좌표도 정수로 유지)
    assert [fr["frame_index"] for fr in out["frames"]] == [0, 1, 2]
    for got, src in zip(out["frames"], window["frames"]):
        assert got["timestamp"] == src["timestamp"]
        assert got["image"] is src["image"]
        assert got["detections"] == src["detections"]
        assert all(type(v) is int for d in got["detections"] for v in d["bbox"])
        assert all(list(d) == ["track_id", "class_id", "class_name", "confidence", "bbox"]
                   for d in got["detections"])

    # tracks: 최신 프레임에 보인 사람만 (사라진 자동차는 제외)
    assert out["tracks"] == [{
        "track_id": 1,
        "class_name": "person",
        "confidence": 0.88,
        "distance_m": 1.92,
        "bearing_deg": -1.25,
        "ttc_s": 1.42,
        "closing_speed_mps": 1.35,
        "path": "in_path",
        "reliable": True,
    }]
    assert tuple(out["tracks"][0]) == TRACK_FIELDS


def test_output_is_json_serializable():
    out = HazardPipeline().process_window(example_window())
    text = json.dumps(to_jsonable(out), allow_nan=False)
    assert "<ndarray shape=(480, 640, 3) dtype=uint8>" in text


def test_failure_outputs():
    pipeline = HazardPipeline()
    bad = dict(example_window(with_images=False), success=False)
    assert pipeline.process_window(bad) == failure_output(640, 480)
    assert pipeline.process_window(dict(example_window(with_images=False), frames=[]))["success"] is False
    assert list(failure_output()) == ["frames", "image_width", "image_height", "success", "tracks"]


@pytest.mark.parametrize("mode, expected", [
    ("all", [True, True, True]),
    ("latest", [False, False, True]),
    ("none", [False, False, False]),
])
def test_frame_window_image_modes(mode, expected):
    window = FrameWindow(3, mode)
    for k in range(4):
        window.push(frame_record(k, k * 0.1, np.zeros((2, 2)), []))
    frames = window.frames()
    assert [fr["frame_index"] for fr in frames] == [1, 2, 3]
    assert [fr["image"] is not None for fr in frames] == expected


def test_frame_window_returns_copies():
    window = FrameWindow(3, "latest")
    window.push(frame_record(0, 0.0, np.zeros((2, 2)), []))
    earlier = window.frames()
    window.push(frame_record(1, 0.1, np.zeros((2, 2)), []))
    assert earlier[0]["image"] is not None                     # 이미 내보낸 출력은 그대로
    assert window.frames()[0]["image"] is None


def test_frame_window_rejects_unknown_mode():
    with pytest.raises(ValueError):
        FrameWindow(3, "some")


def test_detection_record_rounding_and_types():
    rec = detection_record(Detection((np.int64(10), 20.26, 30.0, 40.04), np.float32(0.876543), 0, "person"))
    assert rec == {"track_id": None, "class_id": 0, "class_name": "person",
                   "confidence": 0.8765, "bbox": [10, 20.3, 30.0, 40.0]}
    assert type(rec["bbox"][0]) is int


def test_round_or_none():
    assert round_or_none(None) is None
    assert round_or_none(float("nan")) is None
    assert round_or_none(float("inf")) is None
    assert round_or_none(1.23456) == 1.23
