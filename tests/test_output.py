"""
output.py 검증: 위험도 분석 파트로 넘기는 tracking_data 의 형식과 약속.
"""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from object_detected_info import HAZARD_CLASS_NAMES, TRACK_FIELDS, HazardPipeline
from object_detected_info.config import OutputConfig
from object_detected_info.detector import Detection
from object_detected_info.output import (
    build_tracking_data,
    detection_record,
    output_class_name,
    round_or_none,
    track_record,
    track_records,
)
from simulation import example_window


def feature(**kw):
    """track_record 가 쓰는 필드만 가진 가짜 TrackFeatures."""
    base = dict(track_id=1, class_name="person", distance_m=3.0, closing_speed_mps=1.2, bearing_deg=-5.0, ttc_s=2.5,
                path="in_path", reliable=True, status="tracked")
    return SimpleNamespace(**{**base, **kw})


def check_tracking_data(data):
    """위험도 분석 파트가 요구한 스키마를 그대로 검사한다 (키 이름·순서·타입·값 범위)."""
    assert type(data) is dict and list(data) == ["success", "frames", "tracks"]
    assert type(data["success"]) is bool
    for fr in data["frames"]:
        assert list(fr) == ["frame_index", "timestamp"]
        assert type(fr["frame_index"]) is int and type(fr["timestamp"]) is float
    ids = [t["track_id"] for t in data["tracks"]]
    assert ids == sorted(set(ids))
    for t in data["tracks"]:
        assert list(t) == ["track_id", "class_name", "distance_m", "closing_speed_mps", "bearing_deg", "ttc_s", "path",
                           "reliable"]
        assert type(t["track_id"]) is int and type(t["class_name"]) is str and type(t["path"]) is str
        assert t["class_name"] in ("person", "bicycle", "car", "motorcycle", "bus", "truck", "fire hydrant",
                                   "stop sign", "dog")
        for key in ("distance_m", "closing_speed_mps", "bearing_deg"):      # 필수: None 이 될 수 없다
            assert type(t[key]) is float and math.isfinite(t[key]), (key, t)
        assert t["distance_m"] > 0
        assert t["ttc_s"] is None or (type(t["ttc_s"]) is float and t["ttc_s"] > 0)
        assert t["path"] in ("in_path", "entering", "crossing", "leaving", "clear")
        assert type(t["reliable"]) is bool
    json.dumps(data, allow_nan=False)                                        # numpy 배열·NaN 이 섞이지 않음
    if not data["success"]:
        assert data["tracks"] == []


# ------------------------------------------------------------------ 합의한 예시
def test_example_matches_agreed_tracking_data():
    tracking_data = HazardPipeline().process_window(example_window())
    assert tracking_data == {
        "success": True,
        "frames": [{"frame_index": 2, "timestamp": 1791124511.0}],      # 최신 프레임만, 이미지 없음
        "tracks": [{
            "track_id": 1,                                               # 사라진 자동차(2번)는 넣지 않음
            "class_name": "person",
            "distance_m": 1.92,
            "closing_speed_mps": 1.35,
            "bearing_deg": -1.25,
            "ttc_s": 1.42,
            "path": "in_path",
            "reliable": True,
        }],
    }
    check_tracking_data(tracking_data)
    assert tuple(tracking_data["tracks"][0]) == TRACK_FIELDS


def test_no_image_anywhere():
    """입력 프레임에 이미지가 있어도 tracking_data 와 디버깅용 값에는 남지 않는다."""
    pipeline = HazardPipeline()
    tracking_data = pipeline.process_window(example_window(with_images=True))
    assert "ndarray" not in repr(type(tracking_data["frames"][0])) and "image" not in tracking_data["frames"][0]
    assert all("image" not in d for d in pipeline.last_detections)
    assert pipeline.last_detections[0]["bbox"] == [235, 80, 385, 470]    # 화면 표시용 검출은 따로 볼 수 있다


# ------------------------------------------------------------------ 클래스 이름
@pytest.mark.parametrize("raw, expected", [
    ("person", "person"), ("Fire_Hydrant", "fire hydrant"), ("fire hydrant", "fire hydrant"),
    ("STOP-SIGN", "stop sign"), ("  stop   sign ", "stop sign"), ("Dog", "dog"),
])
def test_class_names_are_unified(raw, expected):
    assert output_class_name(raw) == expected
    assert track_record(feature(class_name=raw))["class_name"] == expected


def test_agreed_class_list_is_exact():
    assert HAZARD_CLASS_NAMES == ("person", "bicycle", "car", "motorcycle", "bus", "truck", "fire hydrant", "stop sign",
                                  "dog")


@pytest.mark.parametrize("name", ["chair", "bench", "cat", "traffic light", "bollard", "train", ""])
def test_other_classes_are_not_passed(name):
    assert track_record(feature(class_name=name)) is None


def test_class_list_can_be_extended():
    cfg = OutputConfig(class_names=(*HAZARD_CLASS_NAMES, "bollard"))
    assert track_record(feature(class_name="bollard"), cfg)["class_name"] == "bollard"


# ------------------------------------------------------------------ 필수 값
def test_unknown_closing_speed_is_assumed_static_and_marked_unreliable():
    rec = track_record(feature(closing_speed_mps=None, reliable=True))
    assert rec["closing_speed_mps"] == 1.11 and rec["reliable"] is False
    rec = track_record(feature(closing_speed_mps=float("nan")))
    assert rec["closing_speed_mps"] == 1.11 and rec["reliable"] is False
    # 값이 있으면 건드리지 않는다
    assert track_record(feature(closing_speed_mps=-0.4))["closing_speed_mps"] == -0.4
    assert track_record(feature(closing_speed_mps=0.0))["closing_speed_mps"] == 0.0


def test_unknown_closing_speed_can_be_dropped_instead():
    assert track_record(feature(closing_speed_mps=None), OutputConfig(assumed_closing_mps=None)) is None


def test_track_without_distance_is_not_passed():
    assert track_record(feature(distance_m=None)) is None
    assert track_record(feature(distance_m=float("inf"))) is None


def test_ttc_may_be_none():
    rec = track_record(feature(ttc_s=None))
    assert rec["ttc_s"] is None and rec["reliable"] is True


def test_numpy_values_become_python_values():
    rec = track_record(feature(track_id=np.int64(3), distance_m=np.float32(2.5), closing_speed_mps=np.float64(1.0),
                               bearing_deg=np.float32(1.234), ttc_s=np.float64(2.0), reliable=np.bool_(True)))
    check_tracking_data(build_tracking_data(np.int64(1), np.float64(2.0), [rec]))
    assert rec["bearing_deg"] == 1.23


def test_records_are_sorted_and_only_visible_tracks():
    feats = [feature(track_id=5), feature(track_id=2), feature(track_id=9, status="lost"),
             feature(track_id=3, class_name="chair")]
    assert [r["track_id"] for r in track_records(feats)] == [2, 5]


# ------------------------------------------------------------------ 실패 / 값 정리
def test_failed_frame_keeps_time_but_has_no_tracks():
    data = build_tracking_data(7, 12.5, [track_record(feature())], success=False)
    assert data == {"success": False, "frames": [{"frame_index": 7, "timestamp": 12.5}], "tracks": []}
    check_tracking_data(data)
    assert build_tracking_data(None, None, success=False) == {"success": False, "frames": [], "tracks": []}


def test_window_failures():
    pipeline = HazardPipeline()
    bad = pipeline.process_window(dict(example_window(with_images=False), success=False))
    assert bad == {"success": False, "frames": [{"frame_index": 2, "timestamp": 1791124511.0}], "tracks": []}
    empty = pipeline.process_window(dict(example_window(with_images=False), frames=[]))
    assert empty == {"success": False, "frames": [], "tracks": []}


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
