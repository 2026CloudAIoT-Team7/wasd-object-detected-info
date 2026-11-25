"""
pipeline.py 검증: 검출기 → ByteTrack → 특징 → 출력 형식 전체 흐름.
"""
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from object_detected_info import CameraModel, HazardPipeline
from simulation import CAM, rel_err, scene_detections

IMAGE = np.zeros((480, 640, 3), dtype=np.uint8)


class SceneDetector:
    """시뮬레이션 장면을 검출 결과로 돌려주는 가짜 검출기 (track_id 없이)."""

    def __init__(self, objs, fps=10.0, user_speed=0.0, extra=None):
        self.objs, self.fps, self.user_speed = objs, fps, user_speed
        self.extra = extra or {}       # {프레임 번호: 추가 검출 목록}
        self.k = 0
        self.truth = {}

    def __call__(self, image):
        t = self.k / self.fps
        dets, self.truth = scene_detections(self.objs, t, self.user_speed, with_track_id=False,
                                            rng=random.Random(self.k))
        dets = dets + list(self.extra.get(self.k, []))
        self.k += 1
        return dets


def run(pipeline, detector, n):
    """n 프레임을 처리한다. 시각은 검출기의 장면 시각(detector.k / fps)과 맞춘다."""
    outs = []
    for _ in range(n):
        outs.append(pipeline.process_image(IMAGE, 100.0 + detector.k / detector.fps))
    return outs


HYDRANT = dict(id=1, cls="fire_hydrant", X0=0.1, D0=5.0, H=0.80, W=0.25)
PERSON_LEFT = dict(id=2, cls="person", X0=-1.5, D0=6.0, H=1.7, W=0.5)


def test_end_to_end_hydrant_tracking_and_ttc():
    detector = SceneDetector([HYDRANT], user_speed=1.2)
    pipeline = HazardPipeline(detector=detector, camera=CAM)
    outs = run(pipeline, detector, 11)

    first = outs[0]
    assert first["tracks"][0]["track_id"] == 1                       # 스트림 첫 프레임은 바로 ID
    assert first["tracks"][0]["reliable"] is False                   # 관측 1개

    last = outs[-1]
    assert last["frames"] == [{"frame_index": 10, "timestamp": pytest.approx(101.0)}]    # 최신 프레임만
    assert all(d["track_id"] == 1 for d in pipeline.last_detections)
    track = last["tracks"][0]
    gt = detector.truth[1]
    assert track["track_id"] == 1 and track["class_name"] == "fire hydrant"
    assert track["path"] == "in_path" and track["reliable"] is True
    assert rel_err(track["ttc_s"], gt["D"] / gt["closing"]) < 0.08
    assert rel_err(track["distance_m"], gt["D"]) < 0.10


def test_new_object_gets_id_one_frame_after_it_appears():
    detector = SceneDetector([HYDRANT], user_speed=1.0)
    pipeline = HazardPipeline(detector=detector, camera=CAM)
    run(pipeline, detector, 3)
    detector.objs = [HYDRANT, PERSON_LEFT]                            # 프레임 3에 사람 등장
    appear = run(pipeline, detector, 1)[0]
    ids = sorted((d["track_id"] is None, d["class_name"]) for d in pipeline.last_detections)
    assert ids == [(False, "fire_hydrant"), (True, "person")]          # 첫 프레임: 검출은 있지만 ID 없음
    assert [t["track_id"] for t in appear["tracks"]] == [1]            # tracks 에도 없음

    nxt = run(pipeline, detector, 1)[0]
    person = next(d for d in pipeline.last_detections if d["class_name"] == "person")
    assert person["track_id"] == 2
    assert [t["track_id"] for t in nxt["tracks"]] == [1, 2]
    assert nxt["tracks"][1]["closing_speed_mps"] == 1.11               # 관측 1개: 접근 속도를 몰라 정지 물체로 가정
    assert nxt["tracks"][1]["reliable"] is False


def test_low_confidence_untracked_boxes_are_hidden_but_tracked_ones_kept():
    weak = {"class_id": 0, "class_name": "person", "confidence": 0.15, "bbox": [500, 100, 540, 200]}
    medium = {"class_id": 0, "class_name": "person", "confidence": 0.3, "bbox": [20, 100, 60, 200]}
    detector = SceneDetector([HYDRANT], user_speed=1.0, extra={2: [weak, medium]})
    pipeline = HazardPipeline(detector=detector, camera=CAM)
    run(pipeline, detector, 3)
    confs = sorted(d["confidence"] for d in pipeline.last_detections)
    assert confs == [0.3, 0.9]               # 0.15 (ID 없음, 0.25 미만) 은 빠지고 0.3 은 ID 없이 남음

    # 추적 중인 물체는 신뢰도가 0.2 로 떨어져도 track_id 를 유지하고 출력에 남는다
    pipeline = HazardPipeline(camera=CAM)
    box = [300, 150, 340, 300]
    for k in range(3):
        pipeline.process_detections([[*box, 0.9, 0]], k * 0.1, 640, 480)
    out = pipeline.process_detections([[*box, 0.2, 0]], 0.3, 640, 480)
    det = pipeline.last_detections[0]
    assert det["track_id"] == 1 and det["confidence"] == pytest.approx(0.2)
    assert out["tracks"][0]["track_id"] == 1


def test_nx6_array_input_uses_coco_names():
    pipeline = HazardPipeline(camera=CAM)
    out = pipeline.process_detections(np.array([[300, 150, 340, 300, 0.9, 0], [10, 10, 10, 50, 0.9, 2]]),
                                      0.0, 640, 480)
    dets = pipeline.last_detections
    assert len(dets) == 1                                             # 폭 0 인 bbox 는 버림
    assert dets[0]["class_name"] == "person" and dets[0]["track_id"] == 1
    assert [t["class_name"] for t in out["tracks"]] == ["person"]


def test_time_going_backwards_resets_pipeline():
    pipeline = HazardPipeline(camera=CAM)
    box = [[300, 150, 340, 300, 0.9, 0]]
    pipeline.process_detections(box, 10.0, 640, 480)
    pipeline.process_detections([[100, 150, 140, 300, 0.9, 0], *box], 10.1, 640, 480)
    pipeline.process_detections([[100, 150, 140, 300, 0.9, 0], *box], 10.2, 640, 480)
    out = pipeline.process_detections([[100, 150, 140, 300, 0.9, 0]], 3.0, 640, 480)
    assert [t["track_id"] for t in out["tracks"]] == [1]              # ID 가 1부터 다시
    assert out["frames"] == [{"frame_index": 3, "timestamp": 3.0}]    # 자동 프레임 번호는 이어 감


def test_image_size_change_resets_and_rescales_camera():
    pipeline = HazardPipeline(camera=CameraModel(640, 480, height_m=1.0))
    pipeline.process_detections([[300, 150, 340, 300, 0.9, 0]], 0.0, 640, 480)
    out = pipeline.process_detections([[150, 75, 170, 150, 0.9, 0]], 0.1, 320, 240)
    assert (pipeline.camera.image_width, pipeline.camera.image_height) == (320, 240)
    assert [t["track_id"] for t in out["tracks"]] == [1]
    assert pipeline.camera.fx == pytest.approx(CAM.fx / 2)
    assert pipeline.camera.height_m == 1.0


def test_process_image_failures_return_success_false():
    def broken(image):
        raise RuntimeError("model crashed")

    pipeline = HazardPipeline(detector=broken)
    out = pipeline.process_image(IMAGE, 0.0)
    assert out == {"success": False, "frames": [{"frame_index": 0, "timestamp": 0.0}], "tracks": []}
    assert pipeline.process_image(None, 0.1) == {
        "success": False, "frames": [{"frame_index": 1, "timestamp": 0.1}], "tracks": []}

    with pytest.raises(RuntimeError):
        HazardPipeline().process_image(IMAGE, 0.0)


def test_example_script_runs():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / "examples" / "example_window.py")],
                            capture_output=True, text=True, check=True)
    assert '"ttc_s": 1.42' in result.stdout


# ------------------------------------------------------------------ 걸음 흔들림 보정 연결
def _walking_detector(sway_deg=5.0, fps=10.0):
    """걸음 흔들림이 있는 카메라로 옆에 주차된 차(X=3 m)를 보는 검출기와, 그때의 카메라 각도 목록."""
    import math

    from gait_scene import bbox_of_static
    from object_detected_info import CameraRotation

    class Det:
        def __init__(self):
            self.k = 0

        def __call__(self, image):
            t = self.k / fps
            psi = math.radians(sway_deg) * math.sin(2 * math.pi * 0.9 * t + 0.5)
            theta = math.radians(2.5) * math.sin(2 * math.pi * 1.8 * t + 0.5)
            self.rotation = CameraRotation(psi, theta, 0.0)
            box = bbox_of_static(CAM, 3.0, 16.0 - 1.2 * t, 1.5, 1.8, psi, theta)
            self.k += 1
            return [] if box is None else [{"class_id": 2, "class_name": "car", "confidence": 0.9, "bbox": box}]

    return Det()


def test_rotation_source_is_used_and_labels_are_stable():
    det = _walking_detector()
    calls = []

    def source(image, boxes):
        calls.append(len(boxes))
        return det.rotation

    pipeline = HazardPipeline(detector=det, camera=CAM, rotation_source=source)
    paths = []
    for k in range(45):
        out = pipeline.process_image(IMAGE, 100.0 + k / 10.0)
        paths += [t["path"] for t in out["tracks"]]
        if pipeline.last_features:
            f = pipeline.last_features[0]
            assert f.stabilized is True and f.turn_rate_dps is not None
    assert len(calls) == 45 and set(paths) <= {"clear", "crossing", "in_path", "entering"}
    assert paths.count("crossing") == 0 and paths.count("clear") > 0.9 * len(paths)


def test_pipeline_works_without_rotation_source():
    det = _walking_detector()
    pipeline = HazardPipeline(detector=det, camera=CAM)
    for k in range(20):
        out = pipeline.process_image(IMAGE, 100.0 + k / 10.0)
    assert out["success"] and all(f.stabilized is False for f in pipeline.last_features)


def test_rotation_source_failure_does_not_stop_processing():
    det = _walking_detector()

    def broken(image, boxes):
        raise RuntimeError("no imu")

    pipeline = HazardPipeline(detector=det, camera=CAM, rotation_source=broken)
    outs = [pipeline.process_image(IMAGE, 100.0 + k / 10.0) for k in range(5)]
    assert all(o["success"] for o in outs)


def test_reset_clears_rotation_state_and_source():
    det = _walking_detector()

    class Source:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

        def __call__(self, image, boxes):
            return det.rotation

    src = Source()
    pipeline = HazardPipeline(detector=det, camera=CAM, rotation_source=src)
    for k in range(5):
        pipeline.process_image(IMAGE, 100.0 + k / 10.0)
    assert pipeline._last_rotation is not None
    pipeline.reset()
    assert src.resets == 1 and pipeline._last_rotation is None
    pipeline.process_image(IMAGE, 50.0)                # 시계 역행 → 자동 초기화도 정상 동작
    assert src.resets >= 1


def test_process_detections_accepts_camera_rotation():
    from object_detected_info import CameraRotation

    det = _walking_detector()
    pipeline = HazardPipeline(camera=CAM)
    for k in range(5):
        dets = det(None)
        pipeline.process_detections(dets, 100.0 + k / 10.0, 640, 480, camera_rotation=det.rotation)
    assert pipeline.last_features[0].stabilized is True
    assert isinstance(det.rotation, CameraRotation)
