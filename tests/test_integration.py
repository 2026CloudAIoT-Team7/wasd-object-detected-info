"""
위험도 분석 파트(HazardEvaluator)와 같은 프로세스에서 이어 쓰는 흐름 검증.
실제 모듈은 이 저장소에 없으므로, 요구사항에 적힌 대로 값을 바로 쓰는 엄격한 대역(StrictEvaluator)을 쓴다.
"""
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from object_detected_info import CameraModel, CameraRotation, HazardPipeline
from simulation import CAM, scene_detections
from test_output import check_tracking_data

IMAGE = np.zeros((480, 640, 3), dtype=np.uint8)
ROOT = Path(__file__).resolve().parents[1]


class StrictEvaluator:
    """요구사항 그대로 동작하는 대역: 스키마를 검사하고, 필수 값을 None 검사 없이 계산에 쓴다."""

    def __init__(self):
        self.count = 0
        self.last_timestamp = None

    def evaluate(self, tracking_data):
        check_tracking_data(tracking_data)
        timestamp = tracking_data["frames"][-1]["timestamp"]          # 매 프레임 시각이 있어야 한다 (실패 프레임도)
        assert self.last_timestamp is None or timestamp > self.last_timestamp
        self.last_timestamp = timestamp
        self.count += 1
        nearest = min((t["distance_m"] / max(t["closing_speed_mps"], 0.1) for t in tracking_data["tracks"]),
                      default=None)
        return {"feedback_id": f"{self.count:04d}", "nearest_s": nearest}


class Walk:
    """1.2 m/s 로 걸으며 물체들을 보는 가짜 검출기."""

    def __init__(self, objs, fps=10.0, noise_px=1.0, seed=0, fail_at=()):
        self.objs, self.fps, self.noise, self.rng = objs, fps, noise_px, random.Random(seed)
        self.k, self.fail_at = 0, set(fail_at)

    def __call__(self, image):
        k, self.k = self.k, self.k + 1
        if k in self.fail_at:
            raise RuntimeError("model crashed")
        dets, self.truth = scene_detections(self.objs, k / self.fps, 1.2, self.noise, self.rng, with_track_id=False)
        return [d for d in dets if d["bbox"][3] - d["bbox"][1] > 5 and d["bbox"][2] - d["bbox"][0] > 5]


OBJECTS = [
    dict(id=1, cls="person", X0=0.1, D0=7.0, H=1.7, W=0.5),
    dict(id=2, cls="car", X0=-3.0, D0=14.0, H=1.5, W=1.8),
    dict(id=3, cls="fire hydrant", X0=1.2, D0=6.0, H=0.8, W=0.3),
    dict(id=4, cls="chair", X0=2.0, D0=9.0, H=0.85, W=0.5),            # 합의하지 않은 클래스
]


def test_evaluator_is_created_once_and_called_every_frame():
    detector = Walk(OBJECTS, fail_at={5, 20})
    pipeline = HazardPipeline(detector=detector, camera=CAM)
    evaluator = StrictEvaluator()                                       # 루프 밖에서 한 번만
    results, datas, tracked_names = [], [], set()
    for k in range(55):
        tracking_data = pipeline.process_image(IMAGE, 1791124510.0 + k / 10.0)
        datas.append(tracking_data)
        results.append(evaluator.evaluate(tracking_data))
        tracked_names |= {f.class_name for f in pipeline.last_features}
    assert [r["feedback_id"] for r in results] == [f"{k + 1:04d}" for k in range(55)]
    assert [d["success"] for d in datas].count(False) == 2 and datas[5]["tracks"] == []
    assert [d["frames"][0]["frame_index"] for d in datas] == list(range(55))     # 실패한 프레임도 번호를 차지한다
    names = {t["class_name"] for d in datas for t in d["tracks"]}
    assert names == {"person", "car", "fire hydrant"}                    # 의자는 넘기지 않음
    assert "chair" in tracked_names                                      # (추적은 하지만)


@pytest.mark.parametrize("cls, height, width, nearest", [
    ("person", 1.7, 0.5, 0.6), ("bicycle", 1.05, 0.5, 0.6), ("car", 1.5, 1.8, 0.6), ("truck", 3.0, 2.4, 0.6),
    ("fire hydrant", 0.8, 0.3, 0.8),              # 낮은 물체는 더 가까워지면 화각 아래로 벗어나 보이지 않는다
])
def test_object_straight_ahead_never_disappears(cls, height, width, nearest):
    """정면 물체가 바로 앞까지 다가오는 동안 tracks 에서 사라지지 않고, 거리와 접근 속도가 실제와 비슷하다."""
    pipeline = HazardPipeline(camera=CAM)
    objs = [dict(id=1, cls=cls, X0=0.05, D0=7.0, H=height, W=width)]
    for k in range(54):
        true_d = 7.0 - 0.12 * k
        if true_d < nearest:
            break
        dets, _ = scene_detections(objs, k / 10.0, 1.2, 1.0, random.Random(k), with_track_id=False)
        data = pipeline.process_detections(dets, k / 10.0, 640, 480)
        check_tracking_data(data)
        assert len(data["tracks"]) == 1, (k, true_d, pipeline.last_features)
        track = data["tracks"][0]
        if k >= 5:
            assert abs(track["distance_m"] - true_d) < 0.25 * true_d + 0.15, (true_d, track)
            assert abs(track["closing_speed_mps"] - 1.2) < 0.6, (true_d, track)
        if true_d < 1.7:
            assert track["path"] == "in_path" and track["reliable"] is False    # 근사 거리라는 표시


def test_person_appearing_right_in_front_is_passed_at_once():
    """처음부터 발이 잘린 채 1.5 m 앞에 나타나도 두 번째 프레임부터 거리와 함께 나온다."""
    pipeline = HazardPipeline(camera=CAM)
    objs = [dict(id=1, cls="person", X0=0.0, D0=1.5, H=1.7, W=0.5)]
    for k in range(5):
        dets, _ = scene_detections(objs, k / 10.0, 1.2, 0.5, random.Random(k), with_track_id=False)
        data = pipeline.process_detections(dets, k / 10.0, 640, 480)
        track = data["tracks"][0]
        assert abs(track["distance_m"] - (1.5 - 0.12 * k)) < 0.35 * 1.5
    assert track["path"] == "in_path"


def test_passing_side_car_does_not_become_near_in_path():
    """옆(2.6 m)을 지나치는 차가 화면 옆과 아래로 잘려도 바로 앞에 있는 것으로 바뀌지 않는다."""
    pipeline = HazardPipeline(camera=CAM)
    objs = [dict(id=1, cls="car", X0=2.6, D0=9.0, H=1.5, W=1.8)]
    paths = []
    for k in range(75):
        dets, _ = scene_detections(objs, k / 10.0, 1.2, 1.0, random.Random(k), with_track_id=False)
        data = pipeline.process_detections(dets, k / 10.0, 640, 480)
        paths += [t["path"] for t in data["tracks"]]
        assert all(t["distance_m"] > 1.2 for t in data["tracks"]), (k, data["tracks"])
    assert paths and paths.count("in_path") == 0


def test_stop_sign_has_distance():
    pipeline = HazardPipeline(camera=CAM)
    for k in range(6):
        z = 6.0 - 0.12 * k                                              # 2 m 높이에 있는 0.75 m 표지판
        half, top = 0.375 * CAM.fx / z, 240 - CAM.fx * (2.35 - 1.2) / z
        box = [400 - half, top, 400 + half, top + 2 * half, 0.9, 11]
        data = pipeline.process_detections([box], k / 10.0, 640, 480)
    check_tracking_data(data)
    assert data["tracks"][0]["class_name"] == "stop sign"
    assert data["tracks"][0]["distance_m"] == pytest.approx(5.4, rel=0.1)


def test_closing_speed_sign():
    """다가오면 +, 멀어지면 −, 같은 속도로 같은 방향이면 0 근처."""
    speeds = {}
    for name, v in (("approaching", 1.0), ("static", 0.0), ("same", -1.2), ("away", -2.5)):
        pipeline = HazardPipeline(camera=CAM)
        for k in range(15):
            dets, _ = scene_detections([dict(id=1, cls="person", X0=0.2, D0=8.0, vZ=v, H=1.65, W=0.5)], k / 10.0, 1.2,
                                       with_track_id=False)
            data = pipeline.process_detections(dets, k / 10.0, 640, 480)
        speeds[name] = data["tracks"][0]["closing_speed_mps"]
    assert speeds["approaching"] == pytest.approx(2.2, rel=0.1)
    assert speeds["static"] == pytest.approx(1.2, rel=0.1)               # 정지 물체 = 걷는 속도
    assert abs(speeds["same"]) < 0.15 and speeds["away"] < -1.0


# ------------------------------------------------------------------ 상태 초기화
def test_rotation_source_is_reset_before_measuring_when_time_goes_back():
    """영상이 처음으로 돌아가면(시각 역행) 카메라 각도도 새로 잰 값이 쓰인다 (옛 각도가 섞이지 않음)."""
    class Source:
        def __init__(self):
            self.yaw = 0.0

        def reset(self):
            self.yaw = 0.0

        def __call__(self, image, boxes):
            self.yaw += 0.05
            return CameraRotation(self.yaw, 0.0, 0.0)

    box = {"class_id": 0, "class_name": "person", "confidence": 0.9, "bbox": [300, 150, 340, 300]}
    pipeline = HazardPipeline(detector=lambda image: [box], camera=CAM, rotation_source=Source())
    for k in range(20):
        pipeline.process_image(IMAGE, 100.0 + k / 10.0)
    assert pipeline._last_rotation.yaw == pytest.approx(1.0)
    pipeline.process_image(IMAGE, 50.0)
    assert pipeline._last_rotation.yaw == pytest.approx(0.05)            # 초기화된 뒤에 잰 값
    for k in range(1, 8):
        pipeline.process_image(IMAGE, 50.0 + k / 10.0)
    assert all(math.isfinite(f.bearing_deg) for f in pipeline.last_features)


def test_failed_frame_clears_debug_values():
    detector = Walk(OBJECTS, fail_at={3})
    pipeline = HazardPipeline(detector=detector, camera=CameraModel(640, 480))
    for k in range(4):
        data = pipeline.process_image(IMAGE, k / 10.0)
    assert data["success"] is False and pipeline.last_detections == [] and pipeline.last_features == []
    assert pipeline.process_image(IMAGE, 0.4)["tracks"]                   # 다음 프레임부터 추적이 이어진다


# ------------------------------------------------------------------ 예제 스크립트
def test_run_video_creates_evaluator_once(tmp_path):
    """run_video.py 는 hazard_evaluator 가 있으면 한 번만 만들고 프레임마다 evaluate 를 부른다."""
    pytest.importorskip("cv2")
    (tmp_path / "hazard_evaluator.py").write_text(
        "created = 0\n"
        "class HazardEvaluator:\n"
        "    def __init__(self):\n"
        "        global created\n"
        "        created += 1\n"
        "        self.n = 0\n"
        "    def evaluate(self, tracking_data):\n"
        "        assert list(tracking_data) == ['success', 'frames', 'tracks']\n"
        "        self.n += 1\n"
        "        return {'feedback_id': f'{self.n:04d}', 'created': created}\n", encoding="utf-8")
    script = (
        "import sys, types, numpy as np\n"
        f"sys.path[:0] = [{str(tmp_path)!r}, {str(ROOT / 'examples')!r}]\n"
        "import run_video as rv\n"
        "rv.UltralyticsDetector = lambda cfg: (lambda image: [{'class_id': 0, 'class_name': 'person',"
        " 'confidence': 0.9, 'bbox': [300, 150, 340, 300]}])\n"
        "class Source:\n"
        "    live, fps, requested_size, n = False, 10.0, None, 0\n"
        "    def read(self, timeout=5.0):\n"
        "        self.n += 1\n"
        "        return None if self.n > 6 else (np.zeros((480, 640, 3), np.uint8), self.n / 10)\n"
        "sys.argv = ['run_video.py', '--source', 'x.mp4']\n"
        "rv.run(rv.parse_args(), Source())\n")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True,
                            cwd=str(tmp_path))
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(lines) == 6
    assert '"feedback_id": "0001", "created": 1' in lines[0] and '"feedback_id": "0006", "created": 1' in lines[-1]
