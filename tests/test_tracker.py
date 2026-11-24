import numpy as np
import pytest

from object_detected_info import tracker as tracker_module
from object_detected_info.config import TrackerConfig
from object_detected_info.tracker import ByteTracker, KalmanFilterXYAH, iou_matrix, linear_assignment


def box(x, y=100, w=50, h=100):
    return [x, y, x + w, y + h]


def step(trk, boxes, scores=None, classes=None):
    scores = [0.9] * len(boxes) if scores is None else scores
    classes = [0] * len(boxes) if classes is None else classes
    return trk.update(boxes, scores, classes)


def test_first_frame_detections_get_ids_immediately():
    trk = ByteTracker()
    assert step(trk, [box(100), box(300)], [0.9, 0.8]) == [1, 2]


def test_new_object_gets_id_from_second_consecutive_frame():
    trk = ByteTracker()
    assert step(trk, [box(100)]) == [1]
    assert step(trk, [box(100), box(300)]) == [1, None]   # 새 물체 첫 프레임: 후보
    assert step(trk, [box(100), box(300)]) == [1, 2]      # 두 번째 프레임: 확정


def test_low_score_detection_continues_existing_track():
    trk = ByteTracker()
    for _ in range(3):
        assert step(trk, [box(100)]) == [1]
    assert step(trk, [box(100)], [0.3]) == [1]            # 2차(저신뢰) 연결
    assert step(trk, [box(100)], [0.9]) == [1]


def test_low_or_medium_score_new_object_never_gets_id():
    trk = ByteTracker()
    step(trk, [box(100)])
    for _ in range(5):
        # 0.3: 저신뢰라 새 트랙을 만들지 않음, 0.55: 고신뢰지만 new_track_thresh(0.6) 미만
        assert step(trk, [box(100), box(300), box(450)], [0.9, 0.3, 0.55]) == [1, None, None]


def test_lost_track_is_recovered_within_buffer():
    trk = ByteTracker()                                   # 10 FPS → 10 프레임 대기
    for _ in range(3):
        step(trk, [box(100)])
    for _ in range(5):
        assert step(trk, []) == []
    assert step(trk, [box(100)]) == [1]


def test_lost_track_is_removed_after_buffer():
    trk = ByteTracker()
    assert trk.max_time_lost == 10
    for _ in range(3):
        step(trk, [box(100)])
    for _ in range(12):
        step(trk, [])
    assert step(trk, [box(100)]) == [None]                # 새 물체로 취급
    assert step(trk, [box(100)]) == [2]


def test_ids_follow_boxes_not_input_order():
    trk = ByteTracker()
    for k in range(20):
        a, b = box(100 + 5 * k), box(300 + 5 * k)
        if k % 2:
            assert step(trk, [b, a]) == [2, 1]
        else:
            assert step(trk, [a, b]) == [1, 2]


def test_one_frame_false_positive_does_not_consume_an_id():
    trk = ByteTracker()
    assert step(trk, [box(100)]) == [1]
    assert step(trk, [box(100), box(400)]) == [1, None]   # 한 프레임짜리 오검출
    assert step(trk, [box(100)]) == [1]                   # 후보 삭제
    assert step(trk, [box(100), box(250)]) == [1, None]
    assert step(trk, [box(100), box(250)]) == [1, 2]      # 번호가 건너뛰지 않음


def test_empty_frames_and_reset():
    trk = ByteTracker()
    assert step(trk, []) == []
    step(trk, [box(100)])
    step(trk, [box(100)])                                 # 첫 프레임이 비어 있었으므로 여기서 확정
    trk.reset()
    assert step(trk, [box(300)]) == [1]                   # 초기화 후 ID 다시 1부터


def test_frame_rate_sets_lost_buffer():
    assert ByteTracker(TrackerConfig(frame_rate=30)).max_time_lost == 30
    assert ByteTracker(TrackerConfig(frame_rate=5)).max_time_lost == 5


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    assert iou_matrix(a, b) == pytest.approx(np.array([[1.0, 1 / 3, 0.0]]))
    assert iou_matrix(a, np.zeros((0, 4))).shape == (1, 0)


@pytest.mark.parametrize("use_scipy", [True, False])
def test_linear_assignment_with_and_without_scipy(monkeypatch, use_scipy):
    if not use_scipy:
        monkeypatch.setattr(tracker_module, "_scipy_lsa", None)
    cost = np.array([[0.1, 0.9], [0.8, 0.2]])
    assert linear_assignment(cost, 0.5) == ([(0, 0), (1, 1)], [], [])
    assert linear_assignment(cost, 0.15) == ([(0, 0)], [1], [1])
    assert linear_assignment(np.zeros((0, 3)), 0.5) == ([], [], [0, 1, 2])


def test_kalman_filter_learns_constant_velocity():
    kf = KalmanFilterXYAH()
    mean, cov = kf.initiate(np.array([100.0, 200.0, 0.5, 100.0]))
    for k in range(1, 15):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, np.array([100.0 + 8.0 * k, 200.0, 0.5, 100.0]))
    mean, _ = kf.predict(mean, cov)
    assert mean[0] == pytest.approx(100.0 + 8.0 * 15, abs=1.0)
    assert mean[4] == pytest.approx(8.0, abs=0.5)


# ------------------------------------------------------------------ 카메라 흔들림 보정
def test_camera_warp_keeps_track_through_large_shift():
    """화면이 한 번에 70px 움직여도(빠른 회전) 카메라 이동량을 알려 주면 같은 ID 로 이어진다."""
    def run(with_warp):
        tr = ByteTracker(TrackerConfig(frame_rate=10))
        ids = []
        for k in range(6):
            shift = 0 if k == 0 else 70 * k        # 프레임마다 오른쪽으로 70px 씩 카메라가 돎
            box = [100 + shift, 100, 160 + shift, 260]
            warp = (lambda u, v: (u + 70, v)) if (with_warp and k > 0) else None   # 이동량을 추적기에 알린다
            ids.append(tr.update([box], [0.9], [0], warp)[0])
        return ids
    assert len(set(run(True))) == 1                      # 보정하면 ID 가 유지된다
    assert len(set(run(False))) > 1                      # 보정하지 않으면 겹침이 없어 ID 가 바뀐다


def test_camera_warp_default_is_noop():
    """camera_warp 를 주지 않으면 기존 동작과 같다."""
    a, b = ByteTracker(), ByteTracker()
    boxes = [[10, 10, 50, 90], [200, 20, 260, 120]]
    for _ in range(4):
        ra = a.update(boxes, [0.9, 0.8], [0, 2])
        rb = b.update(boxes, [0.9, 0.8], [0, 2], None)
        assert ra == rb
