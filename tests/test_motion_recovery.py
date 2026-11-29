"""검출이 끊겨도 확인된 움직임만 짧게 복구하는지 검증한다."""

import numpy as np
import pytest

from object_detected_info import TRACK_FIELDS, CameraModel, Detection, HazardPipeline

CAMERA = CameraModel(320, 240)
FRAME_INTERVAL = 0.08


@pytest.fixture
def motorcycle_scene():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(883)
    background = cv2.resize(rng.integers(25, 150, (60, 80), dtype=np.uint8), (320, 240))
    pattern = cv2.resize(rng.integers(25, 245, (16, 21), dtype=np.uint8), (84, 64))

    def render(position):
        x = 45 + position * 7
        image = background.copy()
        image[110:174, x:x + 84] = pattern
        detection = Detection((x, 110, x + 84, 174), 0.30, 3, "motorcycle")
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), detection

    return render


def test_weak_motorcycle_moves_through_a_short_detector_gap(motorcycle_scene):
    """실제 영상 특징점으로 이동 박스를 이어가고 관측 유효 시간이 지나면 지운다."""
    detections = []

    def detector(_image):
        return detections

    pipeline = HazardPipeline(camera=CAMERA, detector=detector, enable_motion_recovery=True)
    baseline = HazardPipeline(camera=CAMERA, detector=detector)
    for i in range(12):
        timestamp = i * FRAME_INTERVAL
        image, expected = motorcycle_scene(i)
        detections = [expected] if i < 9 else []

        assert pipeline.process_image(image, timestamp) == baseline.process_image(image, timestamp)
        assert pipeline.last_detections == baseline.last_detections
        assert all(record["track_id"] is None for record in pipeline.last_detections)
        extra = pipeline.last_recovered_movements
        if i < 2:
            assert not extra
        if i == 8:
            assert len(extra) == 1
            assert extra[0]["observed"] is True
            assert extra[0]["confidence"] == pytest.approx(0.30)
            recovered_id = extra[0]["motion_recovery_id"]
        if i in (9, 10):
            assert len(extra) == 1
            assert extra[0]["motion_recovery_id"] == recovered_id
            assert extra[0]["motion_state"] == "moving"
            assert extra[0]["class_name"] == "motorcycle"
            assert extra[0]["track_id"] is None
            assert extra[0]["observed"] is False
            assert extra[0]["confidence"] is None
            np.testing.assert_allclose(extra[0]["bbox"], expected.bbox, atol=2)
        if i == 11:
            assert not extra


def test_recovery_respects_actual_stop_and_preserves_hazard_output(motorcycle_scene):
    """정지한 후보는 내보내지 않고, 정상 검출의 추적 ID와 위험 지표를 보존한다."""
    pipeline = HazardPipeline(camera=CAMERA, enable_motion_recovery=True)
    baseline = HazardPipeline(camera=CAMERA)
    person = Detection((237, 96, 280, 173), 0.93, 0, "person")
    for i in range(23):
        image, weak = motorcycle_scene(min(i, 8))
        timestamp = i * FRAME_INTERVAL
        detections = [person, weak]
        result = pipeline.process_detections(detections, timestamp, 320, 240, image=image)
        assert result == baseline.process_detections(detections, timestamp, 320, 240, image=image)
        assert [tuple(track) for track in result["tracks"]] == [TRACK_FIELDS]
        assert result["tracks"][0]["class_name"] == "person"
        if i == 8:
            assert [record["class_name"] for record in pipeline.last_recovered_movements] == ["motorcycle"]

    assert pipeline.last_recovered_movements == []


@pytest.mark.parametrize("wrong_shape", [False, True])
def test_invalid_image_severs_optical_motion_history(motorcycle_scene, wrong_shape):
    """영상이 빠지거나 해상도가 틀리면 이전 영상의 복구 후보를 버린다."""
    from object_detected_info.motion_recovery import MotionRecovery

    recovery = MotionRecovery()
    for i in range(9):
        image, detection = motorcycle_scene(i)
        extra = recovery.update(image, i * FRAME_INTERVAL, CAMERA, [detection], {})
    assert len(extra) == 1

    image, _ = motorcycle_scene(9)
    invalid = image[:-1] if wrong_shape else None
    assert recovery.update(invalid, 9 * FRAME_INTERVAL, CAMERA, [], {}) == []

    image, _ = motorcycle_scene(10)
    assert recovery.update(image, 10 * FRAME_INTERVAL, CAMERA, [], {}) == []


@pytest.fixture
def dense_recovery(monkeypatch, motorcycle_scene):
    """광류 영역과 희소 판정을 따로 주입해 융합 규칙만 검증한다."""
    from object_detected_info.motion_recovery import MotionRecovery

    recovery = MotionRecovery()
    regions = []
    sparse = {}
    monkeypatch.setattr(recovery._dense_motion, "update", lambda _image, _timestamp, *, evaluate=True: regions)
    monkeypatch.setattr(recovery._motion, "update", lambda *_args: sparse)
    return recovery, regions, sparse


def _compact_region(detection):
    x1, y1, x2, y2 = detection.bbox
    return (x1 + 11, y1 + 10, x2 - 11, y2 - 10)


def test_dense_support_needs_compact_overlap_with_anchored_box(motorcycle_scene):
    """박스를 덮는 넓은 영역이나 가늘게 겹치는 도로 무늬는 근거로 세지 않는다."""
    from object_detected_info.motion_recovery import _dense_agrees

    _, detection = motorcycle_scene(0)
    box = np.asarray(detection.bbox, dtype=float)
    assert _dense_agrees(box, [_compact_region(detection)])
    assert not _dense_agrees(box, [(1, 154, 176, 170)])
    assert not _dense_agrees(box, [(1, 10, 317, 235)])
    assert not _dense_agrees(box, [(210, 120, 280, 172)])


def test_dense_regions_do_not_seed_recovery_without_a_detection(dense_recovery, motorcycle_scene):
    """같은 영역이 여러 프레임에 남아도 검출 이력이 없으면 복구 박스를 만들지 않는다."""
    recovery, regions, _sparse = dense_recovery
    for i in range(4):
        image, detection = motorcycle_scene(i)
        regions[:] = [_compact_region(detection)]
        assert recovery.update(image, i * FRAME_INTERVAL, CAMERA, [], {}) == []


def test_dense_support_on_two_frames_recovers_an_anchored_motorcycle(dense_recovery, motorcycle_scene):
    """약한 이륜차 검출과 두 차례의 밀집 광류 영역을 함께 요구한다."""
    recovery, regions, _sparse = dense_recovery
    for i in range(4):
        image, detection = motorcycle_scene(i)
        regions[:] = [_compact_region(detection)] if i >= 2 else []
        result = recovery.update(image, i * FRAME_INTERVAL, CAMERA, [detection], {})
        if i < 3:
            assert result == []

    assert len(result) == 1
    assert result[0]["motion_state"] == "moving"
    assert result[0]["motion_evidence"] == "dense"
    assert result[0]["class_name"] == "motorcycle"
    assert result[0]["track_id"] is None
    np.testing.assert_allclose(result[0]["bbox"], detection.bbox, atol=2)


def test_sparse_stationary_blocks_dense_motion(dense_recovery, motorcycle_scene, monkeypatch):
    """같은 영역을 반복 확인해도 희소 특징점이 정지를 확인하면 이동으로 표시하지 않는다."""
    recovery, regions, _sparse = dense_recovery

    def stationary(_image, _timestamp, _camera, detections):
        return {det.track_id: "stationary" for det in detections if det.track_id is not None}

    monkeypatch.setattr(recovery._motion, "update", stationary)
    for i in range(5):
        image, detection = motorcycle_scene(i)
        regions[:] = [_compact_region(detection)]
        assert recovery.update(image, i * FRAME_INTERVAL, CAMERA, [detection], {}) == []
