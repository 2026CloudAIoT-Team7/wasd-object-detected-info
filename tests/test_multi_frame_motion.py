"""여러 시점의 특징점으로 카메라 움직임과 물체 움직임을 구분하는지 시험한다."""

import math
from dataclasses import replace

import numpy as np
import pytest

from object_detected_info import TRACK_FIELDS, HazardPipeline
from simulation import CAM, clamp, project

WIDTH, HEIGHT = CAM.image_width, CAM.image_height
FRAME_INTERVAL = 0.08


@pytest.fixture
def render_motion_scene():
    """서로 다른 깊이의 배경과 움직이는 물체를 핀홀 카메라로 투영한다."""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(2296)

    def texture(rows, cols):
        source = rng.integers(20, 235, (rows, cols), dtype=np.uint8)
        return cv2.resize(source, (3 * cols, 3 * rows), interpolation=cv2.INTER_LINEAR)

    background = [
        ((-22, 22, -11, 12, 18.0), texture(180, 220)),
        ((2.3, 13, -3.5, 5.0, 8.4), texture(145, 185)),
        ((-11, -0.10, -3.5, 5.0, 5.35), texture(225, 320)),
    ]
    parked_texture = texture(26, 34)
    moving_texture = texture(17, 19)
    ground_texture = texture(150, 150)

    def render(t, clipped=False, with_track_id=True, approaching=False):
        gray = np.full((HEIGHT, WIDTH), 112, dtype=np.uint8)
        camera = replace(CAM, pitch_deg=CAM.pitch_deg + 1.1 * math.sin(6.0 * t))
        camera_x = 0.0 if approaching else 0.06 * math.sin(4.0 * t)
        camera_z = 1.05 * t

        def paint_corners(world_corners, pattern):
            image_corners = np.float32([
                project(camera, x - camera_x, depth - camera_z, y) for x, depth, y in world_corners
            ])
            h, w = pattern.shape
            pattern_corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            warp = cv2.getPerspectiveTransform(pattern_corners, image_corners)
            cv2.warpPerspective(pattern, warp, (WIDTH, HEIGHT), dst=gray, borderMode=cv2.BORDER_TRANSPARENT)
            return clamp([*image_corners.min(axis=0), *image_corners.max(axis=0)], WIDTH, HEIGHT)

        def paint(panel, pattern):
            x1, x2, bottom, top, depth = panel
            corners = [(x1, depth, top), (x2, depth, top), (x2, depth, bottom), (x1, depth, bottom)]
            return paint_corners(corners, pattern)

        for panel, pattern in background:
            paint(panel, pattern)
        if approaching:
            ground_corners = [(-7, 14, 0), (7, 14, 0), (7, 1.7, 0), (-7, 1.7, 0)]
            paint_corners(ground_corners, ground_texture)
            moving_x, elevation, depth = 0.55, 0.0, 5.9 - 1.8 * t
        else:
            moving_x, elevation, depth = 0.35 + 1.4 * t, 0.48 * t, 5.9
        moving_box = paint((moving_x - 0.64, moving_x + 0.64, elevation, elevation + 1.25, depth), moving_texture)
        parked_x = -3.55 if clipped else -1.65
        parked_box = paint((parked_x - 0.90, parked_x + 0.90, 0.0, 1.4, 5.35), parked_texture)
        detections = [
            {"class_id": 2, "class_name": "car", "confidence": 0.94, "bbox": box,
             "track_id": i if with_track_id else None}
            for i, box in enumerate((parked_box, moving_box), start=1)
        ]
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), detections

    return render


def _states(pipeline):
    return {det["track_id"]: det["motion_state"] for det in pipeline.last_detections}


@pytest.fixture
def confirmation():
    pytest.importorskip("cv2")
    from object_detected_info.multi_frame_motion import _Confirmation

    return _Confirmation()


def test_one_moving_sample_does_not_end_stationary_track(confirmation):
    """정지 확인이 한 번의 이동 값보다 우선하며 이전 이동 후보도 지운다."""
    confirmation.observe("stationary", 0.00)
    assert confirmation.visible(0.00) == "stationary"
    confirmation.observe("moving", 0.11)
    assert confirmation.visible(0.11) == "stationary"
    confirmation.observe("stationary", 0.23)
    confirmation.observe("moving", 0.34)
    confirmation.observe("moving", 0.45)
    assert confirmation.visible(0.45) == "stationary"


def test_confirmation_requires_sustained_start_and_stop(confirmation):
    """세 번의 이동과 두 번의 정지 관측으로 움직임 변화를 확인한다."""
    confirmation.observe("moving", 0.00)
    confirmation.observe("moving", 0.08)
    assert confirmation.visible(0.08) is None
    confirmation.observe("moving", 0.16)
    assert confirmation.visible(0.16) is None
    confirmation.observe("moving", 0.24)
    assert confirmation.visible(0.24) == "moving"

    confirmation.observe("stationary", 0.31)
    assert confirmation.visible(0.31) == "moving"
    confirmation.observe("stationary", 0.34)
    assert confirmation.visible(0.34) == "moving"
    confirmation.observe("stationary", 0.45)
    assert confirmation.visible(0.45) == "stationary"


def test_confirmation_expires_when_evidence_goes_missing(confirmation):
    """잠깐 근거가 사라져도 상태는 이어지지만 시간이 지나면 보류한다."""
    confirmation.observe("stationary", 0.00)
    confirmation.observe(None, 0.11)
    assert confirmation.visible(0.23) == "stationary"
    assert confirmation.visible(0.25) is None


def test_confirmation_discounts_old_moving_samples(confirmation):
    """시간 창에 들어오지 않는 이동 관측으로 상태를 확정하지 않는다."""
    confirmation.observe("moving", 0.00)
    confirmation.observe("moving", 0.12)
    confirmation.observe("moving", 0.54)
    assert confirmation.visible(0.54) is None


def test_two_strong_samples_can_confirm_motion_before_three_regular_samples(confirmation):
    """강한 표본은 두 번 필요하고, 약한 표본은 강한 표본 수에 포함되지 않는다."""
    confirmation.observe("stationary", 0.00)
    confirmation.observe("moving", 0.06, strong=True)
    assert confirmation.visible(0.06) == "stationary"
    confirmation.observe("moving", 0.18)
    assert confirmation.visible(0.18) == "stationary"
    confirmation.observe("moving", 0.20, strong=True)
    assert confirmation.visible(0.20) == "moving"


@pytest.mark.parametrize("second_time", [0.08, 0.37])
def test_strong_moving_samples_must_be_separate_but_recent(confirmation, second_time):
    """연이어 붙거나 너무 오래 떨어진 강한 이동 표본은 빠른 확정에 쓰지 않는다."""
    confirmation.observe("moving", 0.00, strong=True)
    confirmation.observe("moving", second_time, strong=True)
    assert confirmation.visible(second_time) is None


def test_pedestrian_leg_motion_is_relative_to_the_torso():
    """카메라 이동과 확대만으로는 보행 단서를 만들지 않는다."""
    pytest.importorskip("cv2")
    from object_detected_info.multi_frame_motion import _leg_motion

    points = np.float32([[24, 18], [42, 22], [25, 37], [42, 44], [28, 55], [42, 51],
                         [21, 70], [39, 75], [22, 88], [44, 90]])
    camera_only = points * 1.04 + np.float32([3, -4])
    assert not _leg_motion(points, camera_only, (0, 0, 70, 100))

    walking = camera_only.copy()
    walking[-4:] += np.float32([[-5, 2], [5, -3], [-6, 1], [6, 2]])
    assert _leg_motion(points, walking, (0, 0, 70, 100))


@pytest.mark.parametrize("clipped", [False, True])
def test_default_pipeline_separates_two_textured_objects_while_camera_moves(render_motion_scene, clipped):
    """시차가 있는 보행 장면에서 정지 물체와 횡이동 물체를 따로 판정한다."""
    detections = []
    pipeline = HazardPipeline(camera=CAM, detector=lambda _image: detections, enable_motion_labels=True)

    for i in range(11):
        t = i * FRAME_INTERVAL
        image, detections = render_motion_scene(t, clipped=clipped, with_track_id=False)
        result = pipeline.process_image(image, t)
        if i == 0:
            first_parked_box = detections[0]["bbox"]
            assert _states(pipeline) == {1: "unknown", 2: "unknown"}

    assert np.linalg.norm(np.subtract(detections[0]["bbox"], first_parked_box)) > 10
    if clipped:
        assert detections[0]["bbox"][0] == 0
    assert _states(pipeline) == {1: "stationary", 2: "moving"}
    assert result["success"]
    assert [tuple(track) for track in result["tracks"]] == [TRACK_FIELDS, TRACK_FIELDS]


def test_forward_approach_differs_from_ego_motion_on_the_same_floor(render_motion_scene):
    """카메라가 정면으로 전진할 때도 실제 접근하는 물체와 주차된 물체를 구분한다."""
    pipeline = HazardPipeline(camera=CAM, enable_motion_labels=True)
    states = []
    for i in range(17):
        t = i * FRAME_INTERVAL
        image, detections = render_motion_scene(t, approaching=True)
        pipeline.process_detections(detections, t, WIDTH, HEIGHT, run_tracker=False, image=image)
        states.append(_states(pipeline))

    assert states[0] == {1: "unknown", 2: "unknown"}
    assert all(frame[1] != "moving" for frame in states)
    assert any(frame == {1: "stationary", 2: "moving"} for frame in states)


def test_two_distinct_earlier_images_are_required(render_motion_scene):
    """한 번의 프레임 비교로 움직임을 확정하지 않는다."""
    pipeline = HazardPipeline(camera=CAM, enable_motion_labels=True)
    for t in (0.0, 0.25):
        image, detections = render_motion_scene(t)
        pipeline.process_detections(detections, t, WIDTH, HEIGHT, run_tracker=False, image=image)
        assert _states(pipeline) == {1: "unknown", 2: "unknown"}


def test_missing_track_and_reset_do_not_reuse_old_motion_evidence(render_motion_scene):
    """사라졌다가 같은 ID로 돌아와도 새로운 프레임으로 다시 판정한다."""
    pipeline = HazardPipeline(camera=CAM, enable_motion_labels=True)
    for i in range(11):
        t = i * FRAME_INTERVAL
        image, detections = render_motion_scene(t)
        pipeline.process_detections(detections, t, WIDTH, HEIGHT, run_tracker=False, image=image)
    assert _states(pipeline)[2] == "moving"

    t += FRAME_INTERVAL
    image, detections = render_motion_scene(t)
    pipeline.process_detections(detections[:1], t, WIDTH, HEIGHT, run_tracker=False, image=image)
    assert 2 not in _states(pipeline)

    t += FRAME_INTERVAL
    image, detections = render_motion_scene(t)
    pipeline.process_detections(detections, t, WIDTH, HEIGHT, run_tracker=False, image=image)
    assert _states(pipeline)[2] == "unknown"

    pipeline.reset()
    pipeline.process_detections(detections, t, WIDTH, HEIGHT, run_tracker=False, image=image)
    assert _states(pipeline) == {1: "unknown", 2: "unknown"}


def test_untextured_images_stay_unknown(render_motion_scene):
    """특징점이 없는 영상에서 박스 좌표만으로 독립 움직임을 확정하지 않는다."""
    pipeline = HazardPipeline(camera=CAM, enable_motion_labels=True)
    for i in range(11):
        t = i * FRAME_INTERVAL
        image, detections = render_motion_scene(t)
        pipeline.process_detections(detections, t, WIDTH, HEIGHT, run_tracker=False, image=np.zeros_like(image))
    assert _states(pipeline) == {1: "unknown", 2: "unknown"}
