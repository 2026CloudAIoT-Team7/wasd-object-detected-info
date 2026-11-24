"""
motion.VisualRotationEstimator 검증 (opencv-python 이 있을 때만).
알고 있는 이동·회전을 준 합성 영상에서 카메라 각도를 되찾는지 확인한다.
"""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from object_detected_info.config import CameraModel  # noqa: E402
from object_detected_info.motion import VisualRotationEstimator  # noqa: E402

CAM = CameraModel(640, 480)


def textured_image(seed=0, size=(480, 640)):
    """배경 특징점이 많은 무작위 무늬."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, size=(size[0] // 4, size[1] // 4), dtype=np.uint8)
    img = cv2.resize(noise, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (5, 5), 0)


def shifted(img, dx, dy, angle_deg=0.0):
    """(dx, dy) 만큼 움직이고 화면 가운데를 기준으로 angle_deg 만큼 도는 영상 (카메라 회전을 흉내냄)."""
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    m[0, 2] += dx
    m[1, 2] += dy
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def angle_per_px():
    return math.atan(1.0 / CAM.fx)


def test_estimates_yaw_from_background_shift():
    """배경이 왼쪽으로 20px 이동 = 카메라가 오른쪽으로 돎 (yaw +)."""
    img = textured_image()
    est = VisualRotationEstimator(CAM)
    assert est(img).ok is False                       # 첫 프레임은 기준이 없다
    rot = est(shifted(img, -20, 0))
    assert rot.ok
    assert rot.yaw == pytest.approx(20 * angle_per_px(), rel=0.1)
    assert abs(rot.pitch) < 0.3 * rot.yaw and abs(rot.roll) < 0.02


def test_estimates_pitch_and_roll_signs():
    img = textured_image(1)
    est = VisualRotationEstimator(CAM)
    est(img)
    down = est(shifted(img, 0, -12))                  # 배경이 위로 = 카메라가 아래로 숙임 (pitch +)
    assert down.pitch > 0 and down.pitch == pytest.approx(12 * angle_per_px(), rel=0.15)
    est2 = VisualRotationEstimator(CAM)
    est2(img)
    rolled = est2(shifted(img, 0, 0, -2.0))           # 영상 내용이 화면에서 시계 방향으로 2° (opencv 음각은 시계 방향)
    assert rolled.roll == pytest.approx(math.radians(2.0), rel=0.3)


def test_accumulates_over_frames_and_handles_failure():
    img = textured_image(2)
    est = VisualRotationEstimator(CAM)
    est(img)
    for k in range(1, 4):
        est(shifted(img, -10 * k, 0))                 # 누적 yaw ≈ 30px
    assert est(shifted(img, -30, 0)).yaw == pytest.approx(30 * angle_per_px(), rel=0.1)
    blank = est(np.zeros((480, 640), np.uint8))       # 특징점이 없는 화면 → 실패, 각도는 그대로
    assert blank.ok is False


def test_masks_detected_objects():
    """화면 대부분을 덮는 물체가 움직여도 (배경에 가린 부분이 없어도) 검출 박스를 빼고 배경만 본다."""
    img = textured_image(3)
    est = VisualRotationEstimator(CAM)
    moved = shifted(img, -6, 0)
    moved[100:400, 200:440] = np.roll(img[100:400, 200:440], 60, axis=1)   # 큰 물체가 반대 방향으로 움직임
    est(img, [(200, 100, 440, 400)])
    rot = est(moved, [(200, 100, 440, 400)])
    assert rot.ok and rot.yaw == pytest.approx(6 * angle_per_px(), rel=0.25)


def test_reset_restarts_accumulation():
    img = textured_image(4)
    est = VisualRotationEstimator(CAM)
    est(img)
    est(shifted(img, -10, 0))
    assert est(shifted(img, -20, 0)).yaw > 0
    est.reset()
    first = est(img)
    assert (first.yaw, first.pitch, first.roll) == (0.0, 0.0, 0.0)
