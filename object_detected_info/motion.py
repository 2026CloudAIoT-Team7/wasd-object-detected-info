"""
motion.py — 영상만으로 카메라 자세 변화(좌우·상하 회전, 기울어짐)를 재는 모듈 (선택 기능, opencv-python 필요).

걸음 흔들림을 빼려면 카메라 각도가 필요하다. IMU(자이로)가 있으면 그것이 가장 좋지만, 없을 때는
연속한 두 프레임의 배경 특징점이 어떻게 움직였는지(희소 광류)로 카메라 회전을 추정한다.
    카메라가 오른쪽으로 돌면 배경은 화면에서 왼쪽으로,
    아래로 숙이면 위로 움직인다.
검출된 물체 영역은 스스로 움직일 수 있으므로 제외하고, 배경의 움직임에 부분 아핀 변환(회전 + 배율 + 이동)을 맞춘다.

이 모듈만 OpenCV 를 쓰므로 패키지의 나머지 부분(numpy)과 분리되어 있다.
안드로이드에서는 카메라에 붙인 IMU 가 있으면 CameraRotation 을 직접 만들어 넘기고 이 모듈은 쓰지 않는 것을 권장한다.

한계
    - 특징점이 거의 없는 장면(벽·하늘·어두움)이나 화면 대부분을 사람이 가리는 장면에서는 실패한다
      (CameraRotation.ok = False).
    - 빠르게 걸을 때 생기는 확대(전진)·가까운 배경의 시차 때문에 각도가 조금씩 흘러가지만,
      stabilize.GaitReference 가 느린 흐름(드리프트)을 따라가므로 판정에는 영향이 작다.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Sequence, Tuple

import numpy as np

from .config import CameraModel
from .stabilize import CameraRotation


class VisualRotationEstimator:
    """연속한 영상 프레임에서 카메라 회전을 누적해 재는 호출 가능 객체.

    사용법 (HazardPipeline 에 넣어 쓴다):
        pipeline = HazardPipeline(detector=UltralyticsDetector(), camera=cam,
                                  rotation_source=VisualRotationEstimator(cam))

    직접 호출할 때는 프레임 순서대로, 검출 bbox 들을 함께 넘긴다:
        rotation = estimator(bgr_image, boxes)     # CameraRotation (스트림 시작 이후 누적, rad)
    """

    def __init__(self, camera: CameraModel, max_width: int = 320, max_corners: int = 300,
                 min_features: int = 12, min_inliers: int = 8, mask_margin_px: float = 4.0) -> None:
        """추정기를 만든다.

        Args:
            camera: 원본 해상도 카메라 모델 (fx, fy 로 픽셀 이동을 각도로 바꾼다).
            max_width: 광류를 계산할 이미지의 최대 폭(px). 작을수록 빠르고, 작게 할수록 큰 흔들림에도 안정적이다.
            max_corners: 추적할 특징점 수 (줄인 이미지 기준).
            min_features: 특징점이 이보다 적으면 회전을 재지 않는다.
            min_inliers: 배경 움직임에 맞는 특징점이 이보다 적으면 회전을 재지 않는다.
            mask_margin_px: 검출 bbox 주변에 더 빼는 여백(px, 원본 해상도).
        """
        self.camera = camera
        self.max_width = int(max_width)
        self.max_corners = int(max_corners)
        self.min_features = int(min_features)
        self.min_inliers = int(min_inliers)
        self.mask_margin_px = float(mask_margin_px)
        self.reset()

    def reset(self) -> None:
        """누적된 각도를 0 으로 되돌리고 이전 프레임을 잊는다 (새 영상 스트림)."""
        self._angles = np.zeros(3)          # yaw, pitch, roll (rad, 누적)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_boxes: Sequence[Tuple[float, float, float, float]] = ()

    def __call__(self, image: Any, boxes: Iterable[Sequence[float]] = ()) -> CameraRotation:
        """이미지 한 장을 받아 지금까지의 카메라 회전을 돌려준다.

        Args:
            image: BGR 또는 흑백 이미지 (np.ndarray).
            boxes: 이 프레임의 검출 bbox 들 [x1, y1, x2, y2] (원본 px). 물체 영역은 다음 프레임의 배경 특징점에서 뺀다.

        Returns:
            CameraRotation (누적 각도). 첫 프레임이나 재지 못한 프레임은 ok = False 이고 이전 각도를 그대로 돌려준다.
        """
        import cv2  # 선택 의존성

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scale = min(1.0, self.max_width / float(gray.shape[1]))
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok = False
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            step = self._estimate_step(self._prev_gray, gray, self._prev_boxes, scale)
            if step is not None:
                self._angles = self._angles + np.asarray(step, dtype=float)
                ok = True
        self._prev_gray = gray
        self._prev_boxes = [tuple(float(v) for v in b) for b in boxes]
        yaw, pitch, roll = self._angles
        return CameraRotation(float(yaw), float(pitch), float(roll), ok)

    def _estimate_step(self, prev: np.ndarray, cur: np.ndarray, boxes: Sequence[Tuple[float, ...]],
                       scale: float) -> Optional[Tuple[float, float, float]]:
        """두 프레임 사이의 카메라 회전 (yaw, pitch, roll 변화량, rad) 을 배경 광류로 잰다. 실패하면 None."""
        import cv2

        h, w = prev.shape[:2]
        mask = np.full((h, w), 255, np.uint8)
        pad = self.mask_margin_px * scale + 1.0
        for x1, y1, x2, y2 in boxes:
            left, top = max(0, int(x1 * scale - pad)), max(0, int(y1 * scale - pad))
            right, bottom = min(w, int(x2 * scale + pad) + 1), min(h, int(y2 * scale + pad) + 1)
            if right > left and bottom > top:
                mask[top:bottom, left:right] = 0
        corners = cv2.goodFeaturesToTrack(prev, maxCorners=self.max_corners, qualityLevel=0.01,
                                          minDistance=max(3, round(8 * scale)), mask=mask)
        if corners is None or len(corners) < self.min_features:
            return None
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, corners, None, winSize=(21, 21), maxLevel=4)
        if nxt is None:
            return None
        good = status.ravel() == 1
        if int(good.sum()) < self.min_features:
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(corners[good], nxt[good], method=cv2.RANSAC,
                                                      ransacReprojThreshold=max(1.0, 2.0 * scale))
        if matrix is None or inliers is None or int(inliers.sum()) < self.min_inliers:
            return None
        # 화면 중심이 어디로 옮겨졌는지로 좌우·상하 회전을 재고, 배경 전체 회전을 roll 로 쓴다
        cx, cy = w / 2.0, h / 2.0
        moved = matrix @ np.array([cx, cy, 1.0])
        dx, dy = float(moved[0] - cx), float(moved[1] - cy)                     # 줄인 이미지 px
        roll = math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
        # 초점거리도 줄인 이미지 기준으로 바꾼다 (카메라 모델과 다른 해상도의 영상이 들어와도 맞는다)
        fx = self.camera.fx * w / float(self.camera.image_width)
        fy = self.camera.fy * h / float(self.camera.image_height)
        return -math.atan(dx / fx), -math.atan(dy / fy), roll
