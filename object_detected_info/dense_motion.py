"""카메라 정합 뒤 Farneback 밀집 광류로 이동 영역을 검출하는 CPU 비교 방법."""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]
Plane = Tuple[np.ndarray, np.ndarray]


def _camera_alignment(before: np.ndarray, after: np.ndarray) -> Optional[Tuple[np.ndarray, float, List[Plane]]]:
    """양방향 추적과 RANSAC으로 대부분의 특징점 이동을 설명하는 변환을 구한다."""
    corners = cv2.goodFeaturesToTrack(before, 500, 0.012, 6)
    if corners is None or len(corners) < 20:
        return None
    targets, good, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None, maxLevel=3)
    if targets is None or good is None:
        return None
    keep = good.ravel() != 0
    corners, targets = corners[keep], targets[keep]
    if len(corners) < 20:
        return None
    returned, good, _ = cv2.calcOpticalFlowPyrLK(after, before, targets, None, maxLevel=3)
    if returned is None or good is None:
        return None
    keep = (good.ravel() != 0) & (np.linalg.norm((returned - corners).reshape(-1, 2), axis=1) < 1.0)
    corners, targets = corners[keep], targets[keep]
    if len(corners) < 20:
        return None
    transform, inliers = cv2.findHomography(corners, targets, cv2.RANSAC, 1.65)
    if transform is None or inliers is None:
        return None
    keep = inliers.ravel() != 0
    if np.count_nonzero(keep) < max(20, 0.52 * len(corners)):
        return None
    projected = cv2.perspectiveTransform(corners[keep], transform)
    errors = np.linalg.norm((projected - targets[keep]).reshape(-1, 2), axis=1)
    scatter = float(np.quantile(errors, 0.85))
    extra = _secondary_planes(corners[~keep], targets[~keep], after.shape)
    return transform, scatter, extra


def _secondary_planes(corners: np.ndarray, targets: np.ndarray, shape: Tuple[int, int]) -> List[Plane]:
    """전진 카메라의 하단 도로 시차를 설명할 넓은 보조 평면을 찾는다."""
    planes = []
    height, width = shape
    lower = (corners[:, 0, 1] >= 0.56 * height) & (targets[:, 0, 1] >= 0.56 * height)
    corners, targets = corners[lower], targets[lower]
    for _ in range(2):
        if len(corners) < 24:
            break
        transform, inliers = cv2.findHomography(corners, targets, cv2.RANSAC, 1.4)
        if transform is None or inliers is None:
            break
        keep = inliers.ravel() != 0
        if np.count_nonzero(keep) < 22:
            break
        hull = cv2.convexHull(targets[keep])
        _, _, span_x, span_y = cv2.boundingRect(hull)
        # 사람이나 작은 이동 물체가 한 배경 평면으로 채택되는 것을 방지한다.
        if span_x >= 0.31 * width and span_y >= 0.10 * height and cv2.contourArea(hull) >= 0.027 * height * width:
            planes.append((transform, hull))
        corners, targets = corners[~keep], targets[~keep]
    return planes


def _explained_motion(flow: np.ndarray, transform: np.ndarray, planes: List[Plane], x: np.ndarray,
                      y: np.ndarray, threshold: float) -> np.ndarray:
    """다른 깊이에서 정합되는 영역의 예상 이동을 주 정합 화면으로 옮겨 비교한다."""
    explained = np.zeros_like(x, dtype=bool)
    if not planes:
        return explained
    grid = np.dstack((x, y))
    for plane, hull in planes:
        support = np.zeros_like(x, dtype=np.uint8)
        cv2.fillConvexPoly(support, np.round(hull).astype(np.int32), 1)
        inverse = cv2.invert(plane)[1]
        warped = cv2.perspectiveTransform(grid, transform @ inverse)
        displacement = warped - grid
        explained |= (support != 0) & (np.linalg.norm(flow - displacement, axis=2) <= threshold)
    return explained


def _motion_regions(before: np.ndarray, after: np.ndarray) -> List[Box]:
    """카메라 정합과 일치하지 않는 광류의 연결 영역을 찾는다."""
    alignment = _camera_alignment(before, after)
    if alignment is None:
        return []
    transform, scatter, extra = alignment
    h, w = after.shape
    registered = cv2.warpPerspective(before, transform, (w, h))
    valid = cv2.warpPerspective(np.full_like(before, 255), transform, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8))

    # 현재 화면에서 과거 정합 화면 쪽으로 재므로 박스를 현재 화면에 그대로 표시할 수 있다.
    flow = cv2.calcOpticalFlowFarneback(after, registered, None, 0.5, 3, 19, 3, 5, 1.2, 0)
    reverse = cv2.calcOpticalFlowFarneback(registered, after, None, 0.5, 3, 19, 3, 5, 1.2, 0)
    y, x = np.indices((h, w), dtype=np.float32)
    end_x, end_y = x + flow[..., 0], y + flow[..., 1]
    remapped = cv2.remap(reverse, end_x, end_y, cv2.INTER_LINEAR)
    magnitude = np.linalg.norm(flow, axis=2)
    reciprocal_error = np.linalg.norm(flow + remapped, axis=2)
    target_valid = cv2.remap(valid, end_x, end_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    intensity_delta = cv2.absdiff(after, registered)
    local_change = cv2.dilate(intensity_delta, np.ones((3, 3), np.uint8))
    threshold = max(2.05, 2.6 * scatter)
    active = ((valid != 0) & (target_valid != 0) & (magnitude > threshold)
              & (reciprocal_error < 1.25 + 0.19 * magnitude) & (local_change > 13)
              & ~_explained_motion(flow, transform, extra, x, y, threshold))
    mask = active.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        x1, y1, width, height = cv2.boundingRect(contour)
        if min(width, height) < 7 or width * height > 0.25 * w * h:
            continue
        x2, y2 = x1 + width, y1 + height
        support = active[y1:y2, x1:x2]
        if np.count_nonzero(support) < max(34, 0.18 * width * height):
            continue
        vectors = flow[y1:y2, x1:x2][support]
        directions = vectors / np.linalg.norm(vectors, axis=1)[:, None]
        if np.linalg.norm(directions.mean(axis=0)) < 0.56:
            continue
        regions.append((x1, y1, x2, y2))
    return regions


def _near(a: Box, b: Box) -> bool:
    """연속된 두 움직임 영역이 같은 위치에 남아 있는지 검사한다."""
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection >= 0.19 * (area_a + area_b - intersection)


class DenseMotionBaseline:
    """객체 검출과 별개로 밀집 광류를 이용해 영상의 이동 영역을 구한다."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._history: Deque[Tuple[float, np.ndarray]] = deque(maxlen=16)
        self._candidate_history: Deque[List[Box]] = deque(maxlen=2)

    def update(self, frame: np.ndarray, timestamp: float, *, evaluate: bool = True) -> List[Box]:
        """이동 영역을 반환하거나, 계산을 건너뛰고 영상만 저장한다.

        계산을 건너뛴 프레임에서는 이전 이동 후보의 확인 기록을 비운다.
        """
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim not in (2, 3)
                or (frame.ndim == 3 and frame.shape[2] not in (3, 4)) or not math.isfinite(timestamp)):
            self.reset()
            return []
        height, width = frame.shape[:2]
        if min(width, height) < 32:
            self.reset()
            return []
        scale = min(1.0, 384 / width)
        cols, rows = round(width * scale), round(height * scale)
        if min(cols, rows) < 32:
            self.reset()
            return []
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA) if scale < 1 else gray.copy()
        if self._history:
            previous_time, previous_gray = self._history[-1]
            if gray.shape != previous_gray.shape or not 0 < timestamp - previous_time <= 0.35:
                self.reset()
        reference = next((old for time, old in reversed(self._history) if timestamp - time >= 0.12), None)
        self._history.append((timestamp, gray))
        if not evaluate:
            self._candidate_history.clear()
            return []
        candidates = _motion_regions(reference, gray) if reference is not None else []
        confirmed = [box for box in candidates
                     if any(_near(box, prev) for recent in self._candidate_history for prev in recent)]
        self._candidate_history.append(candidates)
        return [(round(x1 * width / cols), round(y1 * height / rows),
                 round(x2 * width / cols), round(y2 * height / rows)) for x1, y1, x2, y2 in confirmed]
