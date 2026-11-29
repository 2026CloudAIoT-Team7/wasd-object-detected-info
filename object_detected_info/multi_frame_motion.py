"""물체 안의 여러 특징점 궤적과 배경 기하로 독립적인 움직임을 판정한다."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import CameraModel, get_class_prior
from .detector import Detection

SAMPLE_INTERVAL_S = 0.11
MAX_GAP_S = 0.65
GAIT_HISTORY_S = 0.85
MIN_BACKGROUND_POINTS = 20
MIN_OBJECT_POINTS = 4
MOVING_WINDOW_S = 0.46
MIN_MOVING_SPAN_S = 0.22
STRONG_MOVING_WINDOW_S = 0.36
MIN_STRONG_SPAN_S = 0.105
MIN_STOP_SPAN_S = 0.10
LABEL_HOLD_S = 0.24
MOVING_HOLD_S = 0.40
Box = Tuple[int, int, int, int]


@dataclass
class _ObjectPoints:
    box: Box
    points: np.ndarray
    class_name: str


@dataclass
class _Sample:
    timestamp: float
    gray: np.ndarray
    background: np.ndarray
    objects: Dict[int, _ObjectPoints]


@dataclass
class _Geometry:
    before: np.ndarray
    after: np.ndarray
    homography: Optional[np.ndarray]
    homography_error: float
    rotation_only: bool
    fundamental: Optional[np.ndarray]
    epipolar_error: float


@dataclass
class _GroundWarp:
    matrix: np.ndarray
    support: np.ndarray
    error: float


@dataclass(frozen=True)
class _PairVote:
    label: str
    strong: bool = False
    ground_direction: Optional[Tuple[float, float]] = None
    gait: bool = False


@dataclass
class _Confirmation:
    """서로 가까운 시점의 관측을 모아 상태 전환을 확인한다."""

    label: Optional[str] = None
    last_supported: float = -math.inf
    moving_votes: List[float] = field(default_factory=list)
    strong_votes: List[float] = field(default_factory=list)
    stationary_since: Optional[float] = None

    def visible(self, timestamp: float) -> Optional[str]:
        """마지막 증거가 오래된 상태는 보류한다."""
        hold = MOVING_HOLD_S if self.label == "moving" else LABEL_HOLD_S
        return self.label if timestamp - self.last_supported <= hold else None

    def observe(self, evidence: Optional[str], timestamp: float, *, strong: bool = False) -> None:
        """표본 하나를 반영한다. 추적 중이어도 증거가 끊기면 상태는 만료된다."""
        self.moving_votes = [t for t in self.moving_votes if timestamp - t <= MOVING_WINDOW_S]
        self.strong_votes = [t for t in self.strong_votes if timestamp - t <= STRONG_MOVING_WINDOW_S]
        previous = self.visible(timestamp)
        if evidence == "moving":
            self.stationary_since = None
            self.moving_votes.append(timestamp)
            if strong:
                self.strong_votes.append(timestamp)
            persistent = len(self.moving_votes) >= 3 and timestamp - self.moving_votes[0] >= MIN_MOVING_SPAN_S
            clear_motion = (strong and len(self.strong_votes) >= 2
                            and timestamp - self.strong_votes[0] >= MIN_STRONG_SPAN_S)
            if previous == "moving" or persistent or clear_motion:
                self.label = evidence
                self.last_supported = timestamp
        elif evidence == "stationary":
            self.moving_votes.clear()
            self.strong_votes.clear()
            if self.stationary_since is None:
                self.stationary_since = timestamp
            if previous != "moving" or timestamp - self.stationary_since >= MIN_STOP_SPAN_S:
                self.label = evidence
                self.last_supported = timestamp
        else:
            self.stationary_since = None


class MultiFrameMotionClassifier:
    """서로 다른 시차의 비교를 모으고, 독립적인 시점에서도 지속되는 움직임을 확정한다."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """프레임 및 트랙의 이동 상태 기록을 지운다."""
        self._samples: Deque[_Sample] = deque(maxlen=6)
        self._image_size: Optional[Tuple[int, int]] = None
        self._last_timestamp: Optional[float] = None
        self._instant_states: Dict[int, str] = {}
        self._confirmations: Dict[int, _Confirmation] = {}

    @property
    def instant_states(self) -> Dict[int, str]:
        """시간 필터를 적용하기 전의 최신 비교 결과를 반환한다."""
        return self._instant_states.copy()

    def _visible(self, timestamp: float) -> Dict[int, str]:
        states = {}
        for tid, confirmation in self._confirmations.items():
            label = confirmation.visible(timestamp)
            if label is not None:
                states[tid] = label
        return states

    def update(
        self, image: Optional[np.ndarray], timestamp: float, camera: CameraModel, detections: Sequence[Detection],
    ) -> Dict[int, str]:
        """검출과 같은 시각의 영상을 받아 확인된 상태만 돌려준다."""
        width, height = camera.image_width, camera.image_height
        if (not isinstance(image, np.ndarray) or image.ndim not in (2, 3)
                or image.shape[:2] != (height, width) or image.dtype != np.uint8
                or min(width, height) < 8 or not math.isfinite(timestamp)):
            self.reset()
            return {}
        if self._last_timestamp is not None and (self._image_size != (width, height)
                                                 or not 0 <= timestamp - self._last_timestamp <= MAX_GAP_S):
            self.reset()
        self._last_timestamp = timestamp
        self._image_size = (width, height)

        scale = min(1.0, 384 / width)
        cols, rows = round(width * scale), max(1, round(height * scale))
        if min(cols, rows) < 8:
            self.reset()
            return {}
        sx, sy = cols / width, rows / height
        present = {d.track_id for d in detections if d.track_id is not None}
        detected = [(d.track_id, _scale_box(d.bbox, sx, sy, cols, rows)) for d in detections if d.confidence >= 0.25]
        boxes = {tid: box for tid, box in detected if tid is not None and box[2] - box[0] >= 8
                 and box[3] - box[1] >= 8}
        classes = {d.track_id: d.class_name for d in detections if d.track_id is not None and d.track_id in boxes}

        # 잠깐 신뢰도가 낮은 검출이 이어져도 같은 ByteTrack ID가 있으면 기록을 보존한다.
        for sample in self._samples:
            for tid in sample.objects.keys() - present:
                del sample.objects[tid]
        self._instant_states = {tid: state for tid, state in self._instant_states.items() if tid in present}
        for tid in self._confirmations.keys() - present:
            del self._confirmations[tid]
        if self._samples and timestamp - self._samples[-1].timestamp < SAMPLE_INTERVAL_S:
            return self._visible(timestamp)

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if (cols, rows) != (width, height):
            gray = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        background_mask = np.full((rows, cols), 255, dtype=np.uint8)
        for _, (x1, y1, x2, y2) in detected:
            background_mask[max(0, y1 - 3):y2 + 3, max(0, x1 - 3):x2 + 3] = 0
        matches: Dict[int, List[_PairVote]] = {}
        history = list(self._samples)
        for sample in history[-3:]:
            if timestamp - sample.timestamp <= MAX_GAP_S:
                for tid, vote in _compare(sample, gray, background_mask, boxes, classes, camera, sx, sy).items():
                    matches.setdefault(tid, []).append(vote)
        if "person" in classes.values():
            for sample in history[-6:-3:2]:
                if timestamp - sample.timestamp <= GAIT_HISTORY_S:
                    for tid, vote in _compare(
                        sample, gray, background_mask, boxes, classes, camera, sx, sy, gait_only=True,
                    ).items():
                        matches.setdefault(tid, []).append(vote)
        summarized = {tid: _summarize(votes) for tid, votes in matches.items()}
        self._instant_states = {tid: state for tid, (state, _) in summarized.items() if state is not None}
        for tid in self._instant_states.keys() - self._confirmations.keys():
            self._confirmations[tid] = _Confirmation()
        for tid, confirmation in self._confirmations.items():
            state, strong = summarized.get(tid, (None, False))
            confirmation.observe(state, timestamp, strong=strong)
        points = {tid: _ObjectPoints(box, _object_points(gray, box, classes[tid] == "person"), classes[tid])
                  for tid, box in boxes.items()}
        background = _background_points(gray, background_mask)
        self._samples.append(_Sample(timestamp, gray.copy(), background, points))
        return self._visible(timestamp)


def _scale_box(box: Sequence[float], sx: float, sy: float, cols: int, rows: int) -> Box:
    """검출 영역을 작업 해상도의 유효 좌표로 바꾼다."""
    x1, y1, x2, y2 = map(float, box)
    return (min(cols, max(0, math.floor(x1 * sx))), min(rows, max(0, math.floor(y1 * sy))),
            min(cols, max(0, math.ceil(x2 * sx))), min(rows, max(0, math.ceil(y2 * sy))))


def _corners(gray: np.ndarray, count: int, spacing: int, mask: Optional[np.ndarray] = None) -> np.ndarray:
    corners = cv2.goodFeaturesToTrack(gray, count, 0.012, spacing, mask=mask)
    return np.empty((0, 2), dtype=np.float32) if corners is None else corners.reshape(-1, 2)


def _background_points(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """셀마다 특징점을 뽑아 배경의 한 부분에만 추적점이 몰리는 것을 막는다."""
    rows, cols = gray.shape
    points = []
    for row in range(4):
        y1, y2 = rows * row // 4, rows * (row + 1) // 4
        for col in range(4):
            x1, x2 = cols * col // 4, cols * (col + 1) // 4
            cell = _corners(gray[y1:y2, x1:x2], 24, 5, mask[y1:y2, x1:x2])
            points.append(cell + np.array((x1, y1), dtype=np.float32))
    return np.concatenate(points)


def _object_points(gray: np.ndarray, box: Box, pedestrian: bool = False) -> np.ndarray:
    """박스 가장자리에서 조금 안쪽인 특징점을 뽑는다. 화면 경계에 닿은 박스도 사용할 수 있다."""
    x1, y1, x2, y2 = box
    pad_x, pad_y = max(1, round((x2 - x1) * 0.12)), max(1, round((y2 - y1) * 0.12))
    if pedestrian:
        rows = (y1 + pad_y, round(y1 + (y2 - y1) * 0.62), y2 - 1)
        pad_x = max(1, round((x2 - x1) * 0.08))
        return np.concatenate([
            _corners(gray[top:bottom, x1 + pad_x:x2 - pad_x], 16, 3)
            + np.array((x1 + pad_x, top), dtype=np.float32)
            for top, bottom in zip(rows, rows[1:])
        ])
    x1, y1, x2, y2 = x1 + pad_x, y1 + pad_y, x2 - pad_x, y2 - pad_y
    return _corners(gray[y1:y2, x1:x2], 26, 3) + np.array((x1, y1), dtype=np.float32)


def _flow(
    before: np.ndarray, after: np.ndarray, points: np.ndarray, guess: np.ndarray, window: int = 17,
) -> Tuple[np.ndarray, np.ndarray]:
    """왕복 Lucas–Kanade 광류가 일치한 점만 남긴다."""
    source = points.reshape(-1, 1, 2)
    flags = cv2.OPTFLOW_USE_INITIAL_FLOW
    end, forward, _ = cv2.calcOpticalFlowPyrLK(before, after, source, guess.reshape(-1, 1, 2),
                                              winSize=(window, window), maxLevel=3, flags=flags)
    result = np.zeros_like(points)
    good = np.zeros(len(points), dtype=bool)
    if end is None or forward is None:
        return result, good
    result = end.reshape(-1, 2)
    x, y = result.T
    height, width = after.shape
    inside = (forward.ravel() == 1) & (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1)
    if inside.any():
        start, backward, _ = cv2.calcOpticalFlowPyrLK(after, before, end[inside], source[inside],
                                                    winSize=(window, window), maxLevel=3, flags=flags)
        if start is not None and backward is not None:
            good[inside] = (backward.ravel() == 1) & (np.linalg.norm(start.reshape(-1, 2) - points[inside], axis=1) < 1)
    return result, good


def _wide_support(points: np.ndarray, width: int, height: int) -> bool:
    """RANSAC이 작은 영역 하나만 설명하는 모델을 배제한다."""
    return len(points) >= MIN_BACKGROUND_POINTS and cv2.contourArea(cv2.convexHull(points)) >= width * height * 0.08


def _sampson(before: np.ndarray, after: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """두 특징점이 에피폴라 제약을 벗어나는 정도를 픽셀 단위로 근사한다."""
    a = np.column_stack((before, np.ones(len(before))))
    b = np.column_stack((after, np.ones(len(after))))
    line_b, line_a = a @ matrix.T, b @ matrix
    divisor = np.sqrt(np.square(line_b[:, :2]).sum(axis=1) + np.square(line_a[:, :2]).sum(axis=1))
    return np.abs((line_b * b).sum(axis=1)) / np.maximum(divisor, 1e-12)


def _geometry(
    before: np.ndarray, after: np.ndarray, width: int, height: int, intrinsic: np.ndarray,
) -> Optional[_Geometry]:
    """배경의 평면/회전 모델과 깊이 차를 허용하는 에피폴라 모델을 추정한다."""
    if not _wide_support(before, width, height):
        return None
    threshold = max(1.1, width * 0.0032)
    homography: Optional[np.ndarray]
    homography, mask = cv2.findHomography(before, after, cv2.RANSAC, threshold, maxIters=900)
    h_support = np.zeros(len(before), dtype=bool) if mask is None else mask.ravel() != 0
    h_ratio = float(h_support.mean())
    h_error = 0.0
    rotation_only = False
    if (homography is not None and np.isfinite(homography).all() and h_ratio >= 0.28
            and _wide_support(before[h_support], width, height)):
        projected = cv2.perspectiveTransform(before[h_support, None], homography).reshape(-1, 2)
        h_error = float(np.quantile(np.linalg.norm(projected - after[h_support], axis=1), 0.8))
        if h_ratio >= 0.9:
            normalized = np.linalg.solve(intrinsic, homography @ intrinsic)
            singular = np.linalg.svd(normalized, compute_uv=False)
            rotation_only = bool(singular[0] <= 1.008 * singular[-1])
    else:
        homography = None

    fundamental = None
    f_error = 0.0
    if h_ratio < 0.86:
        f, mask = cv2.findFundamentalMat(before, after, cv2.FM_RANSAC, threshold, 0.995, 1000)
        if f is not None and f.shape == (3, 3) and mask is not None and np.isfinite(f).all():
            error = _sampson(before, after, f)
            support = (mask.ravel() != 0) & (error <= threshold)
            if (support.mean() >= 0.60 and _wide_support(before[support], width, height)
                    and np.count_nonzero(support & ~h_support) >= 8):
                fundamental = f
                f_error = float(np.quantile(error[support], 0.8))
    if homography is None and fundamental is None:
        return None
    return _Geometry(before, after, homography, h_error, rotation_only, fundamental, f_error)


def _local_static(before: np.ndarray, after: np.ndarray, geometry: _Geometry, width: int) -> bool:
    """물체 주변의 배경점이 충분할 때 국소 변환과의 일치 여부를 확인한다."""
    center = np.median(before, axis=0)
    distance = np.linalg.norm(geometry.before - center, axis=1)
    neighbors = np.argsort(distance)[:44]
    neighbors = neighbors[distance[neighbors] <= width * 0.19]
    if len(neighbors) < 14:
        return False
    src, dst = geometry.before[neighbors], geometry.after[neighbors]
    affine, inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.15, maxIters=200)
    if affine is None or inliers is None:
        return False
    support = inliers.ravel() != 0
    if support.sum() < 12 or support.mean() < 0.55:
        return False
    hull = cv2.convexHull(src[support])
    if cv2.contourArea(hull) < 130 or cv2.pointPolygonTest(hull, tuple(map(float, center)), True) < -8:
        return False
    residual = np.linalg.norm(before @ affine[:, :2].T + affine[:, 2] - after, axis=1)
    return float(np.mean(residual <= 1.45)) >= 0.70


def _pair_state(before: np.ndarray, after: np.ndarray, geometry: _Geometry, width: int) -> Optional[_PairVote]:
    """물체 안 점들의 기하 불일치 또는 배경 변환 일치를 집계한다."""
    if len(before) < MIN_OBJECT_POINTS:
        return None
    if np.min(np.linalg.norm(geometry.before - np.median(before, axis=0), axis=1)) > 0.24 * width:
        return None

    errors = None
    if geometry.homography is not None:
        warped = cv2.perspectiveTransform(before[:, None], geometry.homography).reshape(-1, 2)
        errors = np.linalg.norm(warped - after, axis=1)
    if geometry.fundamental is not None:
        residual = _sampson(before, after, geometry.fundamental)
        moving_threshold = max(1.4, 3 * geometry.epipolar_error)
        if np.mean(residual > moving_threshold) >= 0.65:
            strong = (len(before) >= 8 and np.mean(residual > max(2.0, 4 * geometry.epipolar_error)) >= 0.70
                      and (errors is None or np.mean(errors > 3.0) >= 0.70))
            return _PairVote("moving", bool(strong))
        # 에피폴라 선에 맞는다는 사실만으로 정지라고 판정할 수 없다.
        if np.mean(residual <= max(0.9, 2 * geometry.epipolar_error)) < 0.70:
            return None
    if errors is not None:
        if np.mean(errors <= max(1.25, 2.2 * geometry.homography_error)) >= 0.70:
            return _PairVote("stationary")
        if geometry.rotation_only and np.mean(errors > max(2.6, 3.2 * geometry.homography_error)) >= 0.70:
            strong = len(before) >= 8 and np.mean(errors > max(3.5, 4 * geometry.homography_error)) >= 0.75
            return _PairVote("moving", bool(strong))
    return _PairVote("stationary") if _local_static(before, after, geometry, width) else None


def _ground_warp(
    before: np.ndarray, after: np.ndarray, width: int, height: int, intrinsic: np.ndarray, pitch_deg: float,
) -> Optional[_GroundWarp]:
    """하단에서 카메라 기준 지면 법선과 맞는 평면을 찾는다."""
    pitch = math.radians(pitch_deg)
    ground_line = intrinsic[1, 2] - intrinsic[1, 1] * math.tan(pitch) + 0.035 * height
    lower = (before[:, 1] > ground_line) & (after[:, 1] > ground_line)
    source, target = before[lower], after[lower]
    normal = np.array([0.0, math.cos(pitch), math.sin(pitch)])
    for _ in range(2):
        if len(source) < 16:
            return None
        matrix, flags = cv2.findHomography(source, target, cv2.RANSAC, max(1.1, width * 0.003), maxIters=400)
        if matrix is None or flags is None or not np.isfinite(matrix).all():
            return None
        inliers = flags.ravel() != 0
        if inliers.sum() < 15 or inliers.mean() < 0.46:
            return None
        src = source[inliers]
        hull = cv2.convexHull(src)
        _, _, _, normals = cv2.decomposeHomographyMat(matrix, intrinsic)
        if cv2.contourArea(hull) >= width * height * 0.035 and any(
            abs(float(n.ravel() @ normal)) >= 0.85 for n in normals
        ):
            forecast = cv2.perspectiveTransform(src[:, None], matrix).reshape(-1, 2)
            error = float(np.quantile(np.linalg.norm(forecast - target[inliers], axis=1), 0.75))
            return _GroundWarp(matrix, hull, error)
        source, target = source[~inliers], target[~inliers]
    return None


def _ground_motion(
    before: np.ndarray, after: np.ndarray, old_box: Box, box: Box, ground: _GroundWarp, width: int, height: int,
) -> Optional[Tuple[float, float]]:
    """박스 접지점과 물체 내부 광류가 지면 예측에서 같은 방향으로 벗어나는지 확인한다."""
    if len(before) < MIN_OBJECT_POINTS or any(
        x1 <= 1 or x2 >= width - 1 or y2 >= height - 1 for x1, _, x2, y2 in (old_box, box)
    ):
        return None
    foot = ((old_box[0] + old_box[2]) * 0.5, float(old_box[3]))
    observed = np.array(((box[0] + box[2]) * 0.5, box[3]))
    if cv2.pointPolygonTest(ground.support, foot, True) < -0.065 * height:
        return None
    affine, flags = cv2.estimateAffinePartial2D(before, after, method=cv2.RANSAC,
                                               ransacReprojThreshold=1.6, maxIters=150)
    if affine is None or flags is None or int(flags.sum()) < 4 or np.mean(flags) < 0.60:
        return None
    aligned = affine @ np.array((*foot, 1.0))
    object_height = box[3] - box[1]
    if np.linalg.norm(aligned - observed) > max(3.5, 0.10 * object_height):
        return None
    predicted = cv2.perspectiveTransform(np.array([[foot]], dtype=np.float32), ground.matrix).reshape(2)
    bbox_delta, flow_delta = observed - predicted, aligned - predicted
    bbox_norm, flow_norm = np.linalg.norm(bbox_delta), np.linalg.norm(flow_delta)
    threshold = max(1.8, 3.1 * ground.error, 0.017 * object_height)
    if min(bbox_norm, flow_norm) < threshold or bbox_delta @ flow_delta < 0.72 * bbox_norm * flow_norm:
        return None
    direction = flow_delta / flow_norm
    return float(direction[0]), float(direction[1])


def _leg_motion(before: np.ndarray, after: np.ndarray, old_box: Box) -> bool:
    """보행자의 몸통 궤적으로 보정한 뒤에도 다리 특징점에 상대 움직임이 있는지 본다."""
    height = old_box[3] - old_box[1]
    torso = before[:, 1] < old_box[1] + 0.62 * height
    legs = before[:, 1] >= old_box[1] + 0.65 * height
    if np.count_nonzero(torso) < 4 or np.count_nonzero(legs) < 3:
        return False
    matrix, flags = cv2.estimateAffinePartial2D(before[torso], after[torso], method=cv2.RANSAC,
                                               ransacReprojThreshold=0.9, maxIters=120)
    if matrix is None or flags is None or int(flags.sum()) < 4 or np.mean(flags) < 0.65:
        return False
    errors = np.linalg.norm(before[legs] @ matrix[:, :2].T + matrix[:, 2] - after[legs], axis=1)
    moving = errors > max(1.6, 0.025 * height)
    return bool(np.count_nonzero(moving) >= 2 and np.mean(moving) >= 0.5)


def _summarize(votes: Sequence[_PairVote]) -> Tuple[Optional[str], bool]:
    direct = [vote for vote in votes if vote.label == "moving" and vote.ground_direction is None and not vote.gait]
    ground = [vote.ground_direction for vote in votes if vote.ground_direction is not None]
    gait = sum(vote.gait for vote in votes)
    stationary = sum(vote.label == "stationary" for vote in votes)
    strong = any(vote.strong for vote in direct)
    if len(direct) >= 2 and (strong or not stationary):
        return "moving", strong
    for index, (x, y) in enumerate(ground):
        if any(x * ox + y * oy >= 0.78 for ox, oy in ground[index + 1:]):
            return "moving", True
    if strong and ground and stationary <= 1:
        return "moving", True
    if gait >= 2 or (gait and (strong or ground) and stationary <= 1):
        return "moving", True
    if gait or (strong and stationary <= 1):
        return "moving", False
    if stationary >= 2 and not direct and not ground and not gait:
        return "stationary", False
    return None, False


def _compare(
    sample: _Sample, gray: np.ndarray, mask: np.ndarray, boxes: Dict[int, Box], classes: Dict[int, str],
    camera: CameraModel, sx: float, sy: float, *, gait_only: bool = False,
) -> Dict[int, _PairVote]:
    """과거 표본 하나의 배경과 물체점 궤적을 현재 프레임과 비교한다."""
    objects = {tid: item for tid, item in sample.objects.items()
               if tid in boxes and len(item.points) >= MIN_OBJECT_POINTS
               and (not gait_only or item.class_name == classes[tid] == "person")}
    background_points = sample.background[:0] if gait_only else sample.background
    offset = len(background_points)
    if not objects:
        return {}
    before = np.concatenate([background_points, *(item.points for item in objects.values())])
    # 박스 이동은 광류 탐색의 초기값으로만 사용한다. 분류에는 왕복 검증을 통과한 특징점 이동이 들어간다.
    searches = [background_points]
    for tid, item in objects.items():
        x1, y1, x2, y2 = boxes[tid]
        ox1, oy1, ox2, oy2 = item.box
        old_center = np.array(((ox1 + ox2) / 2, (oy1 + oy2) / 2), dtype=np.float32)
        center = np.array(((x1 + x2) / 2, (y1 + y2) / 2), dtype=np.float32)
        scale = float(np.clip((y2 - y1) / (oy2 - oy1), 0.75, 1.35)) if gait_only else 1.0
        searches.append((item.points - old_center) * scale + center)
    after, good = _flow(sample.gray, gray, before, np.concatenate(searches), window=13 if gait_only else 17)
    background = np.flatnonzero(good[:offset])
    x, y = after[background].astype(int).T
    background = background[mask[y, x] != 0]
    assert camera.fx is not None and camera.fy is not None and camera.cx is not None and camera.cy is not None
    intrinsic = np.array([[camera.fx * sx, 0, camera.cx * sx], [0, camera.fy * sy, camera.cy * sy], [0, 0, 1]])
    height, width = gray.shape
    static_before, static_after = before[background], after[background]
    geometry = None if gait_only else _geometry(static_before, static_after, width, height, intrinsic)
    ground = (None if gait_only else
              _ground_warp(static_before, static_after, width, height, intrinsic, camera.pitch_deg))
    states = {}
    for tid, item in objects.items():
        end = offset + len(item.points)
        p0, p1 = before[offset:end][good[offset:end]], after[offset:end][good[offset:end]]
        offset = end
        x1, y1, x2, y2 = boxes[tid]
        x, y = p1.T
        inside = (x >= x1) & (x < x2) & (y >= y1) & (y < y2)
        p0, p1 = p0[inside], p1[inside]
        vote = _pair_state(p0, p1, geometry, width) if geometry is not None else None
        if (ground is not None and (vote is None or vote.label == "stationary")
                and get_class_prior(item.class_name).grounded and get_class_prior(classes[tid]).grounded):
            direction = _ground_motion(p0, p1, item.box, boxes[tid], ground, width, height)
            if direction is not None:
                vote = _PairVote("moving", ground_direction=direction)
        if ((vote is None or vote.label == "stationary") and item.class_name == classes[tid] == "person"
                and _leg_motion(p0, p1, item.box)):
            vote = _PairVote("moving", gait=True)
        if vote is not None:
            states[tid] = vote
    return states
