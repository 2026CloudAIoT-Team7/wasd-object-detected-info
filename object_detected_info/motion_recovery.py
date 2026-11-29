"""검출이나 추적이 잠깐 끊겼을 때 영상에서 확인된 이동 후보를 이어 붙인다."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import CameraModel
from .dense_motion import DenseMotionBaseline
from .detector import Detection
from .multi_frame_motion import MultiFrameMotionClassifier, _flow
from .tracker import iou_matrix

WHEELED = {"bicycle", "motorcycle"}
MIN_SEED_CONFIDENCE = 0.18
MAX_OBSERVATION_GAP_S = 0.20
MAX_FRAME_GAP_S = 0.25
MAX_MOVING_HOLD_S = 0.22
MAX_TRACKS = 10
MIN_POINTS = 5
Box = Tuple[int, int, int, int]


@dataclass
class _Candidate:
    box: np.ndarray
    detection: Detection
    seeded: bool


@dataclass
class _Track:
    identifier: int
    box: np.ndarray
    detection: Detection
    observed_at: float
    points: np.ndarray
    velocity: np.ndarray
    moving_at: float = -math.inf
    observed: bool = True
    observations: int = 1
    anchor_confidence: Optional[float] = None
    dense_hits: int = 0
    dense_moving_at: float = -math.inf


def _center(box: np.ndarray) -> np.ndarray:
    return (box[:2] + box[2:]) * 0.5


def _bounded(box: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.clip(box, 0.0, np.array((width, height, width, height)))


def _has_area(box: np.ndarray) -> bool:
    return bool(np.all(box[2:] - box[:2] >= (8, 10)))


def _dense_agrees(box: np.ndarray, regions: Sequence[Box]) -> bool:
    """이미 연결된 물체에 들어맞는 이동 영역만 근거로 사용한다."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if min(width, height) <= 0:
        return False
    for left, top, right, bottom in regions:
        cx, cy = (left + right) * 0.5, (top + bottom) * 0.5
        if not (x1 + 0.10 * width <= cx <= x2 - 0.10 * width
                and y1 + 0.08 * height <= cy <= y2 - 0.10 * height):
            continue
        shared = max(0.0, min(right, x2) - max(left, x1)) * max(0.0, min(bottom, y2) - max(top, y1))
        if shared >= max(0.55 * (right - left) * (bottom - top), 0.25 * width * height):
            return True
    return False


def _foreground_points(gray: np.ndarray, box: np.ndarray) -> np.ndarray:
    """박스 안쪽의 특징점을 뽑아 주변 배경이 추적을 지배하는 일을 줄인다."""
    x1, y1, x2, y2 = np.rint(box).astype(int)
    padx = max(1, round((x2 - x1) * 0.12))
    pady = max(1, round((y2 - y1) * 0.08))
    left, top = x1 + padx, y1 + pady
    right, bottom = x2 - padx, y2 - pady
    if right - left < 5 or bottom - top < 5:
        return np.empty((0, 2), dtype=np.float32)
    points = cv2.goodFeaturesToTrack(gray[top:bottom, left:right], 40, 0.012, 3)
    if points is None:
        return np.empty((0, 2), dtype=np.float32)
    return points.reshape(-1, 2) + np.array((left, top), dtype=np.float32)


def _riding_pair(person: np.ndarray, wheel: np.ndarray) -> bool:
    """바퀴 바로 위의 좁은 사람 박스를 같은 후보에 포함할 수 있는지 검사한다."""
    pw, ph = person[2:] - person[:2]
    ww, wh = wheel[2:] - wheel[:2]
    if not 0.35 * ww <= pw <= 1.8 * ww or not 0.40 * wh <= ph <= 3.0 * wh:
        return False
    return bool(abs(_center(person)[0] - _center(wheel)[0]) <= 0.45 * max(pw, ww)
                and person[1] <= wheel[1] + 0.15 * wh and person[3] >= wheel[1] - 0.18 * wh
                and person[3] <= wheel[3] + 0.25 * wh)


def _candidates(
    detections: Sequence[Detection], states: Dict[int, str], scale: np.ndarray, width: int, height: int,
) -> List[_Candidate]:
    people: List[_Candidate] = []
    vehicles = []
    others = []
    for det in detections:
        if det.confidence < 0.10:
            continue
        name = det.class_name
        confirmed = det.track_id is not None and states.get(det.track_id) == "moving"
        box = _bounded(np.asarray(det.bbox, dtype=float) * scale, width, height)
        if not _has_area(box):
            continue
        if name == "person":
            people.append(_Candidate(box, det, confirmed))
        elif name in WHEELED:
            vehicles.append(_Candidate(box, det, confirmed or det.confidence >= MIN_SEED_CONFIDENCE))
        elif confirmed:
            others.append(_Candidate(box, det, True))
    for vehicle in vehicles:
        riders = [person for person in people if _riding_pair(person.box, vehicle.box)]
        if riders:
            rider = min(riders, key=lambda person: abs(_center(person.box)[0] - _center(vehicle.box)[0]))
            vehicle.box = np.r_[np.minimum(vehicle.box[:2], rider.box[:2]), np.maximum(vehicle.box[2:], rider.box[2:])]
    return sorted(vehicles + people + others, key=lambda item: item.detection.confidence, reverse=True)


def _predict_box(old_gray: np.ndarray, gray: np.ndarray, track: _Track) -> Optional[np.ndarray]:
    """정합된 물체 특징점의 이동과 크기 변화로 다음 박스를 구한다."""
    if len(track.points) < MIN_POINTS:
        return None
    after, good = _flow(old_gray, gray, track.points, track.points + track.velocity.astype(np.float32))
    if np.count_nonzero(good) < MIN_POINTS:
        return None
    before = track.points[good]
    matrix, inliers = cv2.estimateAffinePartial2D(before, after[good], method=cv2.RANSAC,
                                               ransacReprojThreshold=1.65, maxIters=160)
    if matrix is None or inliers is None or inliers.sum() < MIN_POINTS or inliers.mean() < 0.58:
        return None
    zoom = math.hypot(matrix[0, 0], matrix[1, 0])
    if not 0.78 <= zoom <= 1.29:
        return None
    x1, y1, x2, y2 = track.box
    points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    pixels = points @ matrix[:, :2].T + matrix[:, 2]
    box = _bounded(np.r_[pixels.min(axis=0), pixels.max(axis=0)], gray.shape[1], gray.shape[0])
    return box if _has_area(box) else None


def _association(
    tracks: Sequence[_Track], predictions: Sequence[Optional[np.ndarray]], candidates: Sequence[_Candidate],
) -> Dict[int, int]:
    """위치와 크기가 가까운 후보를 각각 한 번만 연결한다."""
    if not tracks or not candidates:
        return {}
    expected = np.stack([track.box if prediction is None else prediction
                         for track, prediction in zip(tracks, predictions)])
    overlap = iou_matrix(expected, np.stack([candidate.box for candidate in candidates]))
    ranked = []
    for row, track in enumerate(tracks):
        name = track.detection.class_name
        size = expected[row, 2:] - expected[row, :2]
        for col, candidate in enumerate(candidates):
            other = candidate.detection.class_name
            compatible = name == other or (name in WHEELED and other in WHEELED | {"person"})
            if not compatible:
                continue
            rider = name in WHEELED and other == "person"
            difference = np.abs(_center(expected[row]) - _center(candidate.box)) / np.maximum(size, 1.0)
            area_ratio = float(np.prod(candidate.box[2:] - candidate.box[:2]) / np.prod(size))
            if overlap[row, col] < (0.26 if rider else 0.18) or difference.max() > 0.64:
                continue
            if not 0.27 <= area_ratio <= 3.25:
                continue
            score = float(overlap[row, col] + 0.13 * candidate.detection.confidence - 0.12 * rider)
            ranked.append((score, row, col))
    assigned: Dict[int, int] = {}
    used = set()
    for _, row, col in sorted(ranked, reverse=True):
        if row not in assigned and col not in used:
            assigned[row] = col
            used.add(col)
    return assigned


class MotionRecovery:
    """약한 이륜차 검출과 이미 움직인 트랙을 이어서 움직임을 다시 확인한다."""

    def __init__(self) -> None:
        self._motion = MultiFrameMotionClassifier()
        self._dense_motion = DenseMotionBaseline()
        self.reset()

    def reset(self) -> None:
        """새 스트림을 시작한다."""
        self._motion.reset()
        self._dense_motion.reset()
        self._tracks: List[_Track] = []
        self._gray: Optional[np.ndarray] = None
        self._timestamp: Optional[float] = None
        self._size: Optional[Tuple[int, int]] = None
        self._next_id = 1

    def update(
        self, image: Any, timestamp: float, camera: CameraModel, detections: Sequence[Detection],
        states: Dict[int, str],
    ) -> List[Dict[str, Any]]:
        """실제로 이동이 확인된 추가 박스를 반환한다."""
        h, w = camera.image_height, camera.image_width
        if (not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.shape[:2] != (h, w) or min(h, w) < 8
                or image.dtype != np.uint8 or not math.isfinite(timestamp)):
            self.reset()
            return []
        if self._size != (h, w) or (self._timestamp is not None
                                    and not 0 < timestamp - self._timestamp <= MAX_FRAME_GAP_S):
            self.reset()
        self._size = (h, w)
        self._timestamp = timestamp
        cols = min(480, w)
        rows = max(1, round(h * cols / w))
        scale = np.array((cols / w, rows / h, cols / w, rows / h))
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if (rows, cols) != (h, w):
            gray = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        candidates = _candidates(detections, states, scale, cols, rows)
        # 오래 검출되지 않은 박스는 영상이 비슷하게 보여도 다시 연결하지 않는다.
        self._tracks = [track for track in self._tracks if timestamp - track.observed_at <= MAX_OBSERVATION_GAP_S]
        previous_gray = self._gray
        predictions = []
        if previous_gray is not None:
            predictions = [_predict_box(previous_gray, gray, track) for track in self._tracks]
        assigned = _association(self._tracks, predictions, candidates)
        seen = set(assigned.values())
        active = []
        for index, (track, prediction) in enumerate(zip(self._tracks, predictions)):
            candidate = candidates[assigned[index]] if index in assigned else None
            if candidate is None and prediction is None:
                continue
            previous = _center(track.box)
            if candidate is not None:
                self._observe(track, candidate, prediction, timestamp, states)
            elif prediction is not None:
                track.box = prediction
                track.observed = False
            track.velocity = 0.55 * track.velocity + 0.45 * (_center(track.box) - previous)
            track.points = _foreground_points(gray, track.box)
            active.append(track)
        for index, candidate in enumerate(candidates):
            if len(active) >= MAX_TRACKS:
                break
            if index in seen or not candidate.seeded or self._already_covered(candidate, active):
                continue
            points = _foreground_points(gray, candidate.box)
            active.append(_Track(self._next_id, candidate.box, candidate.detection, timestamp, points, np.zeros(2)))
            self._observe(active[-1], candidate, None, timestamp, states, new=True)
            self._next_id += 1
        self._tracks = active
        self._gray = gray.copy()
        return self._recover_motion(image, timestamp, camera, detections, states, scale)

    @staticmethod
    def _already_covered(candidate: _Candidate, tracks: Sequence[_Track]) -> bool:
        if not tracks:
            return False
        return bool(np.any(iou_matrix(candidate.box[None], np.stack([track.box for track in tracks])) > 0.45))

    @staticmethod
    def _observe(
        track: _Track, candidate: _Candidate, prediction: Optional[np.ndarray], timestamp: float,
        states: Dict[int, str], *, new: bool = False,
    ) -> None:
        detection = candidate.detection
        if track.detection.class_name in WHEELED and detection.class_name == "person" and prediction is not None:
            # 탑승자 박스가 차량 일부만 잡았으면 검증된 광류 위치와 바퀴 분류를 이어 쓴다.
            overlap = iou_matrix(candidate.box[None], prediction[None])[0, 0]
            track.box = 0.80 * prediction + 0.20 * candidate.box if overlap >= 0.55 else prediction
        else:
            track.box = candidate.box if prediction is None else 0.35 * prediction + 0.65 * candidate.box
        if track.detection.class_name not in WHEELED or detection.class_name in WHEELED:
            track.detection = detection
        track.observed_at = timestamp
        track.observed = True
        track.anchor_confidence = detection.confidence
        if not new:
            track.observations += 1
        if detection.track_id is not None and states.get(detection.track_id) == "moving":
            track.moving_at = timestamp

    def _recover_motion(
        self, image: np.ndarray, timestamp: float, camera: CameraModel, detections: Sequence[Detection],
        states: Dict[int, str], scale: np.ndarray,
    ) -> List[Dict[str, Any]]:
        # 별도의 ID로 광류로 이어진 후보를 검증한다. 원검출은 여기서 배경 마스크에만 사용한다.
        proxy = [Detection(d.bbox, d.confidence, d.class_id, d.class_name) for d in detections if d.confidence >= 0.25]
        for track in self._tracks:
            x1, y1, x2, y2 = map(float, track.box / scale)
            det = track.detection
            proxy.append(Detection((x1, y1, x2, y2), max(0.25, det.confidence), det.class_id,
                                   det.class_name, track.identifier))
        labels = self._motion.update(image, timestamp, camera, proxy)
        normal = [d.bbox for d in detections if d.track_id is not None and states.get(d.track_id) == "moving"]
        targets = []
        unresolved = set()
        for track in self._tracks:
            label = labels.get(track.identifier)
            if label == "moving" and track.observations >= 3:
                track.moving_at = timestamp
            elif label == "stationary":
                track.moving_at = -math.inf
                track.dense_moving_at = -math.inf
            box = track.box / scale
            if normal and np.any(iou_matrix(box[None], np.asarray(normal)) > 0.45):
                track.dense_hits = 0
                continue
            targets.append((track, box))
            if (track.observations >= 3 and label != "stationary"
                    and timestamp - track.moving_at > MAX_MOVING_HOLD_S):
                unresolved.add(track.identifier)
        regions = self._dense_motion.update(image, timestamp, evaluate=bool(unresolved))

        recovered = []
        for track, box in targets:
            if track.identifier in unresolved and _dense_agrees(box, regions):
                track.dense_hits += 1
                if track.dense_hits >= 2:
                    track.dense_moving_at = timestamp
            else:
                track.dense_hits = 0
            if timestamp - track.moving_at <= MAX_MOVING_HOLD_S:
                evidence = "optical"
            elif timestamp - track.dense_moving_at <= MAX_MOVING_HOLD_S:
                evidence = "dense"
            else:
                continue
            confidence = track.anchor_confidence if track.observed else None
            recovered.append({
                "bbox": [round(float(value), 1) for value in box],
                "track_id": None,
                "motion_state": "moving",
                "class_name": track.detection.class_name,
                "confidence": None if confidence is None else round(confidence, 4),
                "motion_recovery_id": track.identifier,
                "observed": track.observed,
                "motion_evidence": evidence,
            })
        return recovered
