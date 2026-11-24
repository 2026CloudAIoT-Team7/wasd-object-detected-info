"""
tracker.py — ByteTrack 방식 다중 물체 추적기 (numpy 만 사용, scipy 는 있으면 사용).

왜 직접 구현했나
    Ultralytics 의 model.track() 은 PyTorch 가 필요해서 안드로이드에 올릴 수 없고,
    추적 결과에는 ID 가 붙은 박스만 남으며 좌표도 칼만 필터로 보정된 값이다.
    이 모듈은 '검출 결과는 원본 그대로 두고, 각 검출에 track_id 만 붙이는' 방식으로 동작한다.

ByteTrack 의 동작 (원 논문 구현과 같은 순서)
    0. 검출을 신뢰도로 나눈다: 고신뢰(≥ track_high_thresh), 저신뢰(track_low_thresh 이상 그 미만).
    1. 1차 연결: 추적 중·잃어버린 트랙의 칼만 예측 위치 ↔ 고신뢰 검출 (IoU 기반 헝가리안 매칭)
    2. 2차 연결: 1차에서 남은 추적 중 트랙 ↔ 저신뢰 검출
       → 가려지거나 흐려져 신뢰도가 떨어진 물체도 끊기지 않는다.
       여기서도 남은 트랙은 '잃어버림(lost)' 상태가 된다.
    3. 지난 프레임에 새로 생긴 '후보' 트랙 ↔ 남은 고신뢰 검출.
       연결되면 확정(ID 부여), 안 되면 삭제 → 한 번 반짝한 오검출은 ID 를 받지 못한다.
    4. 그래도 남은 고신뢰 검출 중 new_track_thresh 이상은 새 후보 트랙이 된다.
       단, 스트림의 첫 프레임에서는 바로 확정한다.
    5. 대기 기간(track_buffer)을 넘긴 잃어버린 트랙은 삭제한다.

결과적으로 새 물체는 '두 번째로 연속 검출된 프레임'부터 track_id 를 받는다 (첫 프레임 제외).
ID 는 확정될 때 1, 2, 3 … 순서로 부여하므로 오검출 후보 때문에 번호가 건너뛰지 않는다.
"""
from __future__ import annotations

import itertools
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .config import TrackerConfig

# (이전 프레임 화면의 점) → (카메라 회전만으로 옮겨질 현재 프레임 화면의 점). pipeline 이 만들어 넘긴다.
CameraWarp = Callable[[float, float], Tuple[float, float]]

try:  # scipy 가 있으면 최적 할당(헝가리안), 없으면 탐욕 할당으로 대체
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:  # pragma: no cover - 환경에 따라 없음
    _scipy_lsa = None


# ---------------------------------------------------------------------------
# bbox 형식 변환 / IoU / 할당
# ---------------------------------------------------------------------------
def xyxy_to_xyah(box: Sequence[float]) -> np.ndarray:
    """[x1, y1, x2, y2] → [cx, cy, a, h] (중심, 종횡비 a = w/h, 높이).

    칼만 필터 상태를 이 형식으로 두는 이유: 물체가 다가오면 크기는 크게 변해도
    종횡비는 거의 일정해서 등속 모델이 잘 맞는다.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w / h if h > 0 else 0.0, h], dtype=float)


def xyah_to_xyxy(state: Sequence[float]) -> np.ndarray:
    """[cx, cy, a, h, ...] → [x1, y1, x2, y2] (상태 벡터의 앞 4개만 사용)."""
    cx, cy, a, h = (float(v) for v in state[:4])
    w = a * h
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=float)


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """두 bbox 집합 사이의 IoU(겹친 넓이 / 합친 넓이) 행렬을 구한다.

    Args:
        boxes_a: (M, 4) xyxy
        boxes_b: (N, 4) xyxy

    Returns:
        (M, N) 행렬. 어느 한쪽이 비어 있으면 빈 행렬.
    """
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(bottom_right - top_left, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def linear_assignment(cost: np.ndarray, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """비용 행렬로 트랙(행)과 검출(열)을 1:1 로 짝짓는다.

    scipy 가 있으면 헝가리안 알고리즘(전체 비용 최소)을 쓰고, 비용이 thresh 를 넘는 짝은 버린다.
    scipy 가 없으면 비용이 작은 짝부터 차례로 고르는 탐욕 방식으로 대체한다
    (트랙 수가 적은 보행 환경에서는 결과가 거의 같다).

    Args:
        cost: (행 수, 열 수) 비용 행렬. 여기서는 1 − IoU (작을수록 잘 겹침).
        thresh: 허용하는 최대 비용.

    Returns:
        (짝 목록 [(행, 열)], 짝이 없는 행 목록, 짝이 없는 열 목록). 목록은 오름차순.
    """
    cost = np.asarray(cost, dtype=float)
    rows, cols = cost.shape if cost.ndim == 2 else (0, 0)
    if cost.size == 0:
        return [], list(range(rows)), list(range(cols))
    if _scipy_lsa is not None:
        r_idx, c_idx = _scipy_lsa(cost)
        pairs = [(int(r), int(c)) for r, c in zip(r_idx, c_idx) if cost[r, c] <= thresh]
    else:
        pairs, used_r, used_c = [], set(), set()
        for flat in np.argsort(cost, axis=None, kind="stable"):
            r, c = divmod(int(flat), cols)
            if cost[r, c] > thresh:
                break
            if r in used_r or c in used_c:
                continue
            pairs.append((r, c))
            used_r.add(r)
            used_c.add(c)
    matched_r = {r for r, _ in pairs}
    matched_c = {c for _, c in pairs}
    return (sorted(pairs),
            [r for r in range(rows) if r not in matched_r],
            [c for c in range(cols) if c not in matched_c])


# ---------------------------------------------------------------------------
# 칼만 필터
# ---------------------------------------------------------------------------
class KalmanFilterXYAH:
    """등속 칼만 필터 (DeepSORT·ByteTrack 과 같은 설정).

    상태 x = [cx, cy, a, h, vcx, vcy, va, vh] — 속도는 '프레임당' 변화량이다.
    잡음 크기는 bbox 높이 h 에 비례시켜, 가까워서 큰 물체는 더 크게 흔들리는 것을 허용한다.
    """

    def __init__(self) -> None:
        """상태전이 F(위치 += 속도), 관측 H(위치 4개만 관측), 잡음 비율을 정한다."""
        ndim = 4
        self._F = np.eye(2 * ndim)
        self._F[:ndim, ndim:] = np.eye(ndim)
        self._H = np.eye(ndim, 2 * ndim)
        self._w_pos = 1.0 / 20.0
        self._w_vel = 1.0 / 160.0

    def initiate(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """첫 관측 z = [cx, cy, a, h] 로 상태와 공분산을 만든다 (속도 0, 속도 불확실도 크게)."""
        h = max(float(z[3]), 1.0)
        wp, wv = self._w_pos, self._w_vel
        std = [2 * wp * h, 2 * wp * h, 1e-2, 2 * wp * h, 10 * wv * h, 10 * wv * h, 1e-5, 10 * wv * h]
        return np.r_[np.asarray(z, dtype=float), np.zeros(4)], np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """한 프레임 뒤를 예측한다: x' = F x, P' = F P Fᵀ + Q."""
        h = max(float(mean[3]), 1.0)
        wp, wv = self._w_pos, self._w_vel
        q = np.diag(np.square([wp * h, wp * h, 1e-2, wp * h, wv * h, wv * h, 1e-5, wv * h]))
        return self._F @ mean, self._F @ cov @ self._F.T + q

    def project(self, mean: np.ndarray, cov: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """상태를 관측 공간으로 옮긴다: z = H x, S = H P Hᵀ + R (R: 측정 잡음)."""
        h = max(float(mean[3]), 1.0)
        wp = self._w_pos
        r = np.diag(np.square([wp * h, wp * h, 1e-1, wp * h]))
        return self._H @ mean, self._H @ cov @ self._H.T + r

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """새 관측 z 로 상태를 보정한다.

        칼만 이득 K = P Hᵀ S⁻¹ 을 역행렬 없이 선형방정식으로 풀고,
        x ← x + K (z − Hx),  P ← P − K S Kᵀ 로 갱신한다.
        """
        proj_mean, s = self.project(mean, cov)
        gain = np.linalg.solve(s, self._H @ cov).T
        new_mean = mean + gain @ (np.asarray(z, dtype=float) - proj_mean)
        new_cov = cov - gain @ s @ gain.T
        return new_mean, new_cov


# ---------------------------------------------------------------------------
# 트랙
# ---------------------------------------------------------------------------
class TrackState:
    """트랙 상태 상수."""

    NEW = 0       # 막 만들어짐 (아직 칼만 상태 없음)
    TRACKED = 1   # 이번/최근 프레임에 연결됨
    LOST = 2      # 연결이 끊겨 기다리는 중 (track_buffer 동안 다시 연결 가능)
    REMOVED = 3   # 삭제됨


class Track:
    """추적기 내부의 트랙 하나 (검출 하나로부터 만들어짐).

    Attributes:
        uid: 내부 고유 번호 (목록 관리용, 후보 상태에서도 존재).
        track_id: 외부에 내보내는 ID. 트랙이 '확정'될 때 부여되며 그 전에는 None.
        state: TrackState 값.
        is_activated: 확정 여부. 후보 트랙은 False.
        score, class_id: 마지막으로 연결된 검출의 신뢰도·클래스.
        det_index: 이번 프레임에 연결된 검출의 인덱스 (없으면 None).
        mean, cov: 칼만 상태와 공분산.
        start_frame, frame_id: 시작 프레임 번호, 마지막으로 연결된 프레임 번호.
        tracklet_len: 연속으로 연결된 횟수.
    """

    _uid_counter = itertools.count(1)

    def __init__(self, xyxy: Sequence[float], score: float, class_id: int, det_index: int) -> None:
        """검출 하나로 트랙 객체를 만든다 (아직 추적 상태는 아님)."""
        self.uid = next(Track._uid_counter)
        self.track_id: Optional[int] = None
        self.state = TrackState.NEW
        self.is_activated = False
        self.score = float(score)
        self.class_id = int(class_id)
        self.det_index: Optional[int] = det_index
        self._xyah = xyxy_to_xyah(xyxy)
        self.mean: Optional[np.ndarray] = None
        self.cov: Optional[np.ndarray] = None
        self.start_frame = 0
        self.frame_id = 0
        self.tracklet_len = 0

    @property
    def xyxy(self) -> np.ndarray:
        """현재 추정 위치 [x1, y1, x2, y2]. 칼만 상태가 없으면 검출 위치 그대로."""
        return xyah_to_xyxy(self._xyah if self.mean is None else self.mean)

    def predict(self, kf: KalmanFilterXYAH) -> None:
        """칼만 필터로 다음 프레임 위치를 예측한다.

        잃어버린 트랙은 높이 변화 속도(vh)를 0 으로 둔다.
        관측 없이 크기가 계속 커지거나 줄어드는 것을 막기 위한 ByteTrack 의 처리다.
        """
        mean = self.mean.copy()
        if self.state != TrackState.TRACKED:
            mean[7] = 0.0
        self.mean, self.cov = kf.predict(mean, self.cov)

    def move(self, warp: CameraWarp) -> None:
        """예측한 박스 중심을 카메라 회전만큼 옮긴다 (이번 프레임에 물체가 보일 위치에 맞춘다).

        흔들리는 카메라에서는 정지한 물체도 화면에서 크게 움직인다. 칼만 예측 위치에 그만큼을 더해 주면
        검출과 트랙을 겹치는 영역(IoU)으로 연결할 때 흔들림 때문에 끊기는 일이 줄어든다
        (BoT-SORT 의 전역 움직임 보정과 같은 생각).
        """
        if self.mean is None:
            return
        self.mean = self.mean.copy()
        self.mean[0], self.mean[1] = warp(float(self.mean[0]), float(self.mean[1]))

    def activate(self, kf: KalmanFilterXYAH, frame_id: int) -> None:
        """새 후보 트랙으로 시작한다. 스트림 첫 프레임이면 바로 확정한다."""
        self.mean, self.cov = kf.initiate(self._xyah)
        self.state = TrackState.TRACKED
        self.tracklet_len = 0
        self.is_activated = frame_id == 1
        self.frame_id = self.start_frame = frame_id

    def _take_detection(self, det: Track) -> None:
        """연결된 검출의 신뢰도·클래스·인덱스를 가져온다."""
        self.score, self.class_id, self.det_index = det.score, det.class_id, det.det_index

    def update(self, kf: KalmanFilterXYAH, det: Track, frame_id: int) -> None:
        """추적 중인 트랙(또는 후보)을 이번 검출로 갱신한다. 후보였다면 이때 확정된다."""
        self.mean, self.cov = kf.update(self.mean, self.cov, det._xyah)
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.state = TrackState.TRACKED
        self.is_activated = True
        self._take_detection(det)

    def re_activate(self, kf: KalmanFilterXYAH, det: Track, frame_id: int) -> None:
        """잃어버렸던 트랙이 다시 검출과 연결되었을 때 같은 ID 로 되살린다."""
        self.mean, self.cov = kf.update(self.mean, self.cov, det._xyah)
        self.frame_id = frame_id
        self.tracklet_len = 0
        self.state = TrackState.TRACKED
        self.is_activated = True
        self._take_detection(det)

    def mark_lost(self) -> None:
        """연결이 끊긴 상태로 바꾼다 (대기 기간 동안 다시 연결될 수 있음)."""
        self.state = TrackState.LOST

    def mark_removed(self) -> None:
        """삭제 상태로 바꾼다."""
        self.state = TrackState.REMOVED


def _joint(a: List[Track], b: List[Track]) -> List[Track]:
    """두 트랙 목록의 합집합 (순서 유지, 중복 제거)."""
    seen = {t.uid for t in a}
    return a + [t for t in b if t.uid not in seen]


def _sub(a: List[Track], b: List[Track]) -> List[Track]:
    """a 에서 b 에 있는 트랙을 뺀 목록."""
    drop = {t.uid for t in b}
    return [t for t in a if t.uid not in drop]


# ---------------------------------------------------------------------------
# 추적기
# ---------------------------------------------------------------------------
class ByteTracker:
    """ByteTrack 방식 추적기. 프레임마다 update() 를 한 번 호출한다."""

    def __init__(self, config: Optional[TrackerConfig] = None) -> None:
        """설정을 받아 빈 상태로 시작한다.

        Args:
            config: TrackerConfig. None 이면 기본값.
        """
        self.cfg = config or TrackerConfig()
        self.kf = KalmanFilterXYAH()
        self.max_time_lost = max(1, round(float(self.cfg.frame_rate) / 30.0 * self.cfg.track_buffer))
        self.reset()

    def reset(self) -> None:
        """모든 트랙과 프레임 번호, ID 번호를 초기화한다 (새 영상 스트림을 시작할 때)."""
        self.frame_id = 0
        self.tracked: List[Track] = []   # 추적 중 (확정 + 후보)
        self.lost: List[Track] = []      # 잃어버려 기다리는 중
        self._id_counter = itertools.count(1)

    @property
    def active_tracks(self) -> List[Track]:
        """지금 확정 상태로 추적 중인 트랙들 (디버깅·시각화용)."""
        return [t for t in self.tracked if t.is_activated]

    def _iou_cost(self, tracks: List[Track], dets: List[Track], fuse: bool) -> np.ndarray:
        """트랙 예측 위치와 검출 사이의 연결 비용 행렬 (1 − IoU).

        fuse=True 면 IoU 에 검출 신뢰도를 곱한 값을 유사도로 쓴다.
        겹침이 비슷하면 신뢰도가 높은 검출이 우선 연결된다.
        """
        if not tracks or not dets:
            return np.zeros((len(tracks), len(dets)))
        iou = iou_matrix(np.array([t.xyxy for t in tracks]), np.array([d.xyxy for d in dets]))
        if fuse:
            iou = iou * np.array([d.score for d in dets])[None, :]
        return 1.0 - iou

    def _remove_duplicates(self, tracked: List[Track], lost: List[Track]) -> Tuple[List[Track], List[Track]]:
        """추적 중 트랙과 잃어버린 트랙이 거의 같은 위치면 짧게 이어진 쪽을 지운다.

        같은 물체가 두 트랙으로 갈라지는 것을 막는 ByteTrack 의 정리 단계다.
        """
        if not tracked or not lost:
            return tracked, lost
        dist = 1.0 - iou_matrix(np.array([t.xyxy for t in tracked]), np.array([t.xyxy for t in lost]))
        drop_a, drop_b = set(), set()
        for p, q in zip(*np.where(dist < self.cfg.duplicate_iou_dist)):
            age_p = tracked[p].frame_id - tracked[p].start_frame
            age_q = lost[q].frame_id - lost[q].start_frame
            if age_p > age_q:
                drop_b.add(int(q))
            else:
                drop_a.add(int(p))
        return ([t for i, t in enumerate(tracked) if i not in drop_a],
                [t for i, t in enumerate(lost) if i not in drop_b])

    def update(self, boxes: Sequence[Sequence[float]], scores: Sequence[float],
               class_ids: Sequence[int], camera_warp: Optional[CameraWarp] = None) -> List[Optional[int]]:
        """한 프레임의 검출을 받아 트랙을 갱신하고, 각 검출에 붙일 track_id 를 돌려준다.

        Args:
            boxes: (N, 4) 검출 bbox [x1, y1, x2, y2] (원본 해상도 px).
            scores: (N,) 검출 신뢰도.
            class_ids: (N,) 클래스 번호.
            camera_warp: 지난 프레임 이후 카메라 회전으로 화면 점이 옮겨지는 함수. 있으면 기존 트랙의 예측 위치를
                그만큼 옮겨 흔들림 때문에 연결이 끊기는 것을 줄인다 (None 이면 옮기지 않음).

        Returns:
            길이 N 의 목록. i 번째 값은 i 번째 검출의 track_id, 확정된 트랙과 연결되지 않았으면 None.
            None 이 되는 경우:
            - 새 물체의 첫 프레임 (후보 상태, 스트림 첫 프레임 제외)
            - 저신뢰 검출인데 이어 붙일 기존 트랙이 없음
            - new_track_thresh 미만이라 새 트랙을 만들지 않음
        """
        cfg = self.cfg
        boxes_arr = np.asarray(boxes, dtype=float).reshape(-1, 4)
        scores_arr = np.asarray(scores, dtype=float).reshape(-1)
        classes_arr = np.asarray(class_ids).reshape(-1)
        n = len(scores_arr)
        self.frame_id += 1
        fid = self.frame_id
        for t in self.tracked + self.lost:
            t.det_index = None

        dets = [Track(boxes_arr[i], scores_arr[i], int(classes_arr[i]), i) for i in range(n)]
        high = [d for d in dets if d.score >= cfg.track_high_thresh]
        low = [d for d in dets if cfg.track_low_thresh <= d.score < cfg.track_high_thresh]
        unconfirmed = [t for t in self.tracked if not t.is_activated]
        confirmed = [t for t in self.tracked if t.is_activated]
        activated: List[Track] = []
        refind: List[Track] = []
        newly_lost: List[Track] = []
        removed: List[Track] = []

        # 1차 연결: (확정 트랙 + 잃어버린 트랙) ↔ 고신뢰 검출
        pool = _joint(confirmed, self.lost)
        for t in pool:
            t.predict(self.kf)
        if camera_warp is not None:
            for t in pool + unconfirmed:
                t.move(camera_warp)
        matches, u_pool, u_high = linear_assignment(self._iou_cost(pool, high, cfg.fuse_score), cfg.match_thresh)
        for ip, ih in matches:
            track, det = pool[ip], high[ih]
            if track.state == TrackState.TRACKED:
                track.update(self.kf, det, fid)
                activated.append(track)
            else:
                track.re_activate(self.kf, det, fid)
                refind.append(track)

        # 2차 연결: 1차에서 남은 '추적 중' 트랙 ↔ 저신뢰 검출
        remain = [pool[i] for i in u_pool if pool[i].state == TrackState.TRACKED]
        matches, u_remain, _ = linear_assignment(self._iou_cost(remain, low, False), cfg.second_match_thresh)
        for ir, il in matches:
            remain[ir].update(self.kf, low[il], fid)
            activated.append(remain[ir])
        for ir in u_remain:
            track = remain[ir]
            if track.state != TrackState.LOST:
                track.mark_lost()
                newly_lost.append(track)

        # 3단계: 지난 프레임의 후보 트랙 ↔ 남은 고신뢰 검출 (연결되면 확정, 아니면 삭제)
        left_high = [high[i] for i in u_high]
        matches, u_unconf, u_left = linear_assignment(
            self._iou_cost(unconfirmed, left_high, cfg.fuse_score), cfg.unconfirmed_match_thresh)
        for iu, il in matches:
            unconfirmed[iu].update(self.kf, left_high[il], fid)
            activated.append(unconfirmed[iu])
        for iu in u_unconf:
            unconfirmed[iu].mark_removed()
            removed.append(unconfirmed[iu])

        # 4단계: 남은 고신뢰 검출로 새 후보 트랙 생성
        for il in u_left:
            det = left_high[il]
            if det.score < cfg.new_track_thresh:
                continue
            det.activate(self.kf, fid)
            activated.append(det)

        # 5단계: 대기 기간을 넘긴 잃어버린 트랙 삭제
        for t in self.lost:
            if fid - t.frame_id > self.max_time_lost:
                t.mark_removed()
                removed.append(t)

        # 목록 정리
        self.tracked = [t for t in self.tracked if t.state == TrackState.TRACKED]
        self.tracked = _joint(self.tracked, activated)
        self.tracked = _joint(self.tracked, refind)
        self.lost = _sub(self.lost, self.tracked)
        self.lost.extend(newly_lost)
        self.lost = _sub(self.lost, removed)
        self.tracked, self.lost = self._remove_duplicates(self.tracked, self.lost)

        # 확정된 트랙에만 ID 부여 (확정 순서대로 1, 2, 3 …)
        for t in self.tracked:
            if t.is_activated and t.track_id is None:
                t.track_id = next(self._id_counter)

        ids: List[Optional[int]] = [None] * n
        for t in self.tracked:
            if t.is_activated and t.frame_id == fid and t.det_index is not None:
                ids[t.det_index] = t.track_id
        return ids
