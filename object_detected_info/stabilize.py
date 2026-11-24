"""
stabilize.py — 보행 중 카메라 흔들림에서 '지금 걷는 방향'을 추정하고, 판정이 깜빡이지 않게 하는 시간 필터.

카메라가 몸에 붙어 있으면 걸을 때 몸이 약 0.9 Hz 로 좌우로, 약 1.8 Hz 로 위아래로 흔들린다.
이 흔들림 때문에 정지한 물체도 옆으로 움직이는 것처럼 보여 좌우 속도와 경로 판정이 틀어진다.
여기서는 두 가지를 한다.

1) 카메라 각도(CameraRotation)에서 걸음 흔들림을 뺀 '기준 방향'(GaitReference)을 실시간으로 추정한다.
   관측한 bbox 를 이 기준 방향에서 본 것처럼 옮기면(geometry.rotate_bbox) 흔들림이 빠진다.
   회전(사용자가 방향을 바꿈)은 흔들림이 아니므로 기준 방향도 따라서 돈다.
2) 프레임마다 나온 판정을 시간 필터(PathFilter)로 안정화한다: 위험한 판정일수록 빨리 켜고 천천히 끈다.

둘 다 numpy 만 쓰며, 카메라 각도는 IMU(권장) 또는 영상 광류(motion.VisualRotationEstimator)에서 얻는다.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .config import GaitConfig, PathFilterConfig

# 걸음 흔들림은 좌우(yaw)·롤(roll)이 한 걸음 주기(보폭 두 번), 상하(pitch)가 그 절반 주기로 흔들린다.
_AXIS_HARMONICS = (1, 2, 1)

# 판정의 위험 순서 (클수록 위험). PathFilter 와 PATH 판정 우선순위에 쓴다.
PATH_RANK: Dict[str, int] = {"clear": 0, "leaving": 1, "crossing": 2, "entering": 3, "in_path": 4}
RANK_LABEL: Dict[int, str] = {v: k for k, v in PATH_RANK.items()}


# ---------------------------------------------------------------------------
# 카메라 각도 / 기준 방향
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraRotation:
    """어느 순간의 카메라 각도 (스트림 시작 이후 누적, rad). 절대값이 아니라 차이만 쓴다.

    Attributes:
        yaw: 좌우 각도. 카메라가 오른쪽(사용자 기준)으로 돌수록 +.
        pitch: 상하 각도. 아래로 숙일수록 +.
        roll: 영상 내용이 화면에서 시계 방향으로 기울수록 +.
        ok: 이번 값을 새로 잰 것인지 (광류가 실패하면 False 이고, 이전 값을 그대로 쓴다).
    """

    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    ok: bool = True

    def as_tuple(self) -> Tuple[float, float, float]:
        """(yaw, pitch, roll)."""
        return self.yaw, self.pitch, self.roll


@dataclass(frozen=True)
class ReferenceState:
    """지금의 기준 방향 (걸음 흔들림을 뺀 카메라 각도)과 회전 속도.

    Attributes:
        yaw, pitch, roll: 기준 각도 (rad, CameraRotation 과 같은 기준점·부호).
        turn_rate_dps: 기준 방향의 좌우 회전 속도(도/s). 사용자가 방향을 바꿀 때 커진다.
    """

    yaw: float
    pitch: float
    roll: float
    turn_rate_dps: float = 0.0

    def angles(self) -> Tuple[float, float, float]:
        """(yaw, pitch, roll)."""
        return self.yaw, self.pitch, self.roll


class GaitReference:
    """카메라 각도를 '걷는 방향 + 걸음 진동'으로 나눠, 흔들림을 뺀 기준 방향을 실시간으로 추정한다.

    각 축(yaw, pitch, roll)마다 상태 [방향 θ, 회전 속도 ω, 걸음 진동자(s, q)] 를 가진 칼만 필터를
    걸음 주기 후보(stride_hz)마다 하나씩 돌리고, 예측이 잘 맞는 주기에 가중치를 실어 θ 를 낸다.

        측정 = θ + s + 잡음
        θ 는 ω 로 변하고(회전), ω 는 rate_tau_s 로 0 을 향해 돌아온다
        (s, q) 는 걸음 주기로 회전하는 진동자 (크기는 천천히 변함)

    이렇게 하면 걸음 흔들림은 빠지고 회전(θ 의 변화)은 지연 없이 따라간다.
    최근 1초 평균을 기준으로 쓰는 방식은 회전할 때 0.5~0.9초 늦지만, 이 방식은 그 약 1/5 이다.

    사용법:
        ref = GaitReference()
        state = ref.update(timestamp, CameraRotation(yaw, pitch, roll))
    """

    def __init__(self, config: Optional[GaitConfig] = None) -> None:
        """설정을 받아 빈 상태로 시작한다."""
        self.cfg = config or GaitConfig()
        c = self.cfg
        self._freqs = np.asarray(c.stride_hz, dtype=float)[None, :] * np.asarray(_AXIS_HARMONICS, dtype=float)[:, None]
        self._axes, self._models = self._freqs.shape
        self._q_rate = math.radians(c.rate_noise_dps) ** 2
        self._q_sway = math.radians(c.sway_noise_deg) ** 2
        self._r = math.radians(c.measurement_noise_deg) ** 2
        self._state: Optional[np.ndarray] = None        # (축, 주기, 4)
        self._cov: Optional[np.ndarray] = None          # (축, 주기, 4, 4)
        self._loglik: Optional[np.ndarray] = None       # (축, 주기)
        self._t: Optional[float] = None
        self._ref = ReferenceState(0.0, 0.0, 0.0)

    def reset(self) -> None:
        """추정 상태를 모두 지운다 (새 영상 스트림, 긴 끊김)."""
        self._state = None
        self._cov = None
        self._loglik = None
        self._t = None
        self._ref = ReferenceState(0.0, 0.0, 0.0)

    @property
    def started(self) -> bool:
        """한 번이라도 측정을 받아 추정을 시작했는지."""
        return self._t is not None

    @property
    def state(self) -> ReferenceState:
        """마지막으로 추정한 기준 방향."""
        return self._ref

    def _start(self, t: float, z: np.ndarray) -> ReferenceState:
        """측정 하나로 상태를 새로 시작한다. 기준 방향 = 측정값, 걸음 진동과 회전 속도는 0 에서 시작."""
        self._t = t
        self._state = np.zeros((self._axes, self._models, 4))
        self._state[:, :, 0] = z[:, None]
        # 초기 불확실도(표준편차): 방향 2°, 회전 속도 10°/s, 걸음 진동 4°
        deg2 = math.radians(1.0) ** 2
        self._cov = np.zeros((self._axes, self._models, 4, 4))
        self._cov[..., range(4), range(4)] = np.array([4.0, 100.0, 16.0, 16.0]) * deg2
        self._loglik = np.zeros((self._axes, self._models))
        self._ref = ReferenceState(float(z[0]), float(z[1]), float(z[2]))
        return self._ref

    def update(self, timestamp: float, rotation: CameraRotation) -> ReferenceState:
        """카메라 각도 측정 하나로 추정을 갱신한다 (시각은 단조 증가해야 한다).

        시각이 거꾸로 가거나 max_gap_s 넘게 끊기면 처음부터 다시 추정한다.

        Args:
            timestamp: 측정 시각(초).
            rotation: 그 순간의 카메라 각도.

        Returns:
            갱신된 기준 방향.
        """
        z = np.array(rotation.as_tuple(), dtype=float)
        t = float(timestamp)
        if self._t is None or self._state is None or t < self._t or t - self._t > self.cfg.max_gap_s:
            return self._start(t, z)
        dt = t - self._t
        if dt <= 0.0:
            return self._ref
        self._t = t
        F = np.zeros((self._axes, self._models, 4, 4))
        F[..., 0, 0] = 1.0
        F[..., 0, 1] = dt
        F[..., 1, 1] = math.exp(-dt / self.cfg.rate_tau_s)
        phase = 2.0 * math.pi * self._freqs * dt
        c, s = np.cos(phase), np.sin(phase)
        F[..., 2, 2], F[..., 2, 3], F[..., 3, 2], F[..., 3, 3] = c, s, -s, c

        x = np.einsum("akij,akj->aki", F, self._state)
        p = np.einsum("akij,akjl,akml->akim", F, self._cov, F)
        p[..., 0, 0] += self._q_rate * dt ** 3 / 3.0
        p[..., 0, 1] += self._q_rate * dt * dt / 2.0
        p[..., 1, 0] += self._q_rate * dt * dt / 2.0
        p[..., 1, 1] += self._q_rate * dt
        p[..., 2, 2] += self._q_sway * dt
        p[..., 3, 3] += self._q_sway * dt

        # 측정 행렬 H = [1, 0, 1, 0] (방향 + 진동자)
        ph = p[..., :, 0] + p[..., :, 2]
        innov_var = ph[..., 0] + ph[..., 2] + self._r
        innov = z[:, None] - x[..., 0] - x[..., 2]
        gain = ph / innov_var[..., None]
        self._state = x + gain * innov[..., None]
        self._cov = p - gain[..., :, None] * ph[..., None, :]
        self._loglik = self._loglik * math.exp(-dt / self.cfg.forget_s) - 0.5 * (
            innov * innov / innov_var + np.log(innov_var))
        weights = np.exp(self._loglik - self._loglik.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        theta = (weights * self._state[..., 0]).sum(axis=1)
        rate = (weights * self._state[..., 1]).sum(axis=1)
        self._ref = ReferenceState(float(theta[0]), float(theta[1]), float(theta[2]),
                                   turn_rate_dps=math.degrees(float(rate[0])))
        return self._ref


# ---------------------------------------------------------------------------
# 판정 시간 필터
# ---------------------------------------------------------------------------
class _FilterState:
    """트랙 하나의 판정 필터 상태 (PathFilter 내부용)."""

    __slots__ = ("active", "history", "off_since")

    def __init__(self) -> None:
        self.active = dict.fromkeys((1, 2, 3, 4), False)
        self.off_since: Dict[int, Optional[float]] = dict.fromkeys((1, 2, 3, 4))
        self.history: Deque[Tuple[float, int]] = deque()


class PathFilter:
    """프레임마다 나오는 판정을 시간으로 안정화한다 (트랙별).

    위험 등급(in_path 4 > entering 3 > crossing 2 > leaving 1 > clear 0)마다 켜짐/꺼짐 걸쇠를 둔다.

    켜짐: 지금 판정이 해당 등급 이상이고, 최근 confirm_s[등급] 초 안의 관측이 (최소 confirm_min 개,
        그중 confirm_ratio 이상이) 해당 등급 이상이며, 그 판정 자체가 창 안에서 한 번 이상 나왔으면 켠다
        (예: 'entering' 과 'crossing' 이 번갈아 나온다고 'leaving' 이 켜지지는 않는다).
        관측 간격이 길면 창을 늘려 confirm_min 개를 확보한다.
    꺼짐: 판정이 해당 등급보다 낮아진 뒤 hold_s 초가 지나면 끈다. 단, 물체가 통로에서 release_margin_m 이상
        확실히 벗어나 'clear' 로 판정된 상태면 release_fast_s 초만 기다린다.
    출력: 켜진 등급 중 가장 높은 것 (없으면 clear).

    사용법:
        flt = PathFilter()
        shown = flt.update(track_id, t, raw_label, outside_margin_m)
        flt.forget(alive_ids)     # 사라진 트랙의 상태 정리
    """

    def __init__(self, config: Optional[PathFilterConfig] = None) -> None:
        """설정을 받아 빈 상태로 시작한다."""
        self.cfg = config or PathFilterConfig()
        confirm = self.cfg.confirm_s
        self._confirm = {r: float(confirm.get(RANK_LABEL[r], 0.1)) for r in (1, 2, 3, 4)}
        self._max_confirm = max(self._confirm.values())
        self._states: Dict[int, _FilterState] = {}

    def reset(self) -> None:
        """모든 트랙의 상태를 지운다."""
        self._states.clear()

    def forget(self, alive_ids: Iterable[int]) -> None:
        """alive_ids 에 없는 트랙의 상태를 지운다 (메모리 관리, 다시 나타나면 새로 시작)."""
        alive = {int(i) for i in alive_ids}
        for tid in [t for t in self._states if t not in alive]:
            del self._states[tid]

    def get(self, track_id: int) -> Optional[str]:
        """이 트랙에 마지막으로 낸 판정 (아직 낸 적 없으면 None). 잠깐 가려진(lost) 트랙에 쓴다."""
        s = self._states.get(int(track_id))
        return None if s is None else RANK_LABEL[max((r for r, on in s.active.items() if on), default=0)]

    def update(self, track_id: int, timestamp: float, label: str,
               outside_margin_m: Optional[float] = None) -> str:
        """이번 프레임의 판정을 받아 안정화된 판정을 돌려준다.

        Args:
            track_id: 트랙 번호.
            timestamp: 이번 프레임 시각(초). 트랙마다 단조 증가해야 한다.
            label: 프레임마다 계산한 판정 (PATH_RANK 의 키).
            outside_margin_m: 물체가 통로 경계에서 바깥쪽으로 벗어난 거리(m, 통로 안이면 0 이하).
                알 수 없으면 None.

        Returns:
            안정화된 판정.
        """
        t = float(timestamp)
        rank = PATH_RANK[label]
        tid = int(track_id)
        state = self._states.setdefault(tid, _FilterState())
        hist = state.history
        if hist and t < hist[-1][0]:            # 시계가 거꾸로 간 경우 이 트랙의 기록만 초기화
            state = _FilterState()
            self._states[tid] = state
            hist = state.history
        hist.append((t, rank))
        while hist and hist[0][0] < t - self._max_confirm - 0.5:
            hist.popleft()
        far_out = (rank == 0 and outside_margin_m is not None
                   and outside_margin_m > self.cfg.release_margin_m)
        for level in (1, 2, 3, 4):
            if rank >= level:
                state.off_since[level] = None
                if not state.active[level] and self._confirmed(hist, t, level):
                    state.active[level] = True
            else:
                if state.off_since[level] is None:
                    state.off_since[level] = t
                hold = self.cfg.release_fast_s if far_out else self.cfg.hold_s
                if state.active[level] and t - state.off_since[level] >= hold - 1e-6:
                    state.active[level] = False
        return RANK_LABEL[max((r for r in (1, 2, 3, 4) if state.active[r]), default=0)]

    def _confirmed(self, hist: Deque[Tuple[float, int]], t: float, level: int) -> bool:
        """level 이상 판정이 확인 창 안에서 충분히 모였는지 (켜짐 조건)."""
        window = self._confirm[level]
        recent: List[int] = [r for ts, r in hist if ts >= t - window - 1e-6]
        need = self.cfg.confirm_min
        if len(recent) < need:                  # 관측 간격이 창보다 길면 최근 need 개로 창을 늘린다
            tail = list(hist)[-need:]
            if len(tail) < need or t - tail[0][0] > 1.0:
                return False
            recent = [r for _, r in tail]
        hits = sum(1 for r in recent if r >= level)
        return (any(r == level for r in recent)                    # 실제로 그 판정이 나온 적이 있어야 한다
                and hits >= need and hits >= self.cfg.confirm_ratio * len(recent) - 1e-9)
