"""
regression.py — 가중 최소제곱 직선 회귀.

트랙 특징 계산은 모두 '최근 1초 관측값을 시간에 대해 직선으로 맞추는 것'으로 이루어진다.
등속 운동에서 시간에 정확히 선형인 양만 회귀하므로 끝점 지연(lag)이 생기지 않는다.

    y = 1/h        (h: bbox 높이)  ∝ 거리 Z      → 기울기로 확장률 ε 와 TTC 계산
    p = tanφ / h   (φ: 방위각)    ∝ 좌우 위치 X  → 기울기로 좌우 속도 계산 (표준오차로 믿을 수 있는 속도인지도 판단)
    D_ground(t)    (지면 기하 거리)                → 현재 거리 평활

관측 수가 많아야 10~30개라서 numpy 없이 순수 파이썬으로 계산한다
(작은 배열에서는 numpy 호출 오버헤드가 더 크다).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class LineFit:
    """직선 y ≈ y_mean + slope · (t − t_mean) 의 회귀 결과.

    Attributes:
        slope: 기울기 (y 의 단위 / 초).
        t_mean: 가중 평균 시각. 직선이 지나는 기준점의 t.
        y_mean: 가중 평균 y. 직선이 지나는 기준점의 y.
        r2: 결정계수(0~1). y 가 거의 변하지 않으면 1 로 둔다.
        slope_se: 기울기의 표준오차 (y 의 단위 / 초). 점이 2개뿐이면 구할 수 없어 None.
    """

    slope: float
    t_mean: float
    y_mean: float
    r2: float
    slope_se: Optional[float] = None

    def at(self, t: float) -> float:
        """회귀 직선의 시각 t 에서의 값을 돌려준다.

        보통 t = 0 (가장 최근 관측 시각을 0 으로 둔 상대 시각)을 넣어
        '지금' 값을 잡음이 줄어든 상태로 얻는 데 쓴다.
        """
        return self.y_mean + self.slope * (t - self.t_mean)


def weighted_linear_fit(
    ts: Sequence[float],
    ys: Sequence[float],
    ws: Optional[Sequence[float]] = None,
) -> Optional[LineFit]:
    """가중 최소제곱으로 y = a + b·t 직선을 맞춘다.

    가중치에는 보통 검출 신뢰도를 넣어, 신뢰도가 낮은 bbox 의 영향을 줄인다.

    계산식 (가중 평균을 기준점으로 잡아 수치 오차를 줄임):
        t̄ = Σw·t / Σw,  ȳ = Σw·y / Σw
        b  = Σw(t − t̄)(y − ȳ) / Σw(t − t̄)²
        R² = 1 − Σw(y − ŷ)² / Σw(y − ȳ)²

    Args:
        ts: 시각들 (초). 큰 절대 시각 대신 '최근 관측 = 0' 인 상대 시각을 쓰면 정밀도가 좋다.
        ys: 각 시각의 값.
        ws: 가중치. None 이면 모두 1.

    Returns:
        LineFit. 다음 경우에는 None:
        - 점이 2개 미만
        - 가중치 합이 0 이하
        - 모든 시각이 같아서 기울기를 정할 수 없음
    """
    n = len(ts)
    if n < 2 or len(ys) != n:
        return None
    weights = [1.0] * n if ws is None else [float(w) for w in ws]
    sw = sum(weights)
    if sw <= 0:
        return None
    t_mean = sum(w * t for w, t in zip(weights, ts)) / sw
    y_mean = sum(w * y for w, y in zip(weights, ys)) / sw
    stt = sum(w * (t - t_mean) ** 2 for w, t in zip(weights, ts))
    if stt <= 1e-12:
        return None
    slope = sum(w * (t - t_mean) * (y - y_mean) for w, t, y in zip(weights, ts, ys)) / stt
    ss_tot = sum(w * (y - y_mean) ** 2 for w, y in zip(weights, ys))
    ss_res = sum(w * (y - y_mean - slope * (t - t_mean)) ** 2 for w, t, y in zip(weights, ts, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0
    slope_se = None
    if n > 2:
        # 가중 잔차 분산의 불편 추정치 → 기울기의 표준오차 (모두 같은 가중치일 때의 공식과 같다)
        sigma2 = ss_res / sw * n / (n - 2)
        slope_se = math.sqrt(max(sigma2, 0.0) / (stt / sw) / n)
    return LineFit(slope=slope, t_mean=t_mean, y_mean=y_mean, r2=r2, slope_se=slope_se)
