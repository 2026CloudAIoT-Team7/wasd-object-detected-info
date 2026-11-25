"""
features.py — 트랙별 위험 지표 계산 (TTC, 거리, 방위각, 접근 속도, 경로 판정).

입력: 프레임마다 track_id 가 붙은 검출들
출력: 트랙마다 TrackFeatures 하나 (output.py 가 그중 위험도 분석 파트에 필요한 8개 필드만 골라 내보낸다)

핵심 아이디어
    1) TTC(충돌까지 남은 시간)는 카메라 보정 없이 bbox 크기 변화만으로 계산한다.
       등속으로 다가오는 물체의 bbox 높이 h 는 거리 Z 에 반비례하므로 y = 1/h 는 시간에 대해 직선이다.
       최근 1초 관측의 y 를 직선 회귀하면
           확장률 ε = −(dy/dt) / y_now   [1/s]   (+ 다가옴, − 멀어짐)
           TTC = 1 / ε                          (ε > 0.05, 즉 20초 이내일 때만)
       관측이 2개뿐이면 Mobileye 의 고전식 TTC = Δt / (S − 1) (S = h₂ / h₁) 과 정확히 같아진다.

    2) 거리는 '현재 값 하나'만 추정하고(지면 기하 ⊕ 물체 크기), 속도는 영상에서 구한 변화율에 거리를 곱해 얻는다.
       프레임마다 거리를 추정해서 미분하면 잡음이 매우 커지기 때문이다.
           접근 속도            = D · ε
           좌우 위치 X ∝ p = tanφ / h  (등속이면 시간에 대해 직선)
           좌우 속도            = (dp/dt) · D / y_now
           접촉 시점의 좌우 위치 = (p_now + dp/dt · TTC) · D / y_now
       tanφ 를 직접 회귀하지 않고 p 를 회귀하는 이유: 다가오는 물체의 tanφ 는 시간에 대해 곡선이라
       직선 회귀하면 창 길이의 절반만큼 늦은 값이 나온다. p 는 직선이라 지연이 없다.

    3) 경로 판정: '지금 통로 안인가' + '접촉 시점에 통로 안일까' + '통로로 들어오는 중인가'를 조합해
       in_path / leaving / entering / crossing / clear 중 하나로 정한다.

    4) 걸음 흔들림: 카메라 각도(CameraRotation)가 있으면 관측 bbox 를 '걷는 방향'(GaitReference)에서 본
       것으로 옮겨 계산한다. 없으면 관측 그대로 계산한다. 마지막에 판정을 시간 필터(PathFilter)로 안정화한다.

좌표계: 카메라 기준 X 오른쪽(+), Z 앞쪽(+). bbox = [x1, y1, x2, y2] (원본 해상도 px).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .config import (
    UNRELIABLE_FLAGS,
    CameraModel,
    ClassPrior,
    CorridorConfig,
    FeatureConfig,
    GaitConfig,
    PathFilterConfig,
    get_class_prior,
    normalize_class_name,
)
from .geometry import (
    FusedRange,
    RangeEstimate,
    bbox_center_x,
    bbox_height,
    bbox_scale,
    bbox_width,
    bearing_deg,
    fuse_ranges,
    ground_range,
    ground_range_rel_error,
    in_center_band,
    in_corridor,
    object_half_width_m,
    rotate_bbox,
    size_range,
    tan_bearing,
    touching_borders,
)
from .regression import weighted_linear_fit
from .stabilize import CameraRotation, GaitReference, PathFilter, ReferenceState

# 회귀 가중치의 하한. 신뢰도가 아주 낮은 관측도 완전히 무시하지는 않는다.
MIN_WEIGHT = 0.05
_LEFT_RIGHT = frozenset({"left", "right"})
_TOP_BOTTOM = frozenset({"top", "bottom"})


# ---------------------------------------------------------------------------
# 자료형
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Observation:
    """트랙 하나의 관측 한 번 (= 한 프레임에서 그 트랙에 연결된 검출 하나).

    Attributes:
        t: 프레임 시각(초).
        frame_index: 프레임 번호.
        bbox: [x1, y1, x2, y2] (px).
        confidence: 검출 신뢰도.
        class_id, class_name: 검출기가 준 클래스.
        borders: bbox 가 닿은 화면 경계 ("left", "top", "right", "bottom" 중 일부).
        camera: 관측한 순간의 카메라 각도 (yaw, pitch, roll, rad). 모르면 None (흔들림 보정을 하지 않음).
    """

    t: float
    frame_index: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    borders: Tuple[str, ...]
    camera: Optional[Tuple[float, float, float]] = None

    @property
    def weight(self) -> float:
        """회귀 가중치 = 검출 신뢰도 (MIN_WEIGHT 미만이면 MIN_WEIGHT).

        신뢰도가 낮은 bbox 는 위치·크기도 부정확한 경우가 많아서 덜 반영한다.
        """
        return max(self.confidence, MIN_WEIGHT)


@dataclass(frozen=True)
class ExpansionFit:
    """확장률(크기 변화율) 회귀 결과. 계산할 수 없는 값은 None.

    Attributes:
        eps: 확장률 ε [1/s]. + 다가옴, − 멀어짐.
        ttc: TTC [s]. ε 가 approach_eps 보다 클 때만 값이 있다.
        r2: y = 1/scale 직선 회귀의 결정계수.
        y_now: 회귀 직선의 '지금'(마지막 관측 시각) 값 = 잡음이 줄어든 1/scale.
        slope_y: d(1/scale)/dt.
    """

    eps: Optional[float] = None
    ttc: Optional[float] = None
    r2: Optional[float] = None
    y_now: Optional[float] = None
    slope_y: Optional[float] = None


@dataclass(frozen=True)
class LateralFit:
    """방위각 회귀 결과.

    Attributes:
        tan_now: 지금의 tanφ (φ: 정면 기준 방위각, 오른쪽 +).
        tan_rate: d(tanφ)/dt [1/s]. 계산할 수 없으면 None.
        p_now: 지금의 p = tanφ / scale. 크기 정보가 없으면 None.
        slope_p: dp/dt. 크기 정보가 없으면 None.
        slope_se: dp/dt 의 표준오차 (관측 2개면 None).
    """

    tan_now: float
    tan_rate: Optional[float] = None
    p_now: Optional[float] = None
    slope_p: Optional[float] = None
    slope_se: Optional[float] = None


@dataclass(frozen=True)
class PathDecision:
    """경로 판정 결과.

    Attributes:
        path: "in_path" / "leaving" / "entering" / "crossing" / "clear".
        in_corridor: 지금 통로 안에 있는지.
        time_to_entry_s: 통로 밖에서 통로 쪽으로 움직일 때, 통로 경계에 닿기까지 남은 시간(s).
        outside_margin_m: 물체가 통로 경계에서 바깥으로 벗어난 거리(m). 통로 안이면 0 이하, 거리를 모르면 None.
    """

    path: str
    in_corridor: bool
    time_to_entry_s: Optional[float] = None
    outside_margin_m: Optional[float] = None


@dataclass
class TrackFeatures:
    """트랙 하나의 위험 지표 전체.

    위험도 분석 파트로 보내는 것은 이 중 8개 필드(track_id, class_name, distance_m, closing_speed_mps,
    bearing_deg, ttc_s, path, reliable)다 (output.track_record). 나머지는 디버깅·시각화·추후 확장용이다.

    Attributes:
        track_id: 추적 ID.
        class_id, class_name: 최근 1초 동안 신뢰도 합이 가장 큰 클래스 (클래스 깜빡임 방지).
        category: "dynamic"(이동체) / "static"(고정체) / "unknown".
        status: "tracked"(이번 프레임에 보임) / "lost"(안 보이지만 lost_ttl_s 이내).
        frames_since_seen: 마지막으로 보인 뒤 지난 프레임 수 (tracked 면 0).
        age_s: 처음 관측부터 마지막 관측까지의 시간(s).
        n_obs: 계산에 쓴 최근 창 안의 관측 수.
        window_s: 계산에 쓴 창의 실제 길이(s).
        confidence_mean: 창 안 검출 신뢰도의 평균.
        bbox: 마지막 관측 bbox.
        bearing_deg: 지금의 방위각(도). 0 = 정면, + 오른쪽, − 왼쪽.
        bearing_rate_deg_s: 방위각 변화율(도/s).
        distance_m: 지금의 거리(m). 추정할 수 없으면 None.
        distance_source: "ground" / "size" / "fused".
            근사값(approx_distance)이면 "width"(폭) / "coast"(마지막 거리와 속도로 이어 감) / "near_bound"(상한).
        distance_rel_err: 거리의 상대 오차 (예: 0.1 = ±10 %).
        lateral_m: 지금의 좌우 위치 X(m). 오른쪽 +.
        expansion_rate_per_s: 확장률 ε (1/s).
        ttc_s: 충돌(접촉)까지 남은 시간(s). 다가오지 않으면 None.
        ttc_fit_r2: 1/h 회귀의 결정계수.
        scale_dim: TTC 계산에 쓴 bbox 치수 ("height" / "width" / None).
        closing_speed_mps: 접근 속도(m/s). + 다가옴, − 멀어짐.
        lateral_speed_mps: 좌우 속도(m/s). + 오른쪽으로.
        lateral_at_contact_m: 접촉 시점(TTC 후)의 예상 좌우 위치(m). TTC 가 horizon_s 이내일 때만.
        time_to_corridor_entry_s: 통로 경계까지 남은 시간(s). 통로 쪽으로 다가올 때만.
        in_corridor: 지금 통로 안에 있는지.
        path: 경로 판정 (시간 필터를 거친 안정된 판정. PathDecision, stabilize.PathFilter 참고).
        motion: "approaching" / "receding" / "steady" / "unknown".
        lateral_motion: "left_to_right" / "right_to_left" / "none" / "unknown".
        exit_hint: lost 트랙이 어느 쪽으로 사라졌는지 ("exited_bottom" 등). tracked 면 None.
        flags: 품질 플래그 목록. UNRELIABLE_FLAGS 중 하나라도 있으면 reliable = False.
        path_raw: 시간 필터 전, 이 프레임만 보고 낸 판정 (디버깅용).
        stabilized: 걸음 흔들림을 뺀 기준 방향에서 계산했는지 (카메라 각도가 있을 때 True).
        turn_rate_dps: 사용자 회전 속도(도/s). 카메라 각도가 없으면 None.
    """

    track_id: int
    class_id: int
    class_name: str
    category: str
    status: str
    frames_since_seen: int
    age_s: float
    n_obs: int
    window_s: float
    confidence_mean: float
    bbox: Tuple[float, float, float, float]
    bearing_deg: float
    bearing_rate_deg_s: Optional[float]
    distance_m: Optional[float]
    distance_source: Optional[str]
    distance_rel_err: Optional[float]
    lateral_m: Optional[float]
    expansion_rate_per_s: Optional[float]
    ttc_s: Optional[float]
    ttc_fit_r2: Optional[float]
    scale_dim: Optional[str]
    closing_speed_mps: Optional[float]
    lateral_speed_mps: Optional[float]
    lateral_at_contact_m: Optional[float]
    time_to_corridor_entry_s: Optional[float]
    in_corridor: bool
    path: str
    motion: str
    lateral_motion: str
    exit_hint: Optional[str]
    flags: List[str] = field(default_factory=list)
    path_raw: str = ""
    stabilized: bool = False
    turn_rate_dps: Optional[float] = None

    @property
    def reliable(self) -> bool:
        """지표를 믿을 만한지.

        flags 에 UNRELIABLE_FLAGS(few_obs, scale_unavailable, small_bbox, poor_fit,
        no_distance, approx_distance, low_confidence) 중 하나라도 있으면 False.
        truncated, bearing_biased, lateral_approx, distance_inconsistent, speed_held, turning 은 참고용 경고라서
        reliable 에 영향을 주지 않는다 (turning 은 entering / crossing / leaving 판정만 막는다).
        """
        return not (set(self.flags) & UNRELIABLE_FLAGS)

    def to_dict(self, ndigits: int = 3) -> Dict[str, Any]:
        """모든 필드를 dict 로 바꾼다 (실수는 ndigits 자리로 반올림, reliable 포함). 로그·디버깅용."""
        out: Dict[str, Any] = {}
        for key, value in asdict(self).items():
            if isinstance(value, float):
                value = round(value, ndigits) if math.isfinite(value) else None
            elif isinstance(value, tuple):
                value = [round(v, 1) if isinstance(v, float) else v for v in value]
            out[key] = value
        out["reliable"] = self.reliable
        return out


# ---------------------------------------------------------------------------
# 순수 함수 (상태 없음) — 단위 테스트하기 쉽도록 클래스 밖에 둔다
# ---------------------------------------------------------------------------
def window_observations(history: Sequence[Observation], window_s: float) -> List[Observation]:
    """마지막 관측 시각에서 window_s 초 이내의 관측만 고른다.

    창의 기준은 '지금'이 아니라 '마지막 관측 시각'이다. 그래서 잠깐 사라진(lost) 트랙도
    사라지기 직전 1초의 움직임으로 지표를 계산할 수 있다.

    Args:
        history: 시간순 관측 목록 (비어 있으면 안 됨).
        window_s: 창 길이(s).

    Returns:
        시간순 관측 목록. 마지막 관측은 항상 포함된다.
    """
    t_last = history[-1].t
    return [o for o in history if o.t >= t_last - window_s - 1e-6]


def vote_class(window: Sequence[Observation]) -> Tuple[int, str]:
    """창 안에서 검출 신뢰도 합이 가장 큰 클래스를 고른다.

    YOLO 는 같은 물체를 프레임마다 다른 클래스로 내기도 한다(예: bicycle ↔ motorcycle).
    마지막 프레임 클래스만 쓰면 결과가 깜빡이므로 최근 1초 투표로 안정화한다.

    Returns:
        (class_id, class_name). 합이 같으면 먼저 나온 클래스.
    """
    votes: Dict[Tuple[int, str], float] = {}
    for o in window:
        key = (o.class_id, o.class_name)
        votes[key] = votes.get(key, 0.0) + o.confidence
    return max(votes, key=votes.get)


def choose_scale_dim(window: Sequence[Observation]) -> Optional[str]:
    """TTC 계산에 쓸 bbox 치수를 고른다.

    - 창 안의 어떤 관측도 위·아래가 잘리지 않았으면 "height" (가장 안정적: 걸을 때 너비는 팔 때문에 흔들림)
    - 위·아래가 잘린 적은 있지만 좌·우는 잘린 적이 없으면 "width"
      (가까이 와서 발이 화면 아래로 잘리는 경우에도 TTC 를 계속 계산할 수 있다)
    - 둘 다 잘렸으면 None → 크기 변화를 믿을 수 없으므로 TTC 를 계산하지 않는다 (scale_unavailable)
    """
    borders = {b for o in window for b in o.borders}
    if not (borders & _TOP_BOTTOM):
        return "height"
    if not (borders & _LEFT_RIGHT):
        return "width"
    return None


def fit_expansion(
    window: Sequence[Observation], dim: Optional[str], cfg: FeatureConfig
) -> Tuple[ExpansionFit, List[str]]:
    """y = 1/scale 을 시간에 대해 직선 회귀해 확장률 ε 와 TTC 를 구한다.

    원리
        핀홀 카메라에서 scale = f·H_real / Z 이므로 y = 1/scale = Z / (f·H_real) 는 거리 Z 에 비례한다.
        상대 속도가 일정하면 Z(t) 는 직선 → y(t) 도 직선.
            y_now = 회귀 직선의 지금 값,  ε = −(dy/dt) / y_now = −(dZ/dt) / Z = 접근 속도 / 거리
            TTC  = 1 / ε  = 거리 / 접근 속도
        실제 크기 H_real 과 초점거리 f 가 약분되므로 카메라 보정이 필요 없다.

    Args:
        window: 최근 창의 관측들.
        dim: choose_scale_dim 의 결과. None 이면 계산하지 않는다.
        cfg: FeatureConfig (min_obs, min_scale_px, approach_eps, reliable_min_obs, poor_fit_r2 사용).

    Returns:
        (ExpansionFit, 추가할 품질 플래그 목록)
        - "small_bbox": 창 안에 min_scale_px 보다 작은 bbox 가 있음 (1 px 오차가 크기 변화보다 큼)
        - "poor_fit": 관측이 reliable_min_obs 이상인데 R² 가 poor_fit_r2 미만 (bbox 가 들쭉날쭉)
    """
    if dim is None or len(window) < cfg.min_obs:
        return ExpansionFit(), []
    scales = [bbox_scale(o.bbox, dim) for o in window]
    if min(scales) < cfg.min_scale_px:
        return ExpansionFit(), ["small_bbox"]
    t_last = window[-1].t
    fit = weighted_linear_fit([o.t - t_last for o in window], [1.0 / s for s in scales],
                              [o.weight for o in window])
    if fit is None:
        return ExpansionFit(), []
    flags = ["poor_fit"] if len(window) >= cfg.reliable_min_obs and fit.r2 < cfg.poor_fit_r2 else []
    y_now = fit.at(0.0)
    if y_now <= 0:  # 외삽이 음수가 될 만큼 크기가 급변 → 확장률을 정할 수 없음
        return ExpansionFit(r2=fit.r2, slope_y=fit.slope), flags
    eps = -fit.slope / y_now
    ttc = 1.0 / eps if eps > cfg.approach_eps else None
    return ExpansionFit(eps=eps, ttc=ttc, r2=fit.r2, y_now=y_now, slope_y=fit.slope), flags


def _usable_lateral(obs: Sequence[Observation], min_obs: int) -> Tuple[List[Observation], bool]:
    """좌우로 잘리지 않은 관측만 고른다. 남은 수가 min_obs 보다 적으면 모두 쓰고, 잘린 것까지 썼는지를 같이 알린다."""
    usable = [o for o in obs if not (_LEFT_RIGHT & set(o.borders))]
    if len(usable) >= min_obs:
        return usable, False
    return list(obs), any(_LEFT_RIGHT & set(o.borders) for o in obs)


def fit_lateral(
    cam: CameraModel,
    window: Sequence[Observation],
    expansion: ExpansionFit,
    dim: Optional[str],
    cfg: FeatureConfig,
    speed_window: Optional[Sequence[Observation]] = None,
) -> Tuple[LateralFit, List[str]]:
    """지금의 방위각(tanφ)과 그 변화율을 구한다.

    방법 1 (크기 정보가 있을 때, 지연 없음)
        좌우 위치 X = Z·tanφ 이고 y = 1/scale ∝ Z 이므로 p = tanφ / scale = tanφ · y ∝ X.
        등속이면 X(t) 는 직선 → p 를 직선 회귀한다.
            tanφ_now   = p_now / y_now
            d(tanφ)/dt = d(p/y)/dt = (p'·y − p·y') / y²

    방법 2 (크기 정보가 없을 때, 근사)
        tanφ 를 직접 직선 회귀한다. 다가오는 물체에서는 지연이 생기므로 "lateral_approx" 를 표시한다.

    좌·우가 화면 경계에 잘린 관측은 bbox 중심이 실제 물체 중심과 달라서 가능한 한 뺀다.
    빼고 나서 min_obs 보다 적으면 어쩔 수 없이 모두 쓰고 "bearing_biased" 를 표시한다.

    좌우 '속도'(p 의 기울기)는 걸음 흔들림에 예민해서, speed_window 를 주면 그 긴 창으로 기울기만 따로 구한다
    (위치 p_now 는 window 를 그대로 쓴다). 기울기의 표준오차도 같이 구해 속도가 잡음보다 큰지 판단하는 데 쓴다.

    Args:
        cam: 카메라 모델 (cx, fx 사용).
        window: 최근 창의 관측들.
        expansion: fit_expansion 결과 (y_now, slope_y 사용).
        dim: 크기 치수. expansion 과 같은 값을 넘긴다.
        cfg: FeatureConfig (min_obs 사용).
        speed_window: 기울기(좌우 속도)에만 쓸 관측들 (window 를 포함하고 더 길다). None 이면 window.

    Returns:
        (LateralFit, 추가할 품질 플래그 목록)
    """
    flags: List[str] = []
    last = window[-1]
    usable, biased = _usable_lateral(window, cfg.min_obs)
    if biased:
        flags.append("bearing_biased")
    ts = [o.t - last.t for o in usable]
    ws = [o.weight for o in usable]
    tans = [tan_bearing(cam, bbox_center_x(o.bbox)) for o in usable]

    y_now, slope_y = expansion.y_now, expansion.slope_y
    if y_now is not None and slope_y is not None and dim is not None:
        fit_p = weighted_linear_fit(ts, [tn / bbox_scale(o.bbox, dim) for tn, o in zip(tans, usable)], ws)
        if fit_p is not None:
            p_now, slope, slope_se = fit_p.at(0.0), fit_p.slope, fit_p.slope_se
            if speed_window is not None and len(speed_window) > len(window):
                long_usable, _ = _usable_lateral(speed_window, cfg.min_obs)
                fit_s = weighted_linear_fit(
                    [o.t - last.t for o in long_usable],
                    [tan_bearing(cam, bbox_center_x(o.bbox)) / bbox_scale(o.bbox, dim) for o in long_usable],
                    [o.weight for o in long_usable],
                )
                if fit_s is not None:
                    slope, slope_se = fit_s.slope, fit_s.slope_se
            tan_rate = (slope * y_now - p_now * slope_y) / (y_now * y_now)
            return LateralFit(p_now / y_now, tan_rate, p_now, slope, slope_se), flags

    fit_b = weighted_linear_fit(ts, tans, ws)
    if fit_b is None:  # 관측 1개: 마지막 bbox 중심의 방위각만 쓴다
        return LateralFit(tan_bearing(cam, bbox_center_x(last.bbox))), flags
    flags.append("lateral_approx")
    return LateralFit(fit_b.at(0.0), fit_b.slope), flags


def estimate_track_range(
    cam: CameraModel,
    window: Sequence[Observation],
    prior: ClassPrior,
    dim: Optional[str],
    y_now: Optional[float],
    cfg: FeatureConfig,
) -> Optional[FusedRange]:
    """트랙의 '지금' 거리를 두 방법으로 구해 합친다.

    ① 지면 기하 (prior.grounded 이고 마지막 bbox 하단이 잘리지 않았을 때)
       하단이 잘리지 않은 관측마다 D_ground(t) 를 구해 직선 회귀하고 지금 값을 쓴다.
       (등속이면 D 는 시간에 대해 직선이라 지연 없이 잡음만 줄어든다)
       상대 오차는 거리에 따라 커진다 (geometry.ground_range_rel_error).
    ② 물체 크기 (클래스 실제 높이 prior.height_m 이 있을 때)
       - dim == "height" 이고 y_now 가 있으면 회귀로 평활된 높이 1/y_now 를 쓴다.
       - 아니면 마지막 bbox 의 위·아래가 잘리지 않았고 min_scale_px 이상일 때 그 높이를 쓴다.
       상대 오차는 클래스 높이의 개체차 prior.rel_sigma.

    Args:
        cam: 카메라 모델.
        window: 최근 창의 관측들.
        prior: 투표로 정한 클래스의 사전정보.
        dim: TTC 에 쓴 치수.
        y_now: fit_expansion 의 y_now (평활된 1/scale).
        cfg: FeatureConfig.

    Returns:
        geometry.fuse_ranges 결과 (FusedRange). 두 방법 모두 불가능하면 None.
    """
    last = window[-1]
    estimates: List[RangeEstimate] = []

    if prior.grounded and "bottom" not in last.borders:
        points = []
        for o in window:
            if "bottom" in o.borders:
                continue
            d = ground_range(cam, o.bbox[3])
            if d is not None:
                points.append((o.t - last.t, d, o.weight))
        if points and points[-1][0] == 0.0:  # 마지막 관측에서 지면 거리가 있어야 '지금' 값이 의미 있음
            fit = weighted_linear_fit([p[0] for p in points], [p[1] for p in points], [p[2] for p in points])
            d_ground = fit.at(0.0) if fit is not None else points[-1][1]
            if d_ground > 0:
                estimates.append(RangeEstimate(
                    "ground", d_ground, ground_range_rel_error(cam, d_ground, cfg.ground_angle_sigma_deg)))

    if prior.height_m:
        rel = max(prior.rel_sigma, 1e-3)
        if dim == "height" and y_now is not None:
            estimates.append(RangeEstimate("size", size_range(cam, 1.0 / y_now, prior.height_m), rel))
        elif not (_TOP_BOTTOM & set(last.borders)):
            h_last = bbox_height(last.bbox)
            if h_last >= cfg.min_scale_px:
                estimates.append(RangeEstimate("size", size_range(cam, h_last, prior.height_m), rel))

    return fuse_ranges(estimates, cfg.max_distance_m)


def classify_path(
    cam: CameraModel,
    corridor: CorridorConfig,
    bbox: Sequence[float],
    distance_m: Optional[float],
    lateral_m: Optional[float],
    lateral_speed_mps: Optional[float],
    lateral_at_contact_m: Optional[float],
    ttc_s: Optional[float],
    closing_speed_mps: Optional[float] = None,
    speed_min_mps: float = 1e-3,
    predictions_blocked: bool = False,
) -> PathDecision:
    """물체와 사용자 진행 통로의 관계를 판정한다 (한 프레임만 보고, 이전 판정은 기억하지 않는다).

    통로 = 좌우 |X| ≤ (통로 반폭 + 물체 반폭), 앞쪽 D ≤ max_range_m.

    판정 순서
        지금 통로 안
            ├ 접촉 시점에 통로 밖으로 나갈 것으로 예측(바깥으로 움직이는 중) → "leaving"
            └ 그 밖 → "in_path"
        지금 통로 밖
            ├ 접촉 시점에 통로 안으로 예측 → "entering"
            │   (옆에 있는 물체는 통로 쪽으로 speed_min_mps 보다 빠르게 움직여야 함)
            ├ 통로 쪽으로 speed_min_mps 보다 빠르게 움직여 horizon_s 이내(TTC 이전)에 통로 경계에 닿고,
            │   그때의 거리가 max_range_m 이내 → "crossing"  (거리 조건은 crossing_range_gate)
            └ 그 밖 → "clear"

    예측에 기대는 판정(leaving, entering, crossing)은 predictions_blocked 면 내지 않는다.
    관측이 너무 적거나 bbox 가 잘리거나 사용자가 빠르게 도는 중이면 호출하는 쪽에서 막는다.

    거리를 모르면 미터 단위 판정을 할 수 없으므로 화면 중앙 띠(±fallback_band_ratio × 화면 폭)에
    bbox 가 걸치면 "in_path", 아니면 "clear" 로 대신한다.

    Args:
        cam: 카메라 모델.
        corridor: 통로 설정.
        bbox: 마지막 관측 bbox (물체 폭 계산과 화면 중앙 띠 판정에 사용).
        distance_m: 지금 거리. None 이면 화면 중앙 띠로 판정.
        lateral_m: 지금 좌우 위치 X.
        lateral_speed_mps: 좌우 속도.
        lateral_at_contact_m: 접촉 시점 좌우 위치 (TTC 가 horizon_s 이내일 때만 값이 있음).
        ttc_s: TTC.
        closing_speed_mps: 접근 속도 (crossing 의 거리 조건에 사용, 모르면 0 으로 본다).
        speed_min_mps: 예측 기반 판정에 필요한 최소 좌우 속도 (이보다 느린 '움직임'은 잡음으로 본다).
        predictions_blocked: True 면 leaving / entering / crossing 을 내지 않는다.

    Returns:
        PathDecision (path 는 프레임마다 나온 원래 판정, 시간 필터 전).
    """
    x1, x2 = float(bbox[0]), float(bbox[2])
    if distance_m is None or lateral_m is None:
        inside = in_center_band(x1, x2, cam, corridor.fallback_band_ratio)
        return PathDecision("in_path" if inside else "clear", inside, None)

    obj_half = object_half_width_m(cam, bbox_width(bbox), distance_m)
    eff_half = corridor.half_width_m + obj_half
    inside = in_corridor(lateral_m, distance_m, obj_half, corridor)
    margin = abs(lateral_m) - eff_half
    in_contact = None if lateral_at_contact_m is None else abs(lateral_at_contact_m) <= eff_half

    speed = lateral_speed_mps
    moving_in = speed is not None and abs(speed) > speed_min_mps and lateral_m * speed < 0   # 통로 쪽으로
    moving_out = speed is not None and abs(speed) > speed_min_mps and lateral_m * speed > 0  # 통로 바깥쪽으로

    t_entry = None
    if not inside and abs(lateral_m) > eff_half and moving_in:
        t_entry = (abs(lateral_m) - eff_half) / abs(speed)
    crossing = (t_entry is not None and t_entry <= corridor.horizon_s and (ttc_s is None or t_entry <= ttc_s))
    if crossing and corridor.crossing_range_gate:
        # 통로에 닿을 때 물체가 max_range_m 안에 있어야 한다 (멀리서 가로지르는 물체는 넘어간다)
        crossing = distance_m - max(closing_speed_mps or 0.0, 0.0) * t_entry <= corridor.max_range_m

    predict = not predictions_blocked
    # 통로 밖 옆에 있는 물체는 통로 쪽으로 움직여야 entering 이다. 통로 폭 안이지만 멀리 있는 정면 물체는 예외.
    contact_ok = predict and in_contact and (abs(lateral_m) <= eff_half or moving_in)
    if inside:
        path = "leaving" if (predict and in_contact is False and moving_out) else "in_path"
    elif contact_ok:
        path = "entering"
    elif predict and crossing:
        path = "crossing"
    else:
        path = "clear"
    return PathDecision(path, inside, t_entry, margin)


def classify_motion(eps: Optional[float], approach_eps: float) -> str:
    """확장률로 앞뒤 움직임을 분류한다.

    Returns:
        "approaching"(ε > approach_eps) / "receding"(ε < −approach_eps) / "steady" / "unknown"(ε 없음)
    """
    if eps is None:
        return "unknown"
    if eps > approach_eps:
        return "approaching"
    if eps < -approach_eps:
        return "receding"
    return "steady"


def classify_lateral_motion(lateral_speed_mps: Optional[float], speed_eps: float) -> str:
    """좌우 속도로 횡이동을 분류한다.

    Returns:
        "left_to_right" / "right_to_left" (|속도| > speed_eps) / "none" / "unknown"(속도 없음)
    """
    if lateral_speed_mps is None:
        return "unknown"
    if lateral_speed_mps > speed_eps:
        return "left_to_right"
    if lateral_speed_mps < -speed_eps:
        return "right_to_left"
    return "none"


def exit_hint_from_borders(borders: Iterable[str]) -> str:
    """사라진 트랙의 마지막 bbox 가 닿아 있던 경계로 사라진 방향을 추정한다.

    우선순위: 아래 > 왼쪽 > 오른쪽 > 위.
    아래로 사라졌다면 사용자 바로 앞(발밑)까지 온 것이라 가장 중요하다.

    Returns:
        "exited_bottom" / "exited_left" / "exited_right" / "exited_top" /
        "missed"(경계에 닿지 않았는데 사라짐 = 가려짐 또는 검출 실패)
    """
    b = set(borders)
    for name in ("bottom", "left", "right", "top"):
        if name in b:
            return f"exited_{name}"
    return "missed"


def _field(det: Any, name: str, default: Any = None) -> Any:
    """검출 하나에서 필드를 꺼낸다. dict 와 속성 객체(detector.Detection 등)를 모두 받는다."""
    if isinstance(det, Mapping):
        return det.get(name, default)
    return getattr(det, name, default)


def _valid_bbox(bbox: Any) -> Optional[Tuple[float, float, float, float]]:
    """bbox 를 실수 4개 튜플로 바꾼다. 값이 유한하지 않거나 폭·높이가 0 이하이면 None."""
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# 본체
# ---------------------------------------------------------------------------
class HazardFeatureExtractor:
    """track_id 별 관측 기록을 보관하고, 프레임마다 모든 트랙의 지표를 계산한다.

    카메라 각도(CameraRotation)를 주면 걸음 흔들림을 뺀 기준 방향에서 계산하고, 주지 않으면 관측 그대로 계산한다.
    판정은 시간 필터(PathFilter)를 거쳐 안정화된다.

    사용법:
        extractor = HazardFeatureExtractor(CameraModel(640, 480))
        for frame in stream:
            features = extractor.update(frame_index, timestamp, detections_with_track_id, camera_rotation)
    """

    def __init__(
        self,
        camera: CameraModel,
        corridor: Optional[CorridorConfig] = None,
        features: Optional[FeatureConfig] = None,
        class_priors: Optional[Dict[str, ClassPrior]] = None,
        gait: Optional[GaitConfig] = None,
        path_filter: Optional[PathFilterConfig] = None,
    ) -> None:
        """설정을 받아 빈 기록으로 시작한다.

        Args:
            camera: 카메라 모델 (영상 해상도가 바뀌면 새로 만들어야 한다).
            corridor: 통로 설정. None 이면 기본값.
            features: 특징 계산 설정. None 이면 기본값.
            class_priors: 클래스 사전정보 표. None 이면 config.CLASS_PRIORS.
                키는 normalize_class_name 으로 표기를 통일해 저장한다.
            gait: 걸음 흔들림을 뺀 기준 방향 추정 설정. None 이면 기본값. (카메라 각도가 있을 때만 쓴다)
            path_filter: 판정 시간 필터 설정. None 이면 기본값.
        """
        self.camera = camera
        self.corridor = corridor or CorridorConfig()
        self.cfg = features or FeatureConfig()
        self._priors = None if class_priors is None else {
            normalize_class_name(k): v for k, v in class_priors.items()}
        self._gait = GaitReference(gait)
        filter_cfg = path_filter or PathFilterConfig()
        self._filter: Optional[PathFilter] = PathFilter(filter_cfg) if filter_cfg.enabled else None
        self._history: Dict[int, Deque[Observation]] = {}
        self._first_seen: Dict[int, float] = {}
        self._last_timestamp: Optional[float] = None
        # 프레임 번호 → (시각, 그 순간의 기준 방향). 카메라 각도가 있던 프레임만 들어 있다.
        self._references: Dict[int, Tuple[float, ReferenceState]] = {}
        self._widths: Dict[int, float] = {}                      # 트랙별 실제 폭(m). 가까워져 거리를 못 잴 때 쓴다
        # 트랙별 (시각, 접근 속도, 거리): 마지막으로 믿을 만했던 값
        self._closings: Dict[int, Tuple[float, float, float]] = {}

    def reset(self) -> None:
        """모든 트랙 기록을 지운다 (새 스트림 시작, 추적기 초기화와 함께 호출)."""
        self._history.clear()
        self._first_seen.clear()
        self._widths.clear()
        self._closings.clear()
        self._last_timestamp = None
        self._references.clear()
        self._gait.reset()
        if self._filter is not None:
            self._filter.reset()

    @property
    def track_ids(self) -> List[int]:
        """현재 기록을 보관 중인 track_id 목록 (오름차순)."""
        return sorted(self._history)

    def update(self, frame_index: int, timestamp: float, detections: Iterable[Any],
               camera_rotation: Optional[CameraRotation] = None) -> List[TrackFeatures]:
        """한 프레임의 검출을 기록하고, 계산 대상 트랙 전체의 지표를 돌려준다.

        Args:
            frame_index: 프레임 번호.
            timestamp: 프레임 촬영 시각(초). 단조 증가해야 한다.
                이전 프레임보다 작으면(시계가 되돌아감) 기록을 모두 지우고 새로 시작한다.
            detections: 검출 목록. 각 원소는 dict 또는 속성 객체이며
                track_id, class_id, class_name, confidence, bbox 를 가진다.
                track_id 가 None 인 검출은 기록하지 않는다.
            camera_rotation: 이 프레임의 카메라 각도. 있으면 걸음 흔들림을 빼고 계산한다.
                None 이면 (흔들림 보정 없이) 관측 그대로 계산한다.

        Returns:
            TrackFeatures 목록 (track_id 오름차순). 포함 대상:
            - 이번 프레임에 보인 트랙 (status = "tracked")
            - 안 보이지만 마지막 관측 후 lost_ttl_s 이내인 트랙 (status = "lost")
        """
        timestamp = float(timestamp)
        frame_index = int(frame_index)
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            self.reset()
        self._last_timestamp = timestamp

        angles = None
        if camera_rotation is not None:
            # 각도를 새로 재지 못한 프레임(ok=False)은 이전 기준 방향을 이어 쓴다 (첫 프레임은 그 값에서 시작)
            fresh = camera_rotation.ok or self._gait.started is False
            state = self._gait.update(timestamp, camera_rotation) if fresh else self._gait.state
            angles = camera_rotation.as_tuple()
            self._references[frame_index] = (timestamp, state)
        seen = self._record(frame_index, timestamp, detections, angles)
        self._prune(timestamp)

        results: List[TrackFeatures] = []
        for tid in sorted(self._history):
            history = self._history[tid]
            seen_now = tid in seen
            if not seen_now and timestamp - history[-1].t > self.cfg.lost_ttl_s:
                continue
            results.append(self.compute_track(tid, history, frame_index, seen_now, timestamp))
        return results

    def _record(self, frame_index: int, timestamp: float, detections: Iterable[Any],
                angles: Optional[Tuple[float, float, float]] = None) -> Set[int]:
        """track_id 가 있는 검출을 트랙별 기록에 관측으로 추가한다.

        angles 는 이 프레임의 카메라 각도 (yaw, pitch, roll) 로 관측마다 같이 저장한다.

        - 같은 프레임에 같은 track_id 가 여러 번 있으면 신뢰도가 가장 높은 것만 쓴다.
        - 같은 시각의 관측이 이미 있으면(같은 프레임을 다시 넣은 경우) 덧붙이지 않고 바꿔 넣는다.
        - bbox 가 잘못된(폭·높이 0 이하, NaN) 검출은 건너뛴다.
        - 트랙당 최대 max_obs 개만 보관한다 (오래된 것부터 버림).

        Returns:
            이번 프레임에 관측된 track_id 집합.
        """
        best: Dict[int, Tuple[float, Any, Tuple[float, float, float, float]]] = {}
        for det in detections:
            tid = _field(det, "track_id")
            bbox = _valid_bbox(_field(det, "bbox"))
            if tid is None or bbox is None:
                continue
            conf = float(_field(det, "confidence", 1.0))
            if int(tid) not in best or conf > best[int(tid)][0]:
                best[int(tid)] = (conf, det, bbox)

        cam, margin = self.camera, self.cfg.border_margin_px
        for tid, (conf, det, bbox) in best.items():
            obs = Observation(
                t=timestamp,
                frame_index=frame_index,
                bbox=bbox,
                confidence=conf,
                class_id=int(_field(det, "class_id", -1)),
                class_name=str(_field(det, "class_name", "")),
                borders=touching_borders(bbox, cam.image_width, cam.image_height, margin),
                camera=angles,
            )
            history = self._history.setdefault(tid, deque(maxlen=self.cfg.max_obs))
            if history and history[-1].t >= timestamp:
                history.pop()
            history.append(obs)
            self._first_seen.setdefault(tid, timestamp)
        return set(best)

    def _prune(self, timestamp: float) -> None:
        """마지막 관측 후 history_ttl_s 가 지난 트랙의 기록을 지운다 (메모리 관리)."""
        expired = [tid for tid, h in self._history.items() if timestamp - h[-1].t > self.cfg.history_ttl_s]
        for tid in expired:
            del self._history[tid]
            self._first_seen.pop(tid, None)
            self._widths.pop(tid, None)
            self._closings.pop(tid, None)
        if self._filter is not None and expired:
            self._filter.forget(self._history.keys())
        # 기준 방향은 관측 창(좌우 속도 창)보다 오래 된 것을 지운다. 여유로 1초 더 둔다.
        limit = timestamp - max(self.cfg.lateral_speed_window_s, self.cfg.window_s, self.cfg.lost_ttl_s) - 1.0
        for idx in [i for i, (t, _) in self._references.items() if t < limit]:
            del self._references[idx]

    def compute_track(
        self, track_id: int, history: Sequence[Observation], frame_index: int, seen_now: bool,
        timestamp: Optional[float] = None,
    ) -> TrackFeatures:
        """트랙 하나의 지표를 모두 계산한다.

        계산 순서
            0. 카메라 각도가 있으면 모든 관측을 '지금의 기준 방향'에서 본 bbox 로 옮긴다 (걸음 흔들림 제거)
            1. 최근 window_s 초의 관측만 고른다 (창). 좌우 속도만 lateral_speed_window_s 초 창을 쓴다
            2. 클래스 투표 → 사전정보(실제 높이, 범주, 지면 접지 여부)
            3. 크기 치수 선택 → y = 1/scale 회귀 → 확장률 ε, TTC
            4. p = tanφ / scale 회귀 → 지금 방위각, 방위각 변화율
            5. 지면 기하 + 물체 크기 → 지금 거리
            6. 거리 × 영상 변화율 → 접근 속도, 좌우 속도, 접촉 시점 좌우 위치
            7. 경로 판정 (품질이 나쁘거나 사용자가 빠르게 도는 중이면 예측 판정을 막음) → 시간 필터
               → 움직임 분류, 사라진 방향, 품질 플래그

        Args:
            track_id: 트랙 ID.
            history: 이 트랙의 관측 기록 (시간순).
            frame_index: 현재 프레임 번호 (frames_since_seen 계산용).
            seen_now: 이번 프레임에 관측되었는지.
            timestamp: 이번 프레임 시각 (판정 시간 필터에 사용). None 이면 마지막 관측 시각.

        Returns:
            TrackFeatures.
        """
        cfg, cam = self.cfg, self.camera
        raw_last = history[-1]
        reference = self._reference_for(raw_last.frame_index)
        view = self._stabilized_view(history, reference)
        last = view[-1]
        window = window_observations(view, cfg.window_s)
        flags: List[str] = []

        class_id, class_name = vote_class(window)
        prior = get_class_prior(class_name, self._priors)
        if any(o.borders for o in window):
            flags.append("truncated")
        if len(window) < cfg.reliable_min_obs:
            flags.append("few_obs")

        # 3. 확장률 / TTC
        dim = choose_scale_dim(window)
        if dim is None:
            flags.append("scale_unavailable")
        expansion, new_flags = fit_expansion(window, dim, cfg)
        flags += new_flags

        # 4. 방위각 (속도는 더 긴 창)
        lateral, new_flags = fit_lateral(cam, window, expansion, dim, cfg,
                                         self._lateral_speed_window(view, window, dim))
        flags += new_flags

        # 5. 거리 (직접 잴 수 없으면 근사: 바로 앞까지 와서 발이 화면 아래로 잘린 물체 등)
        now = raw_last.t if timestamp is None else timestamp
        rng = estimate_track_range(cam, window, prior, dim, expansion.y_now, cfg)
        approx = False
        if rng is None:
            rng = self._approx_range(track_id, last, prior, dim, expansion.y_now, now)
            approx = rng is not None
            flags.append("approx_distance" if approx else "no_distance")
        elif seen_now and len(window) >= cfg.reliable_min_obs:
            self._remember_width(track_id, last, rng.distance_m)
        if rng is not None and rng.inconsistent:
            flags.append("distance_inconsistent")
        dist = rng.distance_m if rng is not None else None

        # 6. 미터 단위 운동량: 거리 하나로 스케일만 정하고 나머지는 영상 변화율로 계산
        eps, ttc = expansion.eps, expansion.ttc
        lateral_m = closing = lat_speed = lat_contact = lat_speed_se = None
        if dist is not None:
            lateral_m = dist * lateral.tan_now
            if eps is not None:
                closing = dist * eps
            if lateral.p_now is not None and expansion.y_now is not None:
                k = dist / expansion.y_now          # p → X 변환 계수 (X = p · k)
                lat_speed = lateral.slope_p * k
                if lateral.slope_se is not None:
                    lat_speed_se = lateral.slope_se * k
                if ttc is not None and ttc <= self.corridor.horizon_s:
                    lat_contact = (lateral.p_now + lateral.slope_p * ttc) * k
            elif lateral.tan_rate is not None:
                lat_speed = dist * lateral.tan_rate  # 근사: 거리 변화 무시
        # 이어 간(coast) 거리는 잰 값이 아니므로 다시 기억하지 않는다
        trusted = len(window) >= cfg.reliable_min_obs and seen_now and not (approx and rng.source == "coast")
        closing, held = self._hold_closing(track_id, now, closing, dist, trusted)
        if held:
            flags.append("speed_held")

        # 7. 경로 판정 / 분류 / 품질
        mean_conf = sum(o.confidence for o in window) / len(window)
        if mean_conf < cfg.low_confidence:
            flags.append("low_confidence")
        turn_rate = None if reference is None else reference.turn_rate_dps
        if cfg.turn_gate_dps > 0 and turn_rate is not None and abs(turn_rate) > cfg.turn_gate_dps:
            flags.append("turning")
        speed_min = max(1e-3, cfg.lateral_speed_eps)
        if cfg.lateral_speed_z > 0 and lat_speed_se is not None:
            speed_min = max(speed_min, cfg.lateral_speed_z * lat_speed_se)
        decision = classify_path(
            cam, self.corridor, last.bbox, dist, lateral_m, lat_speed, lat_contact, ttc, closing,
            speed_min_mps=speed_min, predictions_blocked=bool(set(flags) & set(cfg.path_block_flags)))
        if approx:
            # 근사 거리만으로는 통로 판정이 치우칠 수 있어, 거리를 모를 때와 같이 화면 중앙 띠로 판정한다.
            # 자기 폭으로 구한 거리는 비교적 정확하므로 미터 단위 판정도 함께 본다 (둘 중 하나라도 통로 안이면 in_path).
            band = classify_path(cam, self.corridor, last.bbox, None, None, None, None, None)
            if rng.source != "width" or band.path == "in_path":
                decision = band
        path = decision.path
        if self._filter is not None:
            if seen_now:
                path = self._filter.update(track_id, now, decision.path, decision.outside_margin_m)
            else:
                path = self._filter.get(track_id) or path
        bearing_rate = None
        if lateral.tan_rate is not None:  # dφ/dt = d(tanφ)/dt · cos²φ
            bearing_rate = math.degrees(lateral.tan_rate / (1.0 + lateral.tan_now ** 2))

        return TrackFeatures(
            track_id=int(track_id),
            class_id=class_id,
            class_name=class_name,
            category=prior.category,
            status="tracked" if seen_now else "lost",
            frames_since_seen=frame_index - raw_last.frame_index,
            age_s=raw_last.t - self._first_seen.get(track_id, raw_last.t),
            n_obs=len(window),
            window_s=last.t - window[0].t,
            confidence_mean=mean_conf,
            bbox=raw_last.bbox,
            bearing_deg=bearing_deg(lateral.tan_now),
            bearing_rate_deg_s=bearing_rate,
            distance_m=dist,
            distance_source=rng.source if rng is not None else None,
            distance_rel_err=rng.rel_err if rng is not None else None,
            lateral_m=lateral_m,
            expansion_rate_per_s=eps,
            ttc_s=ttc,
            ttc_fit_r2=expansion.r2,
            scale_dim=dim,
            closing_speed_mps=closing,
            lateral_speed_mps=lat_speed,
            lateral_at_contact_m=lat_contact,
            time_to_corridor_entry_s=decision.time_to_entry_s,
            in_corridor=decision.in_corridor,
            path=path,
            motion=classify_motion(eps, cfg.approach_eps),
            lateral_motion=classify_lateral_motion(lat_speed, cfg.lateral_speed_eps),
            exit_hint=None if seen_now else exit_hint_from_borders(raw_last.borders),
            flags=flags,
            path_raw=decision.path,
            stabilized=reference is not None and all(o.camera is not None for o in window),
            turn_rate_dps=turn_rate,
        )

    # ------------------------------------------------------------------ 바로 앞 물체 (거리·속도를 직접 못 잴 때)
    def _remember_width(self, track_id: int, last: Observation, distance_m: float) -> None:
        """거리를 잴 수 있을 때 물체의 실제 폭(m)을 기억해 둔다: W = w_px · D / fx (좌우로 잘린 bbox 는 제외)."""
        if _LEFT_RIGHT & set(last.borders):
            return
        width = bbox_width(last.bbox) * distance_m / self.camera.fx
        old = self._widths.get(track_id)
        self._widths[track_id] = width if old is None else old + self.cfg.width_memory_rate * (width - old)

    def _approx_range(self, track_id: int, last: Observation, prior: ClassPrior, dim: Optional[str],
                      y_now: Optional[float], now: float) -> Optional[FusedRange]:
        """거리를 직접 잴 수 없을 때의 근사 거리. 근사할 근거도 없으면 None.

        물체가 바로 앞까지 오면 발(bbox 하단)이 화면 아래로 잘려 지면 기하와 키 기반 거리를 쓸 수 없다.
        가장 위험한 순간에 거리가 사라지지 않도록 다음 근거를 쓴다 (①이 없으면 ②, 그리고 ③을 넘지 않게).
            ① 폭 "width": 앞서 기억해 둔 이 물체의 실제 폭(없으면 클래스 평균 폭) W 로 D = fx · W / w_px
               (좌우가 잘리지 않았을 때)
            ② 이어 가기 "coast": 화면 정면에 걸친 물체가 다가오던 중이면 마지막 거리에서 접근 속도만큼 줄인다
               (speed_hold_s 초까지. 옆을 지나가는 물체는 눈앞으로 오는 것이 아니므로 쓰지 않는다)
            ③ 상한 "near_bound": 바닥에 닿은 물체의 하단이 화면 아래로 잘렸으면, 발은 화면 맨 아래 행의 바닥보다
               가깝다. 다른 근거가 없으면 실제보다 멀게 나올 수 있다.
        """
        cam, cfg = self.camera, self.cfg
        estimate: Optional[Tuple[float, float, str]] = None
        width_m = self._widths.get(track_id, prior.width_m)
        memory = self._closings.get(track_id)
        if width_m is not None and not (_LEFT_RIGHT & set(last.borders)):
            width_px = 1.0 / y_now if dim == "width" and y_now else bbox_width(last.bbox)
            estimate = (cam.fx * width_m / width_px, 0.3, "width")
        elif memory is not None and memory[1] > 0.0 and last.bbox[0] <= cam.cx <= last.bbox[2]:
            elapsed = min(max(now - memory[0], 0.0), cfg.speed_hold_s)
            estimate = (memory[2] - memory[1] * elapsed, 0.3, "coast")
        if prior.grounded and "bottom" in last.borders:
            bound = ground_range(cam, last.bbox[3])
            if bound is not None and (estimate is None or bound < estimate[0]):
                estimate = (bound, 0.5, "near_bound")
        if estimate is None:
            return None
        distance, rel_err, source = estimate
        return FusedRange(min(max(distance, cfg.min_distance_m), cfg.max_distance_m), rel_err, source, False)

    def _hold_closing(self, track_id: int, now: float, closing: Optional[float], distance: Optional[float],
                      trusted: bool) -> Tuple[Optional[float], bool]:
        """접근 속도를 계산할 수 없으면 speed_hold_s 초 동안 마지막 값을 이어 쓴다.

        빠르게 다가온 물체가 화면을 가득 채워 크기 변화를 못 재게 되어도 속도가 사라지지 않게 한다.

        Args:
            track_id, now: 트랙 번호와 이번 프레임 시각.
            closing, distance: 이번 프레임의 접근 속도와 거리 (모르면 None).
            trusted: 이번 값을 기억해 둘 만한지 (관측이 충분한 값만 기억한다).

        Returns:
            (접근 속도 또는 None, 이전 값을 이어 쓴 것인지)
        """
        if closing is not None and distance is not None:
            if trusted:
                self._closings[track_id] = (now, closing, distance)
            return closing, False
        last = self._closings.get(track_id)
        if last is not None and 0.0 <= now - last[0] <= self.cfg.speed_hold_s:
            return last[1], True
        return None, False

    # ------------------------------------------------------------------ 흔들림 보정
    def _reference_for(self, frame_index: int) -> Optional[ReferenceState]:
        """그 프레임의 걷는 방향(기준 각도). 카메라 각도가 없던 프레임이면 None."""
        entry = self._references.get(frame_index)
        return None if entry is None else entry[1]

    def _stabilized_view(self, history: Sequence[Observation],
                         reference: Optional[ReferenceState]) -> List[Observation]:
        """관측들을 기준 방향에서 본 bbox 로 옮긴 사본을 만든다. 카메라 각도를 모르는 관측이 있으면 그대로 돌려준다.

        카메라 각도는 트랙마다 같은 기준점(스트림 시작)에서 잰 값이라, 관측 시점과 기준 방향의 각도 차이만큼
        bbox 를 옮기면 걸음 흔들림과 회전이 빠진다.
        """
        if reference is None:
            return list(history)
        # 지표는 최근 window_s(좌우 속도는 lateral_speed_window_s) 안의 관측만 쓴다. 더 오래된 관측은 옮기지 않는다.
        span = max(self.cfg.window_s, self.cfg.lateral_speed_window_s) + 1e-6
        recent = window_observations(history, span)
        if any(o.camera is None for o in recent):
            return recent
        yaw, pitch, roll = reference.angles()
        return [replace(o, bbox=rotate_bbox(self.camera, o.bbox, o.camera[0] - yaw, o.camera[1] - pitch,
                                            o.camera[2] - roll)) for o in recent]

    def _lateral_speed_window(self, view: Sequence[Observation], window: Sequence[Observation],
                              dim: Optional[str]) -> Optional[List[Observation]]:
        """좌우 속도(기울기)에만 쓸 더 긴 관측 창을 만든다. 더 길지 않으면 None.

        창 앞쪽(더 오래된 부분)에서는 크기 치수가 잘린 관측을 뺀다 (창 안의 관측은 그대로 둔다).
        """
        if self.cfg.lateral_speed_window_s <= self.cfg.window_s + 1e-9:
            return None
        long_window = window_observations(view, self.cfg.lateral_speed_window_s)
        bad = _TOP_BOTTOM if dim == "height" else _LEFT_RIGHT
        older = [o for o in long_window if o.t < window[0].t - 1e-9 and not (bad & set(o.borders))]
        return older + list(window) if older else None

