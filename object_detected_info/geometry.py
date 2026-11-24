"""
geometry.py — 카메라 기하: 화면 좌표를 방향·거리·통로 판정으로 바꾸는 함수들.

좌표계 (카메라 기준)
    X: 오른쪽 (+), Z: 앞쪽 (+), 화면 u: 오른쪽 (+), 화면 v: 아래쪽 (+)
    bbox = [x1, y1, x2, y2] (원본 해상도 픽셀)

거리 추정 두 가지를 '불확실도 가중'으로 합친다.
    ① 지면 기하: bbox 하단(땅에 닿는 점)의 화면 높이 + 카메라 높이·기울기 → 거리
    ② 물체 크기: 클래스 평균 높이(사람 1.65 m 등) / bbox 높이(px) × 초점거리 → 거리
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

from .config import CameraModel, CorridorConfig

BORDER_NAMES = ("left", "top", "right", "bottom")
BBox = Tuple[float, float, float, float]


# ---------------------------------------------------------------------------
# bbox 기본 계산
# ---------------------------------------------------------------------------
def bbox_center_x(bbox: Sequence[float]) -> float:
    """bbox 의 가로 중앙 좌표 u = (x1 + x2) / 2 (방위각 계산에 사용)."""
    return 0.5 * (float(bbox[0]) + float(bbox[2]))


def bbox_width(bbox: Sequence[float]) -> float:
    """bbox 너비 (px)."""
    return float(bbox[2]) - float(bbox[0])


def bbox_height(bbox: Sequence[float]) -> float:
    """bbox 높이 (px)."""
    return float(bbox[3]) - float(bbox[1])


def bbox_scale(bbox: Sequence[float], dim: str) -> float:
    """TTC 계산에 쓸 bbox 크기를 고른 치수로 돌려준다.

    Args:
        bbox: [x1, y1, x2, y2]
        dim: "height" 또는 "width".
            사람처럼 세로로 긴 물체는 걸을 때 팔 때문에 너비가 흔들리므로 높이를 우선 쓰고,
            위·아래가 화면에서 잘리면 너비를 쓴다 (features.choose_scale_dim 참고).
    """
    return bbox_height(bbox) if dim == "height" else bbox_width(bbox)


def touching_borders(
    bbox: Sequence[float], image_width: int, image_height: int, margin_px: float = 2.0
) -> Tuple[str, ...]:
    """bbox 가 화면 경계에 닿았는지(= 물체가 화면 밖으로 잘렸는지) 검사한다.

    잘린 bbox 는 크기·중심이 실제 물체와 다르다.
    - 위/아래가 잘리면 높이가 줄어들어 TTC·크기 거리 추정이 틀린다.
    - 좌/우가 잘리면 중심이 치우쳐 방위각이 틀린다.
    그래서 특징 계산에서 어느 변이 잘렸는지에 따라 쓰는 값을 바꾼다.

    Args:
        bbox: [x1, y1, x2, y2]
        image_width, image_height: 화면 크기 (px)
        margin_px: 경계에서 이 거리 이내면 닿은 것으로 본다.

    Returns:
        닿은 변의 이름들. 예: ("right",), ("left", "bottom"), 안 닿았으면 ().
    """
    x1, y1, x2, y2 = (float(v) for v in bbox)
    hits = (x1 <= margin_px, y1 <= margin_px,
            x2 >= image_width - margin_px, y2 >= image_height - margin_px)
    return tuple(name for name, hit in zip(BORDER_NAMES, hits) if hit)


# ---------------------------------------------------------------------------
# 방향
# ---------------------------------------------------------------------------
def tan_bearing(cam: CameraModel, u: float) -> float:
    """화면 가로 좌표 u 의 방위각 탄젠트 tanφ = (u − cx) / fx 를 구한다.

    방위각 φ 는 카메라 정면(광축)에서 오른쪽으로 벌어진 각도다.
    좌우 위치는 X = Z · tanφ (Z: 앞쪽 거리) 이므로, 거리를 모르는 상태에서도
    tanφ 는 화면에서 바로 측정할 수 있다.
    """
    return (float(u) - cam.cx) / cam.fx


def bearing_deg(tan_phi: float) -> float:
    """tanφ 를 각도(도)로 바꾼다. 0 = 정면, + = 오른쪽, − = 왼쪽."""
    return math.degrees(math.atan(tan_phi))


def rotate_bbox(cam: CameraModel, bbox: Sequence[float], d_yaw: float, d_pitch: float, d_roll: float = 0.0) -> BBox:
    """카메라 자세가 달랐을 때의 bbox 를 다른 카메라 자세에서 본 위치로 옮긴다 (각도만 바꾸는 순수 회전).

    관측 시점의 카메라 각도가 기준 각도보다 (d_yaw, d_pitch, d_roll) 만큼 더 돌아가 있었다면,
    그 관측을 기준 자세에서 본 것처럼 bbox 를 반대 방향으로 옮긴다.
    카메라 중심 이동(걸음의 위아래·좌우 흔들림)은 보정하지 않으므로 카메라 중심이 거의 같은
    먼 물체에 정확하고, 가까운 물체에는 근사다.

    Args:
        cam: 카메라 모델 (cx, cy, fx, fy).
        bbox: [x1, y1, x2, y2] (관측한 화면 좌표, px).
        d_yaw: 관측 때 카메라가 기준보다 오른쪽(+)으로 돌아 있던 각도(rad). 정지 물체는 왼쪽으로 보였으므로
            기준 자세로 옮길 때 오른쪽(+)으로 옮긴다.
        d_pitch: 관측 때 카메라가 기준보다 아래(+)로 숙인 각도(rad). 정지 물체는 위로 보였으므로 아래(+)로 옮긴다.
        d_roll: 관측 때 영상 내용이 기준보다 화면에서 시계 방향(+)으로 기울어 있던 각도(rad).
            기준 자세로 옮길 때는 반시계 방향으로 되돌린다.

    Returns:
        옮긴 bbox. 폭·높이는 (큰 각도에서는 아주 조금 달라지는) 화면 밖으로 나갈 수 있다.
    """
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if d_roll:
        # 화면이 (관측 때) 기준보다 d_roll 만큼 시계 방향으로 기울어 있었으므로 반시계 방향으로 돌려 기준 자세로 옮긴다.
        # 박스 중심(가로)과 아래쪽 중심(세로)만 옮기고 크기는 그대로 둔다.
        w, h = x2 - x1, y2 - y1
        uc, vc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        c, sn = math.cos(d_roll), math.sin(d_roll)
        uc_r = cam.cx + c * (uc - cam.cx) + sn * (vc - cam.cy)
        vb_r = cam.cy - sn * (uc - cam.cx) + c * (y2 - cam.cy)
        x1, x2, y2 = uc_r - 0.5 * w, uc_r + 0.5 * w, vb_r
        y1 = y2 - h
    if d_yaw:
        x1 = cam.cx + cam.fx * math.tan(math.atan((x1 - cam.cx) / cam.fx) + d_yaw)
        x2 = cam.cx + cam.fx * math.tan(math.atan((x2 - cam.cx) / cam.fx) + d_yaw)
    if d_pitch:
        y1 = cam.cy + cam.fy * math.tan(math.atan((y1 - cam.cy) / cam.fy) + d_pitch)
        y2 = cam.cy + cam.fy * math.tan(math.atan((y2 - cam.cy) / cam.fy) + d_pitch)
    return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# 거리
# ---------------------------------------------------------------------------
def ground_range(cam: CameraModel, v_bottom: float, min_angle_deg: float = 1.0) -> Optional[float]:
    """bbox 하단(땅에 닿는 점)의 화면 높이로 수평 거리를 구한다 (평지 가정).

    카메라가 높이 H 에서 아래로 θ 만큼 숙여 있을 때, 화면 행 v 의 점이
    수평선 아래로 이루는 각 β = θ + atan((v − cy) / fy) 이고 거리 D = H / tan β 이다.

    Args:
        cam: 카메라 모델 (height_m, pitch_deg, fy, cy 사용).
        v_bottom: bbox 하단 y 좌표 (px).
        min_angle_deg: β 가 이 각도 이하(수평선 근처나 위)면 거리가 발산하므로 None.

    Returns:
        수평 거리(m) 또는 None.
    """
    beta = math.radians(cam.pitch_deg) + math.atan((float(v_bottom) - cam.cy) / cam.fy)
    if beta <= math.radians(min_angle_deg):
        return None
    return cam.height_m / math.tan(beta)


def ground_range_rel_error(cam: CameraModel, distance_m: float, pitch_sigma_deg: float) -> float:
    """지면 기하 거리의 상대 오차 δD/D 를 추정한다.

    D = H / tan β 를 β 로 미분하면 δD/D = 2·δβ / sin(2β) 이다.
    걸을 때 카메라가 위아래로 흔들리는 각도(δβ)가 같아도, 멀리 있을수록(β 가 작을수록)
    오차가 커진다. 예: δβ = 2°, H = 1.2 m 일 때 2 m 약 8 %, 5 m 약 15 %, 10 m 약 30 %.

    Args:
        cam: 카메라 모델 (height_m 사용).
        distance_m: 지면 기하로 구한 거리.
        pitch_sigma_deg: 기울기 흔들림 크기(도).

    Returns:
        상대 오차 (최대 1.0 으로 제한).
    """
    beta = math.atan2(cam.height_m, distance_m)
    return min(1.0, 2.0 * math.radians(pitch_sigma_deg) / max(math.sin(2.0 * beta), 1e-3))


def size_range(cam: CameraModel, height_px: float, real_height_m: float) -> float:
    """물체의 실제 높이와 bbox 높이로 거리를 구한다: Z = fy · H_real / h_px.

    사람 키처럼 개체마다 다른 값을 평균으로 쓰므로 클래스별 불확실도(ClassPrior.rel_sigma)가 따른다.
    """
    return cam.fy * real_height_m / float(height_px)


@dataclass(frozen=True)
class RangeEstimate:
    """거리 추정 하나.

    Attributes:
        source: "ground"(지면 기하) 또는 "size"(물체 크기).
        distance_m: 추정 거리(m).
        rel_err: 상대 오차 (예: 0.1 = ±10 %).
    """

    source: str
    distance_m: float
    rel_err: float


@dataclass(frozen=True)
class FusedRange:
    """여러 거리 추정을 합친 결과.

    Attributes:
        distance_m: 최종 거리(m).
        rel_err: 합친 뒤의 상대 오차.
        source: "ground" / "size" / "fused"(둘을 합침).
        inconsistent: 두 추정이 서로의 오차 범위(2σ)를 넘게 어긋나면 True.
            카메라 높이·기울기 설정이 틀렸거나 물체 크기가 평균과 많이 다를 때 생긴다.
    """

    distance_m: float
    rel_err: float
    source: str
    inconsistent: bool


def fuse_ranges(estimates: Iterable[RangeEstimate], max_distance_m: float = 30.0) -> Optional[FusedRange]:
    """거리 추정들을 로그 영역에서 역분산 가중 평균으로 합친다.

    거리 오차는 곱셈형(± %)이라 log D 에서 평균을 낸다.
        w_i = 1 / rel_err_i²,  log D = Σ w_i·log D_i / Σ w_i,  rel_err = 1 / √Σ w_i

    Args:
        estimates: RangeEstimate 들 (0~2개).
        max_distance_m: 결과 거리의 상한.

    Returns:
        FusedRange. 추정이 하나도 없으면 None.
    """
    ests = [e for e in estimates if e.distance_m > 0]
    if not ests:
        return None
    if len(ests) == 1:
        e = ests[0]
        return FusedRange(min(e.distance_m, max_distance_m), e.rel_err, e.source, False)
    weights = [1.0 / max(e.rel_err, 1e-3) ** 2 for e in ests]
    wsum = sum(weights)
    log_d = sum(w * math.log(e.distance_m) for w, e in zip(weights, ests)) / wsum
    a, b = ests[0], ests[1]
    inconsistent = abs(math.log(a.distance_m / b.distance_m)) > 2.0 * math.hypot(a.rel_err, b.rel_err)
    return FusedRange(min(math.exp(log_d), max_distance_m), 1.0 / math.sqrt(wsum), "fused", inconsistent)


# ---------------------------------------------------------------------------
# 통로 판정
# ---------------------------------------------------------------------------
def object_half_width_m(cam: CameraModel, width_px: float, distance_m: float) -> float:
    """bbox 너비(px)를 거리 기준 실제 반폭(m)으로 바꾼다: (w_px / 2) / fx × D.

    통로 판정 때 물체 중심만 보면 폭이 넓은 물체(차 등)의 가장자리가 통로에 걸치는 경우를 놓치므로,
    통로 반폭에 물체 반폭을 더해 판정한다.
    """
    return 0.5 * float(width_px) / cam.fx * float(distance_m)


def in_corridor(
    lateral_m: float, distance_m: float, obj_half_width_m: float, corridor: CorridorConfig
) -> bool:
    """물체가 '지금' 사용자 진행 통로 안에 있는지 판정한다.

    조건: |X| ≤ 통로 반폭 + 물체 반폭  그리고  D ≤ 최대 거리
    (물체 가장자리가 통로에 조금이라도 걸치면 안으로 본다)

    Args:
        lateral_m: 좌우 위치 X (m).
        distance_m: 앞쪽 거리 D (m).
        obj_half_width_m: 물체 반폭 (m).
        corridor: 통로 설정.
    """
    return abs(lateral_m) <= corridor.half_width_m + obj_half_width_m and distance_m <= corridor.max_range_m


def in_center_band(x1: float, x2: float, cam: CameraModel, band_ratio: float) -> bool:
    """거리를 모를 때 쓰는 대체 판정: bbox 가 화면 중앙 띠에 걸치는지.

    띠 = 화면 중앙 ± (band_ratio × 화면 폭). 기본 0.25 면 가운데 50 % 영역이다.
    """
    band = band_ratio * cam.image_width
    return float(x2) >= cam.cx - band and float(x1) <= cam.cx + band
