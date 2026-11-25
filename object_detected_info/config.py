"""
config.py — 영상 인식 파트 전체에서 쓰는 설정값과 클래스 사전정보.

모든 수치는 지금까지 정한 기본값이다. 실제 카메라와 환경에 맞게 바꿀 수 있도록 dataclass 로 묶었다.

- CameraModel     : 카메라 내부 파라미터(fx, fy, cx, cy)와 장착 상태(높이, 숙인 각도)
- CorridorConfig  : 사용자 진행 통로(정면 경로)의 크기와 예측 시간
- FeatureConfig   : 트랙 특징(TTC 등) 계산 창 길이, 임계값, 신뢰 판단 기준, 예측 판정을 막는 조건
- GaitConfig      : 걸음 흔들림을 뺀 '걷는 방향' 추정(칼만 필터)
- PathFilterConfig: 판정이 깜빡이지 않도록 하는 시간 필터
- TrackerConfig   : ByteTrack 방식 추적기의 임계값
- DetectorConfig  : YOLO 검출기 설정
- OutputConfig    : 위험도 분석 파트로 넘길 tracking_data 설정(넘길 클래스, 접근 속도를 모를 때의 값)
- ClassPrior      : 클래스별 실제 높이·불확실도·범주·지면 접지 여부 (CLASS_PRIORS)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# 카메라
# ---------------------------------------------------------------------------
@dataclass
class CameraModel:
    """핀홀 카메라 모델 + 평지 가정에 필요한 값들.

    거리(m)를 추정할 때만 쓰인다. TTC(충돌까지 남은 시간)는 bbox 크기 변화만으로 계산하므로
    이 값들이 조금 틀려도 TTC 자체는 영향을 거의 받지 않는다.

    Attributes:
        image_width, image_height: 원본 영상 해상도(px). bbox 좌표도 이 해상도 기준이어야 한다.
        hfov_deg: 수평 화각(도). fx 를 모를 때 fx = (W/2) / tan(hfov/2) 로 계산하는 데 쓴다.
        height_m: 카메라의 지면 높이(m). 가슴 착용을 가정해 기본 1.2 m.
        pitch_deg: 카메라가 아래로 숙인 각도(도, 아래가 +). 기본 5도.
        fx, fy: 초점거리(px). 캘리브레이션 값이 있으면 직접 넣는다. 없으면 hfov 로 계산.
        cx, cy: 주점(px). 없으면 영상 중앙.
        calibrated: 캘리브레이션 값을 넣었으면 True (기록용).
    """

    image_width: int
    image_height: int
    hfov_deg: float = 70.0
    height_m: float = 1.2
    pitch_deg: float = 5.0
    fx: Optional[float] = None
    fy: Optional[float] = None
    cx: Optional[float] = None
    cy: Optional[float] = None
    calibrated: bool = False

    def __post_init__(self) -> None:
        """비어 있는 내부 파라미터를 채운다.

        - fx: 수평 화각으로부터 계산 (화면 절반 폭 / tan(화각의 절반))
        - fy: 정사각 픽셀을 가정해 fx 와 같게
        - cx, cy: 영상 중앙
        """
        if self.fx is None:
            self.fx = (self.image_width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)
        if self.fy is None:
            self.fy = self.fx
        if self.cx is None:
            self.cx = self.image_width / 2.0
        if self.cy is None:
            self.cy = self.image_height / 2.0

    def resized(self, image_width: int, image_height: int) -> CameraModel:
        """같은 카메라를 다른 해상도로 받을 때의 카메라 모델을 만든다.

        영상을 단순히 확대·축소한 경우(예: ESP32 설정을 VGA → QVGA 로 변경)를 가정해
        fx, cx 는 가로 배율, fy, cy 는 세로 배율만큼 바꾼다. 높이·기울기·화각은 그대로 둔다.

        Args:
            image_width, image_height: 새 해상도(px).

        Returns:
            새 CameraModel (원래 객체는 바꾸지 않음).
        """
        sx = image_width / float(self.image_width)
        sy = image_height / float(self.image_height)
        return CameraModel(
            image_width=int(image_width),
            image_height=int(image_height),
            hfov_deg=self.hfov_deg,
            height_m=self.height_m,
            pitch_deg=self.pitch_deg,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            calibrated=self.calibrated,
        )


# ---------------------------------------------------------------------------
# 진행 통로 / 특징 추출
# ---------------------------------------------------------------------------
@dataclass
class CorridorConfig:
    """사용자 진행 통로(정면 경로)의 정의.

    Attributes:
        half_width_m: 통로 반폭(m). 어깨폭의 절반(약 0.25 m)에 여유를 더한 값.
            흰지팡이 스윕 폭에 맞춰 조정한다. 물체 자신의 반폭은 판정할 때 따로 더한다.
        max_range_m: 이보다 먼 물체는 '지금 통로 안'으로 보지 않는다.
        horizon_s: 경로 예측 시간 지평(s). TTC 가 이보다 길면 접촉 시점 위치를 예측하지 않는다.
        fallback_band_ratio: 거리를 모를 때 화면 중앙 ±(비율 × 화면 폭)을 통로로 간주한다.
        crossing_range_gate: True 면 crossing 은 '통로에 닿을 때의 거리'가 max_range_m 이내일 때만 낸다.
            먼 물체는 카메라 흔들림 때문에 생기는 가짜 좌우 속도가 거리에 비례해 커져서,
            거리 제한이 없으면 crossing 이 쏟아진다.
    """

    half_width_m: float = 0.6
    max_range_m: float = 8.0
    horizon_s: float = 4.0
    fallback_band_ratio: float = 0.25
    crossing_range_gate: bool = True


# reliable=False 로 만드는 품질 플래그 (features.TrackFeatures.reliable 에서 사용)
UNRELIABLE_FLAGS = frozenset({
    "few_obs",            # 관측이 너무 적음 (기본 3번 미만)
    "scale_unavailable",  # bbox 가 위·아래와 좌·우 모두 잘려 크기 변화를 계산할 수 없음
    "small_bbox",         # bbox 가 너무 작아 크기 변화가 잡음에 묻힘
    "poor_fit",           # 1/h 회귀의 적합도(R²)가 낮음
    "no_distance",        # 거리를 추정할 수 없음
    "approx_distance",    # 거리를 직접 잴 수 없어 근사값을 씀 (바로 앞에서 발이 화면 아래로 잘린 물체 등)
    "low_confidence",     # 평균 검출 신뢰도가 낮음
})

# 위험도 분석 파트(HazardEvaluator)와 합의한 클래스 이름. 소문자, 띄어쓰기 포함.
HAZARD_CLASS_NAMES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "fire hydrant", "stop sign", "dog")


@dataclass
class FeatureConfig:
    """트랙 특징(TTC, 속도, 경로 판정) 계산 설정.

    Attributes:
        window_s: 회귀에 쓰는 최근 관측 구간(s). 짧으면 민감하고 길면 안정적이다.
        max_obs: 트랙당 보관하는 최대 관측 수. 30 FPS × window_s 보다 크게 둔다.
        min_obs: 회귀(TTC 등)를 계산하기 위한 최소 관측 수.
        border_margin_px: bbox 가 화면 경계에서 이 거리 이내면 '잘림'으로 본다.
        min_scale_px: bbox 높이(또는 너비)가 이보다 작으면 TTC 를 계산하지 않는다.
        approach_eps: 확장률 ε 가 이 값을 넘어야 '접근 중'으로 보고 TTC = 1/ε 를 낸다.
            0.05 /s 는 TTC 20 s 에 해당한다.
        lateral_speed_eps: 좌우 속도(m/s)가 이 값을 넘으면 횡단 중으로 표시하고,
            crossing / entering / leaving 판정에도 이보다 빠른 좌우 속도가 필요하다 (가짜 속도 막기).
        lost_ttl_s: 사라진 트랙을 lost 상태로 계속 계산하는 시간(s).
        history_ttl_s: 마지막 관측 이후 이 시간이 지나면 트랙 기록을 지운다.
        ground_angle_sigma_deg: 걸을 때 카메라 기울기가 흔들리는 정도(도).
            지면 기하 거리의 불확실도를 계산할 때 쓴다.
        max_distance_m: 거리 추정값의 상한(m).
        reliable_min_obs: 이보다 관측이 적으면 few_obs (reliable=False).
        poor_fit_r2: 1/h 회귀의 R² 가 이보다 낮으면 poor_fit (관측 3개 이상일 때만 판단).
        low_confidence: 평균 신뢰도가 이보다 낮으면 low_confidence.
        lateral_speed_window_s: 좌우 '속도'(p 의 기울기)를 구하는 회귀 창(s). 위치(p 의 지금 값)와 TTC 는 window_s.
            속도는 걸음 흔들림(약 1초 주기)에 예민해서 더 긴 창을 쓴다.
        lateral_speed_z: crossing / entering / leaving 은 좌우 속도가 표준오차의 이 배수보다 커야 한다.
        path_block_flags: 이 플래그가 하나라도 있으면 예측에 기대는 판정(entering, crossing, leaving)을 내지 않는다.
        turn_gate_dps: 사용자가 이보다 빠르게(도/s) 방향을 바꾸는 동안에는 "turning" 플래그를 달아
            예측에 기대는 판정을 막는다 (카메라 회전 정보가 있을 때만). 0 이면 쓰지 않는다.
        min_distance_m: 근사 거리(approx_distance)의 하한(m).
        width_memory_rate: 물체의 실제 폭을 기억할 때 새 값을 반영하는 비율 (0~1, 클수록 빨리 바뀜).
        speed_hold_s: 접근 속도를 계산할 수 없게 되었을 때 마지막 값을 이어 쓰는 시간(s).
            정면 물체의 거리도 이 시간 동안 마지막 거리와 속도로 이어 간다.
    """

    window_s: float = 1.0
    max_obs: int = 32
    min_obs: int = 2
    border_margin_px: float = 2.0
    min_scale_px: float = 12.0
    approach_eps: float = 0.05
    lateral_speed_eps: float = 0.3
    lost_ttl_s: float = 1.0
    history_ttl_s: float = 3.0
    ground_angle_sigma_deg: float = 2.0
    max_distance_m: float = 30.0
    reliable_min_obs: int = 3
    poor_fit_r2: float = 0.5
    low_confidence: float = 0.4
    lateral_speed_window_s: float = 1.5
    lateral_speed_z: float = 2.0
    path_block_flags: Tuple[str, ...] = (
        "few_obs", "small_bbox", "scale_unavailable", "no_distance", "approx_distance", "low_confidence",
        "bearing_biased", "turning")
    turn_gate_dps: float = 15.0
    min_distance_m: float = 0.3
    width_memory_rate: float = 0.3
    speed_hold_s: float = 1.0


@dataclass
class GaitConfig:
    """걸음 흔들림을 뺀 '지금 걷는 방향' 추정 설정 (stabilize.GaitReference, 카메라 회전 정보가 있을 때만 사용).

    카메라 각도 = 걷는 방향(느린 회전 포함) + 걸음 진동 으로 보고, 걸음 주기 여러 개를 동시에 추정하는 칼만 필터 뱅크다.
    최근 1초 평균을 방향으로 쓰는 방식은 회전할 때 0.5~0.9초 늦는데, 이 방식은 회전 중 오차가 약 1/5 이다.

    Attributes:
        stride_hz: 걸음 주기 후보(Hz, 두 걸음 한 세트). 실제 주기와 맞는 후보에 가중치가 실린다.
        rate_noise_dps: 방향 변화율(회전 속도)이 바뀔 수 있는 정도. 클수록 회전에 빨리 반응하고 흔들림이 더 샌다.
        sway_noise_deg: 걸음 진동의 크기가 바뀔 수 있는 정도(도).
        rate_tau_s: 회전 속도가 0 으로 돌아오는 시간 상수(s).
        measurement_noise_deg: 카메라 각도 측정 잡음(도).
        forget_s: 주기 후보의 적합도를 잊는 시간(s).
        max_gap_s: 이보다 오래 카메라 각도가 들어오지 않으면 처음부터 다시 추정한다.
    """

    stride_hz: Tuple[float, ...] = (0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15)
    rate_noise_dps: float = 20.0
    sway_noise_deg: float = 2.0
    rate_tau_s: float = 1.5
    measurement_noise_deg: float = 0.3
    forget_s: float = 3.0
    max_gap_s: float = 1.0


@dataclass
class PathFilterConfig:
    """판정 시간 필터 설정 (stabilize.PathFilter).

    위험한 판정일수록 빨리 켜고 천천히 끈다. 위험 순서: in_path > entering > crossing > leaving > clear.

    Attributes:
        enabled: False 면 프레임마다 계산한 판정을 그대로 낸다.
        confirm_s: 판정별 켜짐 시간 창(s). 이 시간 동안 확인 비율(confirm_ratio)과 최소 횟수(confirm_min)를
            채워야 켜진다 (지금 프레임도 해당 위험 이상이어야 한다).
        confirm_ratio: 켜짐 창 안에서 해당 위험 이상이어야 하는 프레임 비율.
        confirm_min: 켜짐 창 안에서 해당 위험 이상이어야 하는 최소 프레임 수.
        hold_s: 위험이 사라진 뒤 판정을 유지하는 시간(s).
        release_fast_s: 물체가 통로에서 확실히(release_margin_m 이상) 벗어났을 때의 유지 시간(s).
        release_margin_m: '확실히 벗어남'으로 보는 통로 경계 바깥 여유(m).
    """

    enabled: bool = True
    confirm_s: Dict[str, float] = field(default_factory=lambda: {
        "in_path": 0.1, "entering": 0.2, "crossing": 0.3, "leaving": 0.2})
    confirm_ratio: float = 0.6
    confirm_min: int = 2
    hold_s: float = 0.4
    release_fast_s: float = 0.2
    release_margin_m: float = 0.5


# ---------------------------------------------------------------------------
# 추적기 / 검출기 / 출력
# ---------------------------------------------------------------------------
@dataclass
class TrackerConfig:
    """ByteTrack 방식 추적기 설정 (원 논문 구현의 기본값을 따름).

    Attributes:
        track_high_thresh: 이 이상의 검출은 '고신뢰'로 보고 1차 연결에 쓴다.
        track_low_thresh: 이 이상 track_high_thresh 미만은 '저신뢰'로 보고 2차 연결에만 쓴다.
            이미 추적 중인 물체가 가려지거나 흐려져도 끊기지 않게 하는 ByteTrack 의 핵심이다.
        new_track_thresh: 연결되지 않은 고신뢰 검출이 이 값 이상이면 새 트랙 후보를 만든다.
        match_thresh: 1차 연결에서 허용하는 최대 비용(1 − IoU). 0.8 이면 IoU 0.2 이상이 필요하다.
        second_match_thresh: 2차(저신뢰) 연결의 최대 비용.
        unconfirmed_match_thresh: 새 트랙 후보를 다음 프레임 검출과 연결할 때의 최대 비용.
        track_buffer: 사라진 트랙을 기다려 주는 기간(프레임, frame_rate 30 기준).
        frame_rate: 실제 처리 프레임률. 대기 프레임 수 = int(frame_rate / 30 × track_buffer).
            기본 10 FPS 에서는 10 프레임(약 1초)을 기다린다.
        fuse_score: True 면 IoU 에 검출 신뢰도를 곱해 연결 비용을 만든다.
        duplicate_iou_dist: 추적 중 트랙과 사라진 트랙이 이 비용(1 − IoU)보다 가까우면 중복으로 보고 하나를 지운다.
    """

    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    match_thresh: float = 0.8
    second_match_thresh: float = 0.5
    unconfirmed_match_thresh: float = 0.7
    track_buffer: int = 30
    frame_rate: float = 10.0
    fuse_score: bool = True
    duplicate_iou_dist: float = 0.15


@dataclass
class DetectorConfig:
    """YOLO 검출기 설정 (PC 시험용 UltralyticsDetector 에서 사용).

    Attributes:
        model_path: 가중치 경로. .pt / .onnx / .tflite 등 ultralytics 가 읽는 형식.
        imgsz: 모델 입력 크기 (높이, 너비). 4:3 카메라에 맞춘 256×320 이 기본.
        conf: 검출기가 내보낼 최소 신뢰도. ByteTrack 의 저신뢰 연결을 쓰려면
            TrackerConfig.track_low_thresh 이하로 낮게 둔다.
        max_det: 프레임당 최대 검출 수.
        device: 추론 장치 ("cpu", "0" 등). None 이면 ultralytics 기본값.
    """

    model_path: str = "yolo26n.pt"
    imgsz: Tuple[int, int] = (256, 320)
    conf: float = 0.1
    max_det: int = 100
    device: Optional[str] = None


@dataclass
class OutputConfig:
    """위험도 분석 파트로 넘길 tracking_data 설정.

    Attributes:
        class_names: tracks 에 넣을 클래스. 위험도 분석 파트와 합의한 9종이 기본이다.
            비교할 때 대소문자·밑줄·하이픈은 무시하고, 내보낼 때는 소문자와 띄어쓰기로 통일한다.
        assumed_closing_mps: 접근 속도를 계산할 수 없는 물체(처음 보인 프레임 등)에 넣을 값(m/s).
            1.11 은 위험도 분석 파트가 쓰는 보행 속도로, '정지한 물체'로 가정한다는 뜻이다.
            이 값을 쓴 트랙은 reliable 을 False 로 내보낸다. None 이면 그런 트랙을 tracks 에서 뺀다.
        min_untracked_conf: track_id 가 없는 검출을 pipeline.last_detections(화면 표시·디버깅용)에 남길 최소 신뢰도.
    """

    class_names: Tuple[str, ...] = HAZARD_CLASS_NAMES
    assumed_closing_mps: Optional[float] = 1.11
    min_untracked_conf: float = 0.25


# ---------------------------------------------------------------------------
# 클래스 사전정보
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClassPrior:
    """클래스별 사전정보.

    Attributes:
        height_m: 실제 높이(m). None 이면 크기 기반 거리 추정을 하지 않는다.
            기둥·가로수처럼 bbox 위쪽이 화면 밖으로 잘리기 쉬운 물체가 해당한다.
        rel_sigma: 높이의 상대 불확실도. 예: 사람 0.12 = ±12 %.
        category: "dynamic"(이동체) / "static"(고정체) / "unknown".
            AI Hub '인도 보행 영상'의 이동체 13종·고정체 16종 분류를 따른다.
        grounded: 바닥에 닿아 있는 물체인지. False(신호등·표지판처럼 공중에 있는 물체)면
            bbox 하단이 지면이 아니므로 지면 기하 거리 추정을 하지 않는다.
        width_m: 실제 폭(m). 처음부터 발이 잘린 채 바로 앞에 나타난 물체의 근사 거리에만 쓴다.
            보는 방향에 따라 폭이 크게 달라지는 물체(차, 자전거 등)는 None.
    """

    height_m: Optional[float]
    rel_sigma: float
    category: str
    grounded: bool = True
    width_m: Optional[float] = None


# 높이는 대략값이다. 실제 데이터로 보정해서 쓴다.
CLASS_PRIORS: Dict[str, ClassPrior] = {
    # 이동체
    "person": ClassPrior(1.65, 0.12, "dynamic", width_m=0.50),
    "bicycle": ClassPrior(1.05, 0.15, "dynamic"),
    "car": ClassPrior(1.50, 0.15, "dynamic"),
    "motorcycle": ClassPrior(1.20, 0.20, "dynamic"),
    "bus": ClassPrior(3.20, 0.10, "dynamic"),
    "truck": ClassPrior(3.00, 0.30, "dynamic"),
    "dog": ClassPrior(0.50, 0.40, "dynamic"),
    "cat": ClassPrior(0.30, 0.30, "dynamic"),
    "scooter": ClassPrior(1.10, 0.20, "dynamic"),
    "stroller": ClassPrior(1.00, 0.15, "dynamic"),
    "wheelchair": ClassPrior(0.95, 0.20, "dynamic"),
    "carrier": ClassPrior(1.00, 0.30, "dynamic"),
    "movable_signage": ClassPrior(1.20, 0.40, "dynamic"),
    # 고정체
    "bollard": ClassPrior(0.85, 0.20, "static"),
    "fire_hydrant": ClassPrior(0.80, 0.25, "static"),
    "bench": ClassPrior(0.80, 0.25, "static"),
    "chair": ClassPrior(0.85, 0.20, "static"),
    "table": ClassPrior(0.75, 0.20, "static"),
    "potted_plant": ClassPrior(0.80, 0.50, "static"),
    "kiosk": ClassPrior(1.80, 0.30, "static"),
    "parking_meter": ClassPrior(1.40, 0.20, "static"),
    "power_controller": ClassPrior(1.50, 0.30, "static"),
    "barricade": ClassPrior(1.00, 0.30, "static"),
    "pole": ClassPrior(None, 0.0, "static"),
    "tree_trunk": ClassPrior(None, 0.0, "static"),
    "stop": ClassPrior(None, 0.0, "static"),
    "traffic_light_controller": ClassPrior(None, 0.0, "static"),
    "traffic_light": ClassPrior(None, 0.0, "static", grounded=False),
    "traffic_sign": ClassPrior(None, 0.0, "static", grounded=False),
    "stop_sign": ClassPrior(0.75, 0.25, "static", grounded=False),  # 표지판 면만 (미국 0.75~0.9 m, 국내 규격은 미확인)
}

# 사전정보에 없는 클래스: 크기 정보는 없고, 바닥에 닿아 있다고 가정한다.
DEFAULT_PRIOR = ClassPrior(None, 0.0, "unknown", grounded=True)


def normalize_class_name(name: object) -> str:
    """클래스 이름을 비교용 표준형으로 바꾼다.

    COCO 는 "fire hydrant", AI Hub 는 "fire_hydrant" 처럼 표기가 달라서
    소문자로 바꾸고 공백과 하이픈을 밑줄로 통일한다.

    Args:
        name: 검출기가 준 클래스 이름 (문자열이 아니어도 str() 로 변환).

    Returns:
        예: "Fire Hydrant" → "fire_hydrant"
    """
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def get_class_prior(name: object, priors: Optional[Dict[str, ClassPrior]] = None) -> ClassPrior:
    """클래스 이름으로 사전정보를 찾는다. 없으면 DEFAULT_PRIOR 를 돌려준다.

    Args:
        name: 클래스 이름 (표기는 normalize_class_name 으로 통일해서 찾는다).
        priors: 사용할 사전정보 표. None 이면 CLASS_PRIORS.

    Returns:
        해당 클래스의 ClassPrior.
    """
    table = CLASS_PRIORS if priors is None else priors
    return table.get(normalize_class_name(name), DEFAULT_PRIOR)
