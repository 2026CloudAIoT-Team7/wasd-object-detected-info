"""
object_detected_info — 시각장애인 보행 보조 프로젝트의 '영상 인식' 파트.

카메라 이미지에서 YOLO 로 물체를 검출하고, ByteTrack 으로 track_id 를 붙인 뒤,
사용자 정면 진행 경로에 대한 위험 지표(TTC, 거리, 방위각, 접근 속도, 경로 판정)를 계산해
위험도 분석 파트(HazardEvaluator)로 넘길 tracking_data 를 만든다.

주요 구성
    config    : 설정값, 클래스 사전정보
    detector  : 검출 자료형(Detection), YOLO 연결
    tracker   : ByteTrack 방식 추적기
    features  : 트랙별 위험 지표 계산
    output    : tracking_data 만들기
    pipeline  : 위 단계를 프레임마다 묶어 실행
"""
from .config import (
    CLASS_PRIORS,
    HAZARD_CLASS_NAMES,
    UNRELIABLE_FLAGS,
    CameraModel,
    ClassPrior,
    CorridorConfig,
    DetectorConfig,
    FeatureConfig,
    GaitConfig,
    OutputConfig,
    PathFilterConfig,
    TrackerConfig,
)
from .detector import (
    COCO_CLASSES,
    Detection,
    UltralyticsDetector,
    as_detections,
    decode_jpeg,
    detections_from_array,
    detections_from_ultralytics_result,
)
from .features import HazardFeatureExtractor, TrackFeatures
from .output import TRACK_FIELDS, build_tracking_data, output_class_name, track_record, track_records
from .pipeline import HazardPipeline
from .stabilize import CameraRotation, GaitReference, PathFilter, ReferenceState
from .tracker import ByteTracker


def __getattr__(name: str):  # opencv 가 필요한 VisualRotationEstimator 는 쓸 때만 불러온다 (PEP 562)
    if name == "VisualRotationEstimator":
        from .motion import VisualRotationEstimator

        return VisualRotationEstimator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__version__ = "0.1.0"

__all__ = [
    "CLASS_PRIORS",
    "COCO_CLASSES",
    "HAZARD_CLASS_NAMES",
    "TRACK_FIELDS",
    "UNRELIABLE_FLAGS",
    "ByteTracker",
    "CameraModel",
    "CameraRotation",
    "ClassPrior",
    "CorridorConfig",
    "Detection",
    "DetectorConfig",
    "FeatureConfig",
    "GaitConfig",
    "GaitReference",
    "HazardFeatureExtractor",
    "HazardPipeline",
    "OutputConfig",
    "PathFilter",
    "PathFilterConfig",
    "ReferenceState",
    "TrackFeatures",
    "TrackerConfig",
    "UltralyticsDetector",
    "as_detections",
    "build_tracking_data",
    "decode_jpeg",
    "detections_from_array",
    "detections_from_ultralytics_result",
    "output_class_name",
    "track_record",
    "track_records",
]
