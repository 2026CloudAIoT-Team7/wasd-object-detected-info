"""
object_detected_info — 시각장애인 보행 보조 프로젝트의 '영상 인식' 파트.

카메라 이미지에서 YOLO 로 물체를 검출하고, ByteTrack 으로 track_id 를 붙인 뒤,
사용자 정면 진행 경로에 대한 위험 지표(TTC, 거리, 방위각, 접근 속도, 경로 판정)를 계산해
위험도 파트로 넘길 출력 dict 를 만든다. (프로세스 간 통신은 아직 포함하지 않음)

주요 구성
    config    : 설정값, 클래스 사전정보
    detector  : 검출 자료형(Detection), YOLO 연결
    tracker   : ByteTrack 방식 추적기
    features  : 트랙별 위험 지표 계산
    output    : 출력 형식 만들기
    pipeline  : 위 단계를 프레임마다 묶어 실행
"""
from .config import (
    CLASS_PRIORS,
    UNRELIABLE_FLAGS,
    CameraModel,
    ClassPrior,
    CorridorConfig,
    DetectorConfig,
    FeatureConfig,
    OutputConfig,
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
from .output import TRACK_FIELDS, build_output, failure_output, to_jsonable, track_record
from .pipeline import HazardPipeline
from .tracker import ByteTracker

__version__ = "0.1.0"

__all__ = [
    "CLASS_PRIORS",
    "COCO_CLASSES",
    "TRACK_FIELDS",
    "UNRELIABLE_FLAGS",
    "ByteTracker",
    "CameraModel",
    "ClassPrior",
    "CorridorConfig",
    "Detection",
    "DetectorConfig",
    "FeatureConfig",
    "HazardFeatureExtractor",
    "HazardPipeline",
    "OutputConfig",
    "TrackFeatures",
    "TrackerConfig",
    "UltralyticsDetector",
    "as_detections",
    "build_output",
    "decode_jpeg",
    "detections_from_array",
    "detections_from_ultralytics_result",
    "failure_output",
    "to_jsonable",
    "track_record",
]
