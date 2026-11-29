"""
pipeline.py — 영상 인식 파트 전체 흐름을 한 객체로 묶는다.

    이미지 ─▶ YOLO 검출 ─▶ ByteTrack (track_id 부여) ─▶ 트랙별 지표 계산 ─▶ tracking_data
                                                       TTC·거리·경로 판정     (위험도 분석 파트로 전달)

위험도 분석 파트와 같은 프로세스에서 쓴다. 평가기는 루프 밖에서 한 번만 만들고 프레임마다 evaluate 를 부른다.

    pipeline = HazardPipeline(...)
    evaluator = HazardEvaluator()                         # 1번만 (feedback_id 번호가 이어지도록)
    while True:
        tracking_data = pipeline.process_image(image, timestamp)
        result = evaluator.evaluate(tracking_data)

입력 방법 세 가지
    process_image(image, timestamp)
        파이썬에서 검출까지 할 때 (PC 시험용, detector 를 넣어 만든 경우).
    process_detections(detections, timestamp, image_width, image_height)
        검출을 다른 곳(안드로이드 Kotlin + LiteRT 등)에서 하고 결과만 넘겨받을 때.
    process_window(window)
        track_id 가 이미 붙은 프레임 묶음을 다시 처리할 때 (예시·시험용).

ESP32 → 폰 이미지 수신은 이 모듈 밖에서 구현한다.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .config import (
    CameraModel,
    ClassPrior,
    CorridorConfig,
    FeatureConfig,
    GaitConfig,
    OutputConfig,
    PathFilterConfig,
    TrackerConfig,
)
from .detector import ClassNames, Detection, as_detections, to_tracker_inputs
from .features import HazardFeatureExtractor, TrackFeatures
from .output import build_tracking_data, detection_record, track_records
from .stabilize import CameraRotation
from .tracker import ByteTracker, CameraWarp

logger = logging.getLogger(__name__)

# 검출기: 이미지 한 장을 받아 검출 목록(Detection 목록, dict 목록, (N, 6) 배열 중 하나)을 돌려주는 함수
Detector = Callable[[Any], Any]
# 카메라 각도 출처: (이미지, 물체 bbox 목록) → CameraRotation. motion.VisualRotationEstimator 나 IMU 를 감싼 함수.
RotationSource = Callable[[Any, List[Any]], CameraRotation]


class MotionClassifier(Protocol):
    """영상과 같은 프레임의 추적 검출로 물체의 이동 상태를 구한다."""

    def reset(self) -> None:
        """이전 표본을 지운다."""
        ...

    def update(
        self, image: Any, timestamp: float, camera: CameraModel, detections: Sequence[Detection],
    ) -> Dict[int, str]:
        """판정할 수 있는 트랙의 이동 상태를 반환한다."""
        ...


class HazardPipeline:
    """검출 → 추적 → 지표 계산 → tracking_data 만들기를 프레임마다 수행한다.

    사용법 (PC 시험):
        pipeline = HazardPipeline(detector=UltralyticsDetector())
        tracking_data = pipeline.process_image(bgr_image, time.monotonic())

    사용법 (검출을 Kotlin 에서 한 경우):
        pipeline = HazardPipeline(camera=CameraModel(640, 480, height_m=1.2, pitch_deg=5))
        tracking_data = pipeline.process_detections(nx6_array, capture_time, 640, 480)

    tracking_data 에 없는 값은 디버깅·화면 표시용으로 따로 볼 수 있다.
        last_detections : 최신 프레임의 검출 dict 목록 (bbox, 신뢰도, track_id, 선택적으로 motion_state)
        last_recovered_movements : 복구 옵션에서 얻은 최신 움직임 후보 목록
        last_features   : 최신 프레임의 TrackFeatures 목록 (모든 클래스, 잠깐 사라진 트랙 포함)
    """

    def __init__(
        self,
        detector: Optional[Detector] = None,
        camera: Optional[CameraModel] = None,
        corridor: Optional[CorridorConfig] = None,
        features: Optional[FeatureConfig] = None,
        tracker: Optional[TrackerConfig] = None,
        output: Optional[OutputConfig] = None,
        class_priors: Optional[Dict[str, ClassPrior]] = None,
        class_names: Optional[ClassNames] = None,
        rotation_source: Optional[RotationSource] = None,
        gait: Optional[GaitConfig] = None,
        path_filter: Optional[PathFilterConfig] = None,
        enable_motion_labels: bool = False,
        *,
        motion_classifier: Optional[MotionClassifier] = None,
        enable_motion_recovery: bool = False,
    ) -> None:
        """구성 요소를 만든다. 카메라 모델과 특징 추출기는 첫 프레임의 해상도를 보고 만든다.

        Args:
            detector: 검출 함수. process_image 를 쓸 때만 필요하다.
            camera: 카메라 모델 (높이·기울기·화각·캘리브레이션 값). None 이면 해상도만으로 기본값 생성.
                프레임 해상도가 camera 와 다르면 같은 카메라를 확대·축소한 것으로 보고 내부 파라미터를 조정한다.
            corridor: 통로 설정.
            features: 특징 계산 설정.
            tracker: 추적기 설정. frame_rate 를 실제 처리 FPS 에 맞추면 '잃어버린 트랙 대기 시간'이 정확해진다.
            output: tracking_data 설정 (넘길 클래스, 접근 속도를 모를 때의 값).
            class_priors: 클래스 사전정보 표 (None 이면 config.CLASS_PRIORS).
            class_names: 검출 입력이 (N, 6) 배열일 때 class_id → 이름 표 (None 이면 COCO 80 클래스).
            rotation_source: 카메라 흔들림을 빼기 위한 각도 출처 (image, boxes) → CameraRotation.
                None 이면 흔들림 보정 없이 계산한다 (IMU 나 motion.VisualRotationEstimator 를 넣는다).
            gait: 걷는 방향 추정 설정 (rotation_source 가 있을 때만 쓰임).
            path_filter: 판정 시간 필터 설정.
            enable_motion_labels: OpenCV로 여러 프레임을 비교해 last_detections에 motion_state를 붙인다.
            motion_classifier: 직접 지정할 분류기. 지정하면 움직임 판정을 켠다.
            enable_motion_recovery: 검출에서 놓친 움직임 후보를 last_recovered_movements에 기록한다.
        """
        self.detector = detector
        self.camera_template = camera
        self.corridor_config = corridor or CorridorConfig()
        self.feature_config = features or FeatureConfig()
        self.output_config = output or OutputConfig()
        self.class_priors = class_priors
        self.class_names = class_names
        self.rotation_source = rotation_source
        self.gait_config = gait
        self.path_filter_config = path_filter
        self._emit_motion_labels = enable_motion_labels or motion_classifier is not None
        self._motion_classifier = motion_classifier
        if (enable_motion_labels or enable_motion_recovery) and motion_classifier is None:
            from .multi_frame_motion import MultiFrameMotionClassifier

            self._motion_classifier = MultiFrameMotionClassifier()
        self._motion_recovery = None
        if enable_motion_recovery:
            from .motion_recovery import MotionRecovery

            self._motion_recovery = MotionRecovery()
        self._last_rotation: Optional[CameraRotation] = None
        self.tracker = ByteTracker(tracker)
        self.camera: Optional[CameraModel] = None
        self.extractor: Optional[HazardFeatureExtractor] = None
        self.last_features: List[TrackFeatures] = []
        self.last_detections: List[Dict[str, Any]] = []
        self.last_recovered_movements: List[Dict[str, Any]] = []
        self._last_timestamp: Optional[float] = None
        self._next_frame_index = 0

    # ------------------------------------------------------------------ 상태
    def reset(self, restart_frame_index: bool = True) -> None:
        """추적·특징 기록을 모두 비우고 새 스트림처럼 시작한다.

        Args:
            restart_frame_index: True 면 자동 프레임 번호도 0 부터 다시 센다.
                해상도 변경·시계 역행으로 자동 초기화할 때는 False 로 번호를 이어 간다.
        """
        self.tracker.reset()
        if self.extractor is not None:
            self.extractor.reset()
        if self.rotation_source is not None and hasattr(self.rotation_source, "reset"):
            self.rotation_source.reset()
        if self._motion_classifier is not None:
            self._motion_classifier.reset()
        self._clear_recovered_movements()
        self._last_rotation = None
        self.last_features = []
        self.last_detections = []
        self._last_timestamp = None
        if restart_frame_index:
            self._next_frame_index = 0

    def _clear_recovered_movements(self) -> None:
        """복구 기록과 화면에 남은 후보를 지운다."""
        self.last_recovered_movements = []
        if self._motion_recovery is not None:
            self._motion_recovery.reset()

    def _ensure_camera(self, image_width: int, image_height: int) -> None:
        """프레임 해상도에 맞는 카메라 모델과 특징 추출기를 준비한다.

        해상도가 이전 프레임과 다르면 bbox 좌표계가 바뀌어 기존 트랙을 이어 갈 수 없으므로 초기화한다.
        """
        size = (int(image_width), int(image_height))
        if self.camera is not None and (self.camera.image_width, self.camera.image_height) == size:
            return
        size_changed = self.camera is not None
        template = self.camera_template
        if template is None:
            camera = CameraModel(*size)
        elif (template.image_width, template.image_height) == size:
            camera = template
        else:
            camera = template.resized(*size)
        self.camera = camera
        self.extractor = HazardFeatureExtractor(camera, self.corridor_config, self.feature_config, self.class_priors,
                                                gait=self.gait_config, path_filter=self.path_filter_config)
        if size_changed:
            logger.warning("image size changed to %dx%d; tracker state reset", *size)
            self.reset(restart_frame_index=False)

    def _camera_warp(self, rotation: Optional[CameraRotation]) -> Optional[CameraWarp]:
        """지난 프레임 이후의 카메라 회전만으로 화면 점이 옮겨지는 함수를 만든다 (추적기 흔들림 보정용).

        지난 프레임이나 이번 프레임의 카메라 각도를 모르면 None (옮기지 않음).
        """
        prev, cam = self._last_rotation, self.camera
        if rotation is None or prev is None or cam is None:
            return None
        d_yaw, d_pitch, d_roll = rotation.yaw - prev.yaw, rotation.pitch - prev.pitch, rotation.roll - prev.roll
        if not (d_yaw or d_pitch or d_roll):
            return None
        fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
        c, s = math.cos(d_roll), math.sin(d_roll)

        def warp(u: float, v: float) -> Tuple[float, float]:
            """이전 프레임의 점 (u, v) 가 카메라 회전 때문에 이번 프레임에서 놓일 위치."""
            x, y = u - cx, v - cy
            x, y = c * x - s * y, s * x + c * y                                  # 영상 내용이 화면에서 도는 만큼
            return (cx + fx * math.tan(math.atan(x / fx) - d_yaw),
                    cy + fy * math.tan(math.atan(y / fy) - d_pitch))
        return warp

    def _prepare(self, timestamp: float, image_width: int, image_height: int) -> None:
        """프레임을 처리하기 전에 해상도와 시각을 확인한다 (바뀌었거나 시계가 거꾸로 갔으면 상태를 초기화).

        카메라 각도 출처(rotation_source)도 함께 초기화되므로, 각도를 재기 전에 불러야 한다.
        """
        self._ensure_camera(image_width, image_height)
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            logger.warning("timestamp went backwards (%.3f < %.3f); tracker state reset",
                           timestamp, self._last_timestamp)
            self.reset(restart_frame_index=False)

    def _take_frame_index(self, frame_index: Optional[int]) -> int:
        """이번 프레임 번호를 정하고 내부 카운터를 다음 번호로 옮긴다."""
        index = self._next_frame_index if frame_index is None else int(frame_index)
        self._next_frame_index = index + 1
        return index

    # ------------------------------------------------------------------ 처리
    def process_image(self, image: Any, timestamp: float, frame_index: Optional[int] = None) -> Dict[str, Any]:
        """이미지 한 장을 검출부터 tracking_data 까지 처리한다.

        Args:
            image: BGR 이미지 (np.ndarray, H×W×3).
            timestamp: 촬영 시각(초). 수신 시각이 아니라 촬영 시각에 가까울수록 TTC 가 정확하다.
            frame_index: 프레임 번호. None 이면 내부에서 0, 1, 2 … 로 센다.

        Returns:
            tracking_data (output 모듈 설명 참고). 이미지가 없거나 검출기에서 예외가 나면
            success = False, tracks = [] 이다 (frames 에는 이번 프레임 번호와 시각이 들어간다).
            실시간 루프가 한 프레임 오류로 멈추지 않도록 예외는 로그로 남기고 삼킨다.

        Raises:
            RuntimeError: detector 없이 만든 파이프라인에서 호출했을 때.
        """
        if self.detector is None:
            raise RuntimeError("detector is not set; use process_detections() or pass a detector")
        timestamp = float(timestamp)
        frame_index = self._take_frame_index(frame_index)
        if image is None or getattr(image, "ndim", 0) < 2:
            logger.warning("empty or invalid image")
            return self._failed(frame_index, timestamp)
        height, width = image.shape[:2]
        try:
            raw = self.detector(image)
        except Exception:  # 한 프레임 오류로 전체 루프가 멈추지 않게 로그만 남긴다
            logger.exception("detector failed")
            return self._failed(frame_index, timestamp)
        self._prepare(timestamp, width, height)
        rotation = None
        if self.rotation_source is not None:
            try:
                boxes = [d.bbox for d in as_detections(raw, self.class_names) if d.confidence >= 0.25]
                rotation = self.rotation_source(image, boxes)
            except Exception:  # 각도 추정 실패가 판정 전체를 멈추지 않게 흔들림 보정만 생략한다
                logger.exception("rotation source failed")
        return self.process_detections(raw, timestamp, width, height, frame_index=frame_index,
                                       camera_rotation=rotation, image=image)

    def _failed(self, frame_index: int, timestamp: float) -> Dict[str, Any]:
        """처리에 실패한 프레임의 tracking_data. 지난 프레임의 결과가 화면 표시에 남지 않도록 디버깅용 값도 비운다."""
        self.last_detections = []
        self.last_features = []
        if self._motion_classifier is not None:
            self._motion_classifier.reset()
        self._clear_recovered_movements()
        return build_tracking_data(frame_index, timestamp, success=False)

    def process_detections(
        self,
        detections: Any,
        timestamp: float,
        image_width: int,
        image_height: int,
        frame_index: Optional[int] = None,
        run_tracker: bool = True,
        camera_rotation: Optional[CameraRotation] = None,
        *,
        image: Any = None,
    ) -> Dict[str, Any]:
        """한 프레임의 검출 결과를 받아 추적·지표 계산·tracking_data 만들기를 한다.

        처리 순서
            1. 해상도 확인 (바뀌었으면 초기화), 시계가 되돌아갔으면 초기화
            2. 검출 형식 통일 (배열 / dict / Detection → Detection 복사본)
            3. run_tracker=True 면 ByteTrack 으로 각 검출에 track_id 를 붙인다
               (False 면 입력에 이미 있는 track_id 를 그대로 쓴다)
            4. track_id 가 있는 검출로 트랙별 지표 계산
            5. 합의한 클래스의 트랙만 골라 tracking_data 생성 (output.track_record)
               화면 표시용 last_detections 에는 track_id 가 있거나 신뢰도 ≥ min_untracked_conf 인 검출을 남긴다

        Args:
            detections: 검출 목록 (Detection 목록, dict 목록, (N, 6) 배열 [x1, y1, x2, y2, conf, cls]).
                bbox 는 원본 이미지 px 좌표여야 한다.
            timestamp: 촬영 시각(초).
            image_width, image_height: 원본 이미지 해상도.
            frame_index: 프레임 번호. None 이면 내부 카운터.
            run_tracker: 추적기를 돌릴지.
            camera_rotation: 이 프레임의 카메라 각도 (rotation_source 를 쓰지 않고 직접 줄 때, 예: 폰 IMU).
            image: 검출에 사용한 원본 BGR 또는 흑백 영상. 움직임 판정이나 복구가 켜져 있을 때 쓰인다.

        Returns:
            tracking_data (output 모듈 설명 참고).
        """
        timestamp = float(timestamp)
        self._prepare(timestamp, image_width, image_height)
        warp = self._camera_warp(camera_rotation)
        self._last_rotation = camera_rotation if camera_rotation is not None else self._last_rotation
        self._last_timestamp = timestamp
        frame_index = self._take_frame_index(frame_index)

        dets = as_detections(detections, self.class_names)
        if run_tracker:
            boxes, scores, class_ids = to_tracker_inputs(dets)
            for det, tid in zip(dets, self.tracker.update(boxes, scores, class_ids, warp)):
                det.track_id = tid

        features = self.extractor.update(frame_index, timestamp, dets, camera_rotation)
        self.last_features = features

        min_conf = self.output_config.min_untracked_conf
        self.last_detections = [detection_record(d) for d in dets
                                if d.track_id is not None or d.confidence >= min_conf]
        states: Dict[int, str] = {}
        if self._motion_classifier is not None and self.camera is not None:
            try:
                states = self._motion_classifier.update(image, timestamp, self.camera, dets)
            except Exception:  # 움직임 판정이 실패해도 영상과 위험 지표는 처리한다
                logger.exception("motion classification failed")
                self._motion_classifier.reset()
        if self._emit_motion_labels:
            for record in self.last_detections:
                record["motion_state"] = states.get(record["track_id"], "unknown")
        if self._motion_recovery is not None and self.camera is not None:
            try:
                self.last_recovered_movements = self._motion_recovery.update(
                    image, timestamp, self.camera, dets, states,
                )
            except Exception:  # 복구는 프레임별 보조 결과로만 쓰인다
                logger.exception("motion recovery failed")
                self._clear_recovered_movements()
        return build_tracking_data(frame_index, timestamp, track_records(features, self.output_config))

    def process_window(self, window: Mapping[str, Any], run_tracker: bool = False) -> Dict[str, Any]:
        """프레임별 검출 묶음({"frames": [{"frame_index", "timestamp", "detections"}], "image_width", "image_height"})을
        처리한다.

        상태를 초기화한 뒤 frames 를 순서대로 넣어, 마지막 프레임 기준의 tracking_data 를 돌려준다.
        예시 데이터 확인이나, 다른 곳에서 만든 프레임 묶음을 다시 계산할 때 쓴다.

        Args:
            window: 프레임별 검출 묶음.
            run_tracker: False(기본)면 detections 에 이미 있는 track_id 를 쓴다.

        Returns:
            tracking_data. window 의 success 가 False 이거나 frames 가 비어 있으면 success = False.
        """
        width = int(window.get("image_width", 0) or 0)
        height = int(window.get("image_height", 0) or 0)
        frames = list(window.get("frames") or [])
        if not window.get("success", True) or not frames or width <= 0 or height <= 0:
            last = frames[-1] if frames else {}
            self._clear_recovered_movements()
            return build_tracking_data(last.get("frame_index"), last.get("timestamp"), success=False)
        self.reset()
        tracking_data: Dict[str, Any] = {}
        for fr in frames:
            tracking_data = self.process_detections(
                fr.get("detections", []), fr["timestamp"], width, height,
                frame_index=fr.get("frame_index"), run_tracker=run_tracker,
            )
        return tracking_data
