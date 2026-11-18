"""
pipeline.py — 영상 인식 파트 전체 흐름을 한 객체로 묶는다.

    이미지 ─▶ YOLO 검출 ─▶ ByteTrack (track_id 부여) ─▶ 트랙별 지표 계산 ─▶ 출력 dict
                          검출 bbox 는 원본 그대로       TTC·거리·경로 판정     frames + tracks

입력 방법 세 가지
    process_image(image, timestamp)
        파이썬에서 검출까지 할 때 (PC 시험용, detector 를 넣어 만든 경우).
    process_detections(detections, timestamp, image_width, image_height)
        검출을 다른 곳(안드로이드 Kotlin + LiteRT 등)에서 하고 결과만 넘겨받을 때.
    process_window(window)
        기존 출력 형식(이미 track_id 가 붙은 frames)을 그대로 다시 처리할 때 (예시·시험용).

통신(ESP32 → 폰 이미지 수신, 위험도 파트 프로세스로 전송)은 이 모듈 밖에서 구현한다.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .config import (
    CameraModel,
    ClassPrior,
    CorridorConfig,
    FeatureConfig,
    OutputConfig,
    TrackerConfig,
)
from .detector import ClassNames, as_detections, to_tracker_inputs
from .features import HazardFeatureExtractor, TrackFeatures
from .output import (
    FrameWindow,
    build_output,
    failure_output,
    frame_record,
    select_output_tracks,
    track_record,
)
from .tracker import ByteTracker

logger = logging.getLogger(__name__)

# 검출기: 이미지 한 장을 받아 검출 목록(Detection 목록, dict 목록, (N, 6) 배열 중 하나)을 돌려주는 함수
Detector = Callable[[Any], Any]


class HazardPipeline:
    """검출 → 추적 → 지표 계산 → 출력 형식 만들기를 프레임마다 수행한다.

    사용법 (PC 시험):
        pipeline = HazardPipeline(detector=UltralyticsDetector())
        output = pipeline.process_image(bgr_image, time.monotonic())

    사용법 (검출을 Kotlin 에서 한 경우):
        pipeline = HazardPipeline(camera=CameraModel(640, 480, height_m=1.2, pitch_deg=5))
        output = pipeline.process_detections(nx6_array, capture_time, 640, 480, image=bgr_image)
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
    ) -> None:
        """구성 요소를 만든다. 카메라 모델과 특징 추출기는 첫 프레임의 해상도를 보고 만든다.

        Args:
            detector: 검출 함수. process_image 를 쓸 때만 필요하다.
            camera: 카메라 모델 (높이·기울기·화각·캘리브레이션 값). None 이면 해상도만으로 기본값 생성.
                프레임 해상도가 camera 와 다르면 같은 카메라를 확대·축소한 것으로 보고 내부 파라미터를 조정한다.
            corridor: 통로 설정.
            features: 특징 계산 설정.
            tracker: 추적기 설정. frame_rate 를 실제 처리 FPS 에 맞추면 '잃어버린 트랙 대기 시간'이 정확해진다.
            output: 출력 형식 설정.
            class_priors: 클래스 사전정보 표 (None 이면 config.CLASS_PRIORS).
            class_names: 검출 입력이 (N, 6) 배열일 때 class_id → 이름 표 (None 이면 COCO 80 클래스).
        """
        self.detector = detector
        self.camera_template = camera
        self.corridor_config = corridor or CorridorConfig()
        self.feature_config = features or FeatureConfig()
        self.output_config = output or OutputConfig()
        self.class_priors = class_priors
        self.class_names = class_names
        self.tracker = ByteTracker(tracker)
        self.window = FrameWindow(self.output_config.window_frames, self.output_config.keep_images)
        self.camera: Optional[CameraModel] = None
        self.extractor: Optional[HazardFeatureExtractor] = None
        self.last_features: List[TrackFeatures] = []
        self._last_timestamp: Optional[float] = None
        self._next_frame_index = 0

    # ------------------------------------------------------------------ 상태
    def reset(self, restart_frame_index: bool = True) -> None:
        """추적·특징 기록·출력 창을 모두 비우고 새 스트림처럼 시작한다.

        Args:
            restart_frame_index: True 면 자동 프레임 번호도 0 부터 다시 센다.
                해상도 변경·시계 역행으로 자동 초기화할 때는 False 로 번호를 이어 간다.
        """
        self.tracker.reset()
        if self.extractor is not None:
            self.extractor.reset()
        self.window.clear()
        self.last_features = []
        self._last_timestamp = None
        if restart_frame_index:
            self._next_frame_index = 0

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
        self.extractor = HazardFeatureExtractor(camera, self.corridor_config, self.feature_config, self.class_priors)
        if size_changed:
            logger.warning("image size changed to %dx%d; tracker state reset", *size)
            self.reset(restart_frame_index=False)

    def _image_size(self) -> Tuple[int, int]:
        """마지막으로 처리한 해상도 (아직 없으면 (0, 0)). 실패 출력에 쓴다."""
        if self.camera is None:
            return 0, 0
        return self.camera.image_width, self.camera.image_height

    # ------------------------------------------------------------------ 처리
    def process_image(self, image: Any, timestamp: float, frame_index: Optional[int] = None) -> Dict[str, Any]:
        """이미지 한 장을 검출부터 출력 형식까지 처리한다.

        Args:
            image: BGR 이미지 (np.ndarray, H×W×3).
            timestamp: 촬영 시각(초). 수신 시각이 아니라 촬영 시각에 가까울수록 TTC 가 정확하다.
            frame_index: 프레임 번호. None 이면 내부에서 0, 1, 2 … 로 센다.

        Returns:
            출력 dict. 이미지가 없거나 검출기에서 예외가 나면 success = False 인 출력
            (실시간 루프가 한 프레임 오류로 멈추지 않도록 예외를 로그로 남기고 삼킨다).

        Raises:
            RuntimeError: detector 없이 만든 파이프라인에서 호출했을 때.
        """
        if self.detector is None:
            raise RuntimeError("detector is not set; use process_detections() or pass a detector")
        if image is None or getattr(image, "ndim", 0) < 2:
            logger.warning("empty or invalid image")
            return failure_output(*self._image_size())
        height, width = image.shape[:2]
        try:
            raw = self.detector(image)
        except Exception:  # 한 프레임 오류로 전체 루프가 멈추지 않게 로그만 남긴다
            logger.exception("detector failed")
            return failure_output(width, height)
        return self.process_detections(raw, timestamp, width, height, image=image, frame_index=frame_index)

    def process_detections(
        self,
        detections: Any,
        timestamp: float,
        image_width: int,
        image_height: int,
        image: Any = None,
        frame_index: Optional[int] = None,
        run_tracker: bool = True,
    ) -> Dict[str, Any]:
        """한 프레임의 검출 결과를 받아 추적·지표 계산·출력 형식 만들기를 한다.

        처리 순서
            1. 해상도 확인 (바뀌었으면 초기화), 시계가 되돌아갔으면 초기화
            2. 검출 형식 통일 (배열 / dict / Detection → Detection 복사본)
            3. run_tracker=True 면 ByteTrack 으로 각 검출에 track_id 를 붙인다
               (False 면 입력에 이미 있는 track_id 를 그대로 쓴다)
            4. track_id 가 있는 검출로 트랙별 지표 계산
            5. 출력할 검출 고르기: track_id 가 있거나 신뢰도 ≥ min_untracked_conf(0.25)
               → 추적기용 저신뢰 검출(0.1~0.25)이 출력에 섞이지 않는다
            6. 최근 3프레임 창에 넣고 tracks(최신 프레임에 보인 트랙)와 함께 출력 dict 생성

        Args:
            detections: 검출 목록 (Detection 목록, dict 목록, (N, 6) 배열 [x1, y1, x2, y2, conf, cls]).
                bbox 는 원본 이미지 px 좌표여야 한다.
            timestamp: 촬영 시각(초).
            image_width, image_height: 원본 이미지 해상도.
            image: 출력 frames 에 넣을 원본 이미지 (없으면 None).
            frame_index: 프레임 번호. None 이면 내부 카운터.
            run_tracker: 추적기를 돌릴지.

        Returns:
            출력 dict (output 모듈 설명 참고).
        """
        timestamp = float(timestamp)
        self._ensure_camera(image_width, image_height)
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            logger.warning("timestamp went backwards (%.3f < %.3f); tracker state reset",
                           timestamp, self._last_timestamp)
            self.reset(restart_frame_index=False)
        self._last_timestamp = timestamp
        if frame_index is None:
            frame_index = self._next_frame_index
        frame_index = int(frame_index)
        self._next_frame_index = frame_index + 1

        dets = as_detections(detections, self.class_names)
        if run_tracker:
            boxes, scores, class_ids = to_tracker_inputs(dets)
            for det, tid in zip(dets, self.tracker.update(boxes, scores, class_ids)):
                det.track_id = tid

        features = self.extractor.update(frame_index, timestamp, dets)
        self.last_features = features

        min_conf = self.output_config.min_untracked_conf
        shown = [d for d in dets if d.track_id is not None or d.confidence >= min_conf]
        self.window.push(frame_record(frame_index, timestamp, image, shown))
        tracks = [track_record(t) for t in select_output_tracks(features)]
        return build_output(self.window.frames(), self.camera.image_width, self.camera.image_height, tracks)

    def process_window(self, window: Mapping[str, Any], run_tracker: bool = False) -> Dict[str, Any]:
        """기존 출력 형식({"frames": [...], "image_width", "image_height", "success"})을 처리한다.

        상태를 초기화한 뒤 frames 를 순서대로 넣어, 마지막 프레임 기준의 출력을 돌려준다.
        예시 데이터 확인이나, 다른 곳에서 만든 3프레임 묶음을 다시 계산할 때 쓴다.

        Args:
            window: 기존 출력 형식 dict.
            run_tracker: False(기본)면 detections 에 이미 있는 track_id 를 쓴다.

        Returns:
            출력 dict. window 의 success 가 False 이거나 frames 가 비어 있으면 success = False.
        """
        width = int(window.get("image_width", 0) or 0)
        height = int(window.get("image_height", 0) or 0)
        frames = list(window.get("frames") or [])
        if not window.get("success", True) or not frames or width <= 0 or height <= 0:
            return failure_output(width, height)
        self.reset()
        output: Dict[str, Any] = failure_output(width, height)
        for fr in frames:
            output = self.process_detections(
                fr.get("detections", []), fr["timestamp"], width, height,
                image=fr.get("image"), frame_index=fr.get("frame_index"), run_tracker=run_tracker,
            )
        return output
