"""
detector.py — 검출 결과 자료형과 YOLO 검출기 연결.

- Detection                         : 검출 하나 (출력 형식 detections 의 원소와 같은 필드)
- detections_from_array             : (N, 6) 배열 [x1, y1, x2, y2, conf, cls] → Detection 목록
                                      안드로이드에서 Kotlin(LiteRT)이 추론하고 결과 배열만 넘겨주는 구성용
- detections_from_ultralytics_result: ultralytics Results → Detection 목록 (PC 시험용)
- as_detections                     : 배열 / dict 목록 / Detection 목록을 Detection 목록으로 통일
- UltralyticsDetector               : ultralytics YOLO 로 이미지 한 장을 검출 (추적은 하지 않음)
- decode_jpeg                       : JPEG 바이트 → BGR 이미지 (OpenCV 필요)

검출기는 '추적 없이' 검출만 한다. track_id 는 tracker.ByteTracker 가 붙인다.
(ultralytics 의 model.track() 은 PyTorch 가 필요해 안드로이드에서 쓸 수 없기 때문)
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .config import DetectorConfig

ClassNames = Union[Sequence[str], Mapping[int, str]]

# YOLO26n 사전학습 가중치(COCO 80 클래스)의 클래스 이름. 자체 데이터로 학습한 모델이면 그 이름 목록을 넘긴다.
COCO_CLASSES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


@dataclass
class Detection:
    """검출 하나.

    Attributes:
        bbox: [x1, y1, x2, y2] (원본 해상도 px). 정수로 넣으면 출력에서도 정수로 나간다.
        confidence: 검출 신뢰도 (0~1).
        class_id: 클래스 번호.
        class_name: 클래스 이름.
        track_id: 추적 ID. 추적기가 붙이며, 확정된 트랙에 연결되지 않으면 None.
    """

    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Detection:
        """출력 형식의 dict({"track_id", "class_id", "class_name", "confidence", "bbox"})로 만든다.

        class_name 이 없으면 class_id 를 문자열로 쓰고, confidence 가 없으면 1.0 으로 둔다.
        """
        class_id = int(data.get("class_id", -1))
        tid = data.get("track_id")
        return cls(
            bbox=tuple(data["bbox"]),
            confidence=float(data.get("confidence", 1.0)),
            class_id=class_id,
            class_name=str(data.get("class_name", class_id)),
            track_id=None if tid is None else int(tid),
        )

    def to_dict(self) -> Dict[str, Any]:
        """출력 형식과 같은 키 순서의 dict 로 바꾼다 (값은 가공하지 않음)."""
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
        }

    def is_valid(self) -> bool:
        """bbox 네 값이 모두 유한하고 폭·높이가 0 보다 큰지."""
        try:
            x1, y1, x2, y2 = (float(v) for v in self.bbox)
        except (TypeError, ValueError):
            return False
        return all(math.isfinite(v) for v in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1


def class_name_of(class_id: int, class_names: Optional[ClassNames]) -> str:
    """클래스 번호를 이름으로 바꾼다. 이름 표에 없으면 번호를 문자열로 돌려준다.

    Args:
        class_id: 클래스 번호.
        class_names: 이름 목록(list/tuple) 또는 {번호: 이름} dict. None 이면 COCO_CLASSES.
    """
    names = COCO_CLASSES if class_names is None else class_names
    if isinstance(names, Mapping):
        return str(names.get(class_id, class_id))
    if 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def detections_from_array(array: Any, class_names: Optional[ClassNames] = None) -> List[Detection]:
    """(N, 6) 배열 [x1, y1, x2, y2, confidence, class_id] 를 Detection 목록으로 바꾼다.

    YOLO26 은 NMS 가 필요 없는 구조라 모델 출력이 이미 이 형식에 가깝다 (최대 300개, 신뢰도 순).
    Kotlin(LiteRT)에서 추론했다면 bbox 를 '원본 이미지 px 좌표'로 되돌린 뒤(레터박스 해제) 넘겨야 한다.

    Args:
        array: (N, 6) 이상 열을 가진 배열 또는 중첩 리스트. 7번째 열부터는 무시한다.
        class_names: 클래스 이름 표. None 이면 COCO_CLASSES.

    Returns:
        Detection 목록 (track_id = None).

    Raises:
        ValueError: 열이 6개 미만일 때.
    """
    arr = np.asarray(array, dtype=float)
    if arr.size == 0:
        return []
    arr = arr.reshape(-1, arr.shape[-1])
    if arr.shape[1] < 6:
        raise ValueError(f"detection array must have >= 6 columns, got shape {arr.shape}")
    out = []
    for x1, y1, x2, y2, conf, cls in arr[:, :6]:
        cid = round(float(cls))
        out.append(Detection((float(x1), float(y1), float(x2), float(y2)), float(conf), cid,
                             class_name_of(cid, class_names)))
    return out


def _to_numpy(x: Any) -> np.ndarray:
    """torch.Tensor 나 리스트를 numpy 배열로 바꾼다 (torch 를 import 하지 않고 처리)."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def detections_from_ultralytics_result(result: Any) -> List[Detection]:
    """ultralytics 의 Results 하나(model.predict(...)[0])를 Detection 목록으로 바꾼다.

    Results.boxes 의 xyxy / conf / cls 를 쓰며, bbox 는 이미 원본 이미지 좌표다.
    클래스 이름은 Results.names({번호: 이름})를 쓴다.
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    conf = _to_numpy(boxes.conf).reshape(-1)
    cls = _to_numpy(boxes.cls).reshape(-1)
    names = getattr(result, "names", None) or None
    return [
        Detection(tuple(float(v) for v in b), float(s), int(k), class_name_of(int(k), names))
        for b, s, k in zip(xyxy, conf, cls)
    ]


def as_detections(obj: Any, class_names: Optional[ClassNames] = None) -> List[Detection]:
    """여러 형식의 검출 입력을 Detection 목록으로 통일한다. 입력은 바꾸지 않고 복사본을 만든다.

    받는 형식
        - None                                → []
        - (N, 6) numpy 배열                   → detections_from_array
        - Detection 목록                      → 각각 복사
        - dict 목록 (출력 형식의 detections)  → Detection.from_dict
        - 숫자 6개짜리 행의 목록             → detections_from_array

    bbox 가 잘못된(NaN, 폭·높이 0 이하) 검출은 뺀다.

    Args:
        obj: 검출 입력.
        class_names: 배열 입력일 때 쓸 클래스 이름 표.
    """
    if obj is None:
        return []
    if isinstance(obj, np.ndarray):
        dets = detections_from_array(obj, class_names)
    else:
        items = list(obj)
        if items and not isinstance(items[0], (Detection, Mapping)):
            dets = detections_from_array(items, class_names)
        else:
            dets = [dataclasses.replace(d) if isinstance(d, Detection) else Detection.from_dict(d)
                    for d in items]
    return [d for d in dets if d.is_valid()]


class UltralyticsDetector:
    """ultralytics YOLO 로 이미지 한 장을 검출하는 호출 가능 객체 (PC 시험용).

    안드로이드에서는 PyTorch 를 쓸 수 없으므로 Kotlin(LiteRT)으로 추론하고
    detections_from_array 로 넘기는 구성을 권장한다.

    사용법:
        detector = UltralyticsDetector(DetectorConfig(model_path="yolo26n.pt"))
        detections = detector(bgr_image)
    """

    def __init__(self, config: Optional[DetectorConfig] = None, model: Any = None) -> None:
        """모델을 불러온다.

        Args:
            config: 검출기 설정. None 이면 기본값 (yolo26n.pt, 256×320, conf 0.1).
            model: 이미 만든 ultralytics YOLO 객체 (시험용 주입). None 이면 config.model_path 로 만든다.
        """
        self.cfg = config or DetectorConfig()
        if model is None:
            from ultralytics import YOLO  # 무거운 의존성이라 필요할 때만 import

            model = YOLO(self.cfg.model_path)
        self.model = model

    def __call__(self, image: Any) -> List[Detection]:
        """이미지 한 장을 검출한다.

        Args:
            image: BGR 이미지 (np.ndarray, H×W×3). OpenCV 로 읽은 형식 그대로.

        Returns:
            Detection 목록 (bbox 는 원본 이미지 좌표, track_id = None).
        """
        kwargs: Dict[str, Any] = dict(imgsz=list(self.cfg.imgsz), conf=self.cfg.conf,
                                      max_det=self.cfg.max_det, verbose=False)
        if self.cfg.device is not None:
            kwargs["device"] = self.cfg.device
        result = self.model.predict(image, **kwargs)[0]
        return detections_from_ultralytics_result(result)


def decode_jpeg(data: Union[bytes, bytearray, memoryview]) -> Optional[np.ndarray]:
    """JPEG 바이트를 BGR 이미지(np.ndarray)로 바꾼다. 깨진 데이터면 None.

    ESP32 카메라가 보내는 JPEG 를 받는 부분(통신)은 아직 구현하지 않았고,
    받은 바이트를 이미지로 바꾸는 이 함수만 미리 둔다. opencv-python 이 필요하다.
    """
    import cv2  # 선택 의존성

    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def to_tracker_inputs(detections: Iterable[Detection]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detection 목록을 추적기 입력 배열 세 개로 나눈다.

    Returns:
        (boxes (N, 4), scores (N,), class_ids (N,)) — tracker.ByteTracker.update 의 인자 순서.
    """
    dets = list(detections)
    boxes = np.array([[float(v) for v in d.bbox] for d in dets], dtype=float).reshape(-1, 4)
    scores = np.array([d.confidence for d in dets], dtype=float)
    classes = np.array([d.class_id for d in dets], dtype=int)
    return boxes, scores, classes
