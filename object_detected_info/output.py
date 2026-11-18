"""
output.py — 위험도 파트로 넘길 출력 dict 를 만든다.

출력 형식 = 기존 형식 그대로 + "tracks"
{
    "frames": [                               # 최근 window_frames(기본 3)개 프레임, 오래된 것부터
        {
            "frame_index": 2,
            "timestamp": 1791124511.0,
            "image": np.ndarray,              # OutputConfig.keep_images 에 따라 None 일 수 있음
            "detections": [
                {"track_id": 1, "class_id": 0, "class_name": "person",
                 "confidence": 0.93, "bbox": [235, 80, 385, 470]}
            ]
        }
    ],
    "image_width": 640,
    "image_height": 480,
    "success": True,
    "tracks": [                               # 최신 프레임에 보인 트랙마다 하나 (track_id 오름차순)
        {"track_id": 1, "class_name": "person", "confidence": 0.88, "distance_m": 1.92,
         "bearing_deg": -1.25, "ttc_s": 1.42, "closing_speed_mps": 1.35,
         "path": "in_path", "reliable": True}
    ]
}

detections 와 tracks 의 차이
    detections: 프레임마다 검출기가 낸 bbox 원본 (+ 추적기가 붙인 track_id, 없으면 None)
    tracks    : 최신 프레임에 보인 트랙마다 최근 1초 관측으로 계산한 위험 지표
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence

TRACK_FIELDS = (
    "track_id",
    "class_name",
    "confidence",
    "distance_m",
    "bearing_deg",
    "ttc_s",
    "closing_speed_mps",
    "path",
    "reliable",
)
KEEP_IMAGE_MODES = ("all", "latest", "none")


# ---------------------------------------------------------------------------
# 숫자 정리
# ---------------------------------------------------------------------------
def round_or_none(value: Optional[float], ndigits: int = 2) -> Optional[float]:
    """실수를 ndigits 자리로 반올림한다. None, NaN, ±inf 는 None 으로 바꾼다.

    위험도 파트가 JSON 등으로 받을 때 NaN 이 섞이면 파싱 오류가 나므로 미리 None 으로 바꾼다.
    """
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, ndigits)


def _is_integer(value: Any) -> bool:
    """파이썬 int 또는 numpy 정수형인지 (bool 제외)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return type(value).__name__.startswith(("int", "uint")) and hasattr(value, "item")


def _coord(value: Any) -> Any:
    """bbox 좌표 하나를 정리한다. 정수는 정수로 두고, 실수는 소수 첫째 자리로 반올림한다.

    예시 데이터처럼 정수 좌표를 넣으면 그대로 나오고, YOLO 의 실수 좌표는 0.1 px 단위로 정리된다.
    """
    if _is_integer(value):
        return int(value)
    return round_or_none(value, 1)


def _field(det: Any, name: str, default: Any = None) -> Any:
    """검출 하나에서 필드를 꺼낸다 (dict 와 속성 객체 모두 지원)."""
    if isinstance(det, Mapping):
        return det.get(name, default)
    return getattr(det, name, default)


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------
def detection_record(det: Any) -> Dict[str, Any]:
    """검출 하나를 출력 형식의 dict 로 바꾼다.

    키 순서는 기존 형식과 같다: track_id, class_id, class_name, confidence, bbox.

    Args:
        det: detector.Detection 또는 같은 키를 가진 dict.

    Returns:
        {"track_id": int|None, "class_id": int, "class_name": str, "confidence": float, "bbox": [x1, y1, x2, y2]}
    """
    tid = _field(det, "track_id")
    return {
        "track_id": None if tid is None else int(tid),
        "class_id": int(_field(det, "class_id", -1)),
        "class_name": str(_field(det, "class_name", "")),
        "confidence": round_or_none(_field(det, "confidence", 0.0), 4),
        "bbox": [_coord(v) for v in _field(det, "bbox")],
    }


def frame_record(frame_index: int, timestamp: float, image: Any, detections: Iterable[Any]) -> Dict[str, Any]:
    """프레임 하나를 출력 형식의 dict 로 바꾼다.

    Args:
        frame_index: 프레임 번호.
        timestamp: 촬영 시각(초).
        image: 원본 이미지 (np.ndarray). 넣지 않으려면 None.
        detections: 이 프레임에 출력할 검출들.

    Returns:
        {"frame_index", "timestamp", "image", "detections"}
    """
    return {
        "frame_index": int(frame_index),
        "timestamp": float(timestamp),
        "image": image,
        "detections": [detection_record(d) for d in detections],
    }


class FrameWindow:
    """최근 N 개 프레임 기록을 보관하는 창 (출력의 "frames").

    keep_images 에 따라 이미지를 남기는 방식이 다르다.
        "all"    : 모든 프레임에 이미지를 남긴다 (합의한 기본 형식).
        "latest" : 최신 프레임에만 남기고, 새 프레임이 들어오면 이전 프레임 이미지는 None 으로 바꾼다.
                   (640×480×3 이미지 한 장이 약 0.9 MB 라 메모리를 아낄 때 사용)
        "none"   : 이미지를 모두 None 으로 둔다.
    """

    def __init__(self, size: int = 3, keep_images: str = "all") -> None:
        """창 크기와 이미지 보관 방식을 정한다.

        Raises:
            ValueError: keep_images 가 "all" / "latest" / "none" 이 아닐 때.
        """
        if keep_images not in KEEP_IMAGE_MODES:
            raise ValueError(f"keep_images must be one of {KEEP_IMAGE_MODES}, got {keep_images!r}")
        self.keep_images = keep_images
        self._frames: Deque[Dict[str, Any]] = deque(maxlen=max(1, int(size)))

    def __len__(self) -> int:
        """보관 중인 프레임 수."""
        return len(self._frames)

    def clear(self) -> None:
        """보관 중인 프레임을 모두 지운다."""
        self._frames.clear()

    def push(self, record: Dict[str, Any]) -> None:
        """새 프레임 기록을 넣는다. 창이 가득 차면 가장 오래된 프레임이 빠진다.

        Args:
            record: frame_record() 로 만든 dict.
        """
        record = dict(record)
        if self.keep_images == "none":
            record["image"] = None
        elif self.keep_images == "latest" and self._frames:
            self._frames[-1] = {**self._frames[-1], "image": None}
        self._frames.append(record)

    def frames(self) -> List[Dict[str, Any]]:
        """출력용 프레임 목록 (오래된 것부터).

        각 dict 는 복사본이라, 이후 push 로 창이 바뀌어도 이미 내보낸 출력은 바뀌지 않는다.
        """
        return [dict(fr) for fr in self._frames]


# ---------------------------------------------------------------------------
# tracks
# ---------------------------------------------------------------------------
def select_output_tracks(features: Iterable[Any]) -> List[Any]:
    """tracks 에 넣을 트랙을 고른다: 최신 프레임에 보인 트랙(status == "tracked") 전부.

    클래스·거리·경로·신뢰도로는 거르지 않는다. 그 판단은 위험도 파트가 한다.
    잠깐 사라진(lost) 트랙은 넣지 않는다.

    Args:
        features: features.TrackFeatures 목록.

    Returns:
        track_id 오름차순 목록.
    """
    return sorted((f for f in features if f.status == "tracked"), key=lambda f: f.track_id)


def track_record(tf: Any, ndigits: int = 2) -> Dict[str, Any]:
    """TrackFeatures 하나를 위험도 파트용 9개 필드 dict 로 바꾼다.

    필드
        track_id          : 추적 ID (detections 의 track_id 와 같음)
        class_name        : 최근 1초 동안 신뢰도 합이 가장 큰 클래스
        confidence        : 최근 1초 검출 신뢰도 평균
        distance_m        : 지금 거리(m), 추정 불가면 None
        bearing_deg       : 지금 방위각(도). 0 = 정면, + 오른쪽, − 왼쪽
        ttc_s             : 충돌까지 남은 시간(s). 다가오지 않으면 None
        closing_speed_mps : 접근 속도(m/s). + 다가옴, − 멀어짐
        path              : "in_path" / "entering" / "crossing" / "leaving" / "clear"
        reliable          : 위 지표를 믿을 만한지 (TrackFeatures.reliable)

    Args:
        tf: features.TrackFeatures.
        ndigits: 실수 반올림 자리수 (기본 2).
    """
    return {
        "track_id": int(tf.track_id),
        "class_name": tf.class_name,
        "confidence": round_or_none(tf.confidence_mean, ndigits),
        "distance_m": round_or_none(tf.distance_m, ndigits),
        "bearing_deg": round_or_none(tf.bearing_deg, ndigits),
        "ttc_s": round_or_none(tf.ttc_s, ndigits),
        "closing_speed_mps": round_or_none(tf.closing_speed_mps, ndigits),
        "path": tf.path,
        "reliable": bool(tf.reliable),
    }


# ---------------------------------------------------------------------------
# 전체 출력
# ---------------------------------------------------------------------------
def build_output(
    frames: Sequence[Dict[str, Any]],
    image_width: int,
    image_height: int,
    tracks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """정상 처리 결과를 출력 dict 로 묶는다.

    키 순서: frames, image_width, image_height, success, tracks (기존 형식 뒤에 tracks 추가).
    """
    return {
        "frames": list(frames),
        "image_width": int(image_width),
        "image_height": int(image_height),
        "success": True,
        "tracks": list(tracks),
    }


def failure_output(image_width: int = 0, image_height: int = 0) -> Dict[str, Any]:
    """처리 실패(이미지 없음, 검출기 오류 등) 시의 출력. 키는 정상 출력과 같고 success 만 False.

    위험도 파트는 success 가 False 면 이번 결과를 쓰지 않고 이전 판단을 유지하거나 경고만 내면 된다.
    """
    return {
        "frames": [],
        "image_width": int(image_width),
        "image_height": int(image_height),
        "success": False,
        "tracks": [],
    }


def to_jsonable(obj: Any) -> Any:
    """출력 dict 를 json.dumps 할 수 있게 바꾼다 (로그·디버깅용, 원본은 바꾸지 않음).

    - np.ndarray      → "<ndarray shape=(480, 640, 3) dtype=uint8>" 같은 요약 문자열
    - numpy 스칼라    → 파이썬 숫자
    - NaN, ±inf       → None
    - tuple           → list
    """
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if getattr(obj, "ndim", None) == 0 and hasattr(obj, "item"):
        obj = obj.item()
    elif hasattr(obj, "shape") and hasattr(obj, "dtype"):
        return f"<ndarray shape={tuple(obj.shape)} dtype={obj.dtype}>"
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj
