"""
output.py — 위험도 분석 파트(HazardEvaluator.evaluate)에 넘길 tracking_data 를 만든다.

형식 (키 이름과 순서까지 위험도 분석 파트와 합의한 것)
tracking_data = {
    "success": True,                          # 추론 성공 여부
    "frames": [
        {"frame_index": 2, "timestamp": 1791124511.0}      # 최신 프레임 하나 (이미지는 넣지 않음)
    ],
    "tracks": [                               # 최신 프레임에 보인 트랙마다 하나 (track_id 오름차순)
        {"track_id": 1, "class_name": "person", "distance_m": 1.92, "closing_speed_mps": 1.35,
         "bearing_deg": -1.25, "ttc_s": 1.42, "path": "in_path", "reliable": True}
    ]
}

지키는 약속
    - 모든 값은 파이썬 기본형이다 (numpy 배열·스칼라, NaN, inf 없음). json.dumps 도 그대로 된다.
    - class_name 은 합의한 이름(OutputConfig.class_names)만, 소문자·띄어쓰기로 통일해서 낸다 ("fire hydrant").
      그 밖의 클래스(의자, 벤치 등)는 tracks 에 넣지 않는다.
    - distance_m, closing_speed_mps, bearing_deg 는 항상 실수다. None 이 될 수 있는 것은 ttc_s 뿐이다.
    - closing_speed_mps 는 다가오면 +, 멀어지면 − 이고, 사용자의 걷는 속도가 포함된 상대 속도다.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .config import OutputConfig

TRACK_FIELDS = (
    "track_id",
    "class_name",
    "distance_m",
    "closing_speed_mps",
    "bearing_deg",
    "ttc_s",
    "path",
    "reliable",
)


# ---------------------------------------------------------------------------
# 값 정리
# ---------------------------------------------------------------------------
def round_or_none(value: Optional[float], ndigits: int = 2) -> Optional[float]:
    """실수를 ndigits 자리로 반올림한 파이썬 float 를 만든다. None, NaN, ±inf 는 None 으로 바꾼다."""
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, ndigits)


def output_class_name(name: object) -> str:
    """클래스 이름을 위험도 분석 파트와 합의한 표기(소문자, 띄어쓰기)로 바꾼다.

    예: "Fire_Hydrant" → "fire hydrant", "stop-sign" → "stop sign"
    """
    return " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())


def _is_integer(value: Any) -> bool:
    """파이썬 int 또는 numpy 정수형인지 (bool 제외)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return type(value).__name__.startswith(("int", "uint")) and hasattr(value, "item")


def _coord(value: Any) -> Any:
    """bbox 좌표 하나를 정리한다. 정수는 정수로 두고, 실수는 소수 첫째 자리로 반올림한다."""
    if _is_integer(value):
        return int(value)
    return round_or_none(value, 1)


def _field(det: Any, name: str, default: Any = None) -> Any:
    """검출 하나에서 필드를 꺼낸다 (dict 와 속성 객체 모두 지원)."""
    if isinstance(det, Mapping):
        return det.get(name, default)
    return getattr(det, name, default)


def detection_record(det: Any) -> Dict[str, Any]:
    """검출 하나를 dict 로 바꾼다 (pipeline.last_detections 용. tracking_data 에는 들어가지 않는다).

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


# ---------------------------------------------------------------------------
# tracks
# ---------------------------------------------------------------------------
def track_record(tf: Any, config: Optional[OutputConfig] = None, ndigits: int = 2) -> Optional[Dict[str, Any]]:
    """TrackFeatures 하나를 tracks 의 원소(8개 필드)로 바꾼다. 넘길 수 없는 트랙이면 None.

    None 을 돌려주는 경우
        - 합의한 클래스가 아님
        - 거리를 알 수 없고 근사할 근거도 없음 (distance_m 은 필수)
        - 접근 속도를 모르고 config.assumed_closing_mps 도 None 임

    접근 속도를 모르는 트랙(처음 보인 프레임 등)은 config.assumed_closing_mps(기본 1.11, 정지한 물체로 가정)를 넣고
    reliable 을 False 로 낸다.

    Args:
        tf: features.TrackFeatures.
        config: 출력 설정. None 이면 기본값.
        ndigits: 실수 반올림 자리수.
    """
    cfg = config or OutputConfig()
    name = output_class_name(tf.class_name)
    if name not in {output_class_name(c) for c in cfg.class_names}:
        return None
    distance, bearing = round_or_none(tf.distance_m, ndigits), round_or_none(tf.bearing_deg, ndigits)
    if distance is None or bearing is None:
        return None
    closing, reliable = round_or_none(tf.closing_speed_mps, ndigits), bool(tf.reliable)
    if closing is None:
        if cfg.assumed_closing_mps is None:
            return None
        closing, reliable = float(cfg.assumed_closing_mps), False
    return {
        "track_id": int(tf.track_id),
        "class_name": name,
        "distance_m": distance,
        "closing_speed_mps": closing,
        "bearing_deg": bearing,
        "ttc_s": round_or_none(tf.ttc_s, ndigits),
        "path": str(tf.path),
        "reliable": reliable,
    }


def track_records(features: Iterable[Any], config: Optional[OutputConfig] = None) -> List[Dict[str, Any]]:
    """tracks 목록을 만든다: 최신 프레임에 보인 트랙(status == "tracked") 중 넘길 수 있는 것, track_id 오름차순."""
    seen = sorted((f for f in features if f.status == "tracked"), key=lambda f: f.track_id)
    return [r for r in (track_record(f, config) for f in seen) if r is not None]


# ---------------------------------------------------------------------------
# tracking_data
# ---------------------------------------------------------------------------
def build_tracking_data(
    frame_index: Optional[int],
    timestamp: Optional[float],
    tracks: Sequence[Dict[str, Any]] = (),
    success: bool = True,
) -> Dict[str, Any]:
    """위험도 분석 파트로 넘길 tracking_data 를 만든다.

    Args:
        frame_index: 최신 프레임 번호.
        timestamp: 최신 프레임 촬영 시각(초).
        tracks: track_records() 결과.
        success: 추론 성공 여부. 실패한 프레임은 success = False, tracks = [] 이고 frames 는 그대로 채운다.

    Returns:
        {"success", "frames", "tracks"}. frame_index 나 timestamp 를 모르면 frames 는 빈 목록.
    """
    frames = []
    if frame_index is not None and timestamp is not None:
        frames.append({"frame_index": int(frame_index), "timestamp": float(timestamp)})
    return {"success": bool(success), "frames": frames, "tracks": list(tracks) if success else []}
