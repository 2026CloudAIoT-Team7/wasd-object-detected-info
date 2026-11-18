"""
simulation.py — 시험용 장면 생성기.

핀홀 카메라(높이 1.2 m, 5° 숙임)로 3차원 물체의 움직임을 투영해 bbox 를 만든다.
정답(실제 거리·속도)을 알고 있으므로 추정값의 오차를 직접 확인할 수 있다.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from object_detected_info.config import CameraModel

CAM = CameraModel(640, 480, hfov_deg=70.0, height_m=1.2, pitch_deg=5.0)


def project(cam: CameraModel, x_m: float, d_m: float, y_up_m: float) -> Tuple[float, float]:
    """월드 점을 화면 좌표로 투영한다.

    Args:
        cam: 카메라 모델.
        x_m: 오른쪽(+) 좌우 위치.
        d_m: 앞쪽 수평 거리.
        y_up_m: 지면에서의 높이.

    Returns:
        (u, v) 픽셀 좌표.
    """
    th = math.radians(cam.pitch_deg)
    y = cam.height_m - y_up_m                      # 카메라 기준 아래쪽(+)
    y_c = y * math.cos(th) - d_m * math.sin(th)
    z_c = y * math.sin(th) + d_m * math.cos(th)
    return cam.cx + cam.fx * x_m / z_c, cam.cy + cam.fy * y_c / z_c


def bbox_of(cam: CameraModel, x_m: float, d_m: float, height_m: float, width_m: float) -> List[float]:
    """지면에 선 직육면체(폭 width_m, 높이 height_m)의 bbox [x1, y1, x2, y2] 를 만든다."""
    u1, v_bottom = project(cam, x_m - width_m / 2, d_m, 0.0)
    u2, _ = project(cam, x_m + width_m / 2, d_m, 0.0)
    _, v_top = project(cam, x_m, d_m, height_m)
    return [u1, v_top, u2, v_bottom]


def clamp(bbox: Sequence[float], width: int = 640, height: int = 480) -> Optional[List[float]]:
    """bbox 를 화면 안으로 자른다. 화면 밖으로 완전히 나가면 None."""
    x1, y1, x2, y2 = bbox
    if x2 <= 0 or x1 >= width or y2 <= 0 or y1 >= height:
        return None
    return [max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)]


def scene_detections(
    objs: Sequence[Dict], t: float, user_speed: float = 0.0, noise_px: float = 0.0,
    rng: Optional[random.Random] = None, with_track_id: bool = True, cam: CameraModel = CAM,
) -> Tuple[List[Dict], Dict[int, Dict[str, float]]]:
    """시각 t 의 장면을 검출 목록으로 만든다.

    Args:
        objs: 물체 목록. 각 dict 키:
            id, cls, X0(처음 좌우 위치), D0(처음 거리), vX(좌우 속도), vZ(물체 자체의 접근 속도),
            H(실제 높이), W(실제 폭), conf(검출 신뢰도, 기본 0.9)
        t: 시각(초, 0 부터).
        user_speed: 사용자 보행 속도(m/s). 모든 물체의 접근 속도에 더해진다.
        noise_px: bbox 좌표에 더할 가우시안 잡음 표준편차(px).
        rng: 잡음용 난수 생성기.
        with_track_id: True 면 정답 id 를 track_id 로 넣는다 (추적기 없이 특징만 시험할 때).
        cam: 카메라 모델.

    Returns:
        (검출 dict 목록, {id: 정답}) — 정답 키: X, D, closing, vX
    """
    rng = rng or random.Random(0)
    dets, truth = [], {}
    for o in objs:
        x = o["X0"] + o.get("vX", 0.0) * t
        d = o["D0"] - (o.get("vZ", 0.0) + user_speed) * t
        truth[o["id"]] = {"X": x, "D": d, "closing": o.get("vZ", 0.0) + user_speed, "vX": o.get("vX", 0.0)}
        if d <= 0.05:
            continue
        b = bbox_of(cam, x, d, o["H"], o["W"])
        if noise_px:
            b = [c + rng.gauss(0.0, noise_px) for c in b]
        b = clamp(b, cam.image_width, cam.image_height)
        if b is None:
            continue
        dets.append({
            "track_id": o["id"] if with_track_id else None,
            "class_id": o.get("class_id", 0),
            "class_name": o["cls"],
            "confidence": o.get("conf", 0.9),
            "bbox": b,
        })
    return dets, truth


def simulate_features(objs, fps=10.0, duration=1.0, user_speed=0.0, noise_px=0.0, seed=0, extractor=None):
    """특징 추출기만으로 장면을 재생한다 (track_id 는 정답 id).

    Returns:
        (마지막 프레임의 TrackFeatures 목록, 마지막 시각의 정답)
    """
    from object_detected_info.features import HazardFeatureExtractor

    rng = random.Random(seed)
    ex = extractor or HazardFeatureExtractor(CAM)
    n = round(duration * fps) + 1
    feats, truth = [], {}
    for k in range(n):
        t = k / fps
        dets, truth = scene_detections(objs, t, user_speed, noise_px, rng)
        feats = ex.update(k, 1000.0 + t, dets)
    return feats, truth


def example_window(with_images: bool = True) -> Dict:
    """대화에서 정한 예시 입력 (3프레임, 사람 1명 접근 + 자동차 1대 오른쪽으로 이탈)."""
    image = None
    if with_images:
        import numpy as np

        image = np.zeros((480, 640, 3), dtype=np.uint8)
    return {
        "frames": [
            {"frame_index": 0, "timestamp": 1791124510.0, "image": image, "detections": [
                {"track_id": 1, "class_id": 0, "class_name": "person", "confidence": 0.82,
                 "bbox": [270, 150, 350, 380]},
                {"track_id": 2, "class_id": 2, "class_name": "car", "confidence": 0.67,
                 "bbox": [480, 220, 630, 350]}]},
            {"frame_index": 1, "timestamp": 1791124510.5, "image": image, "detections": [
                {"track_id": 1, "class_id": 0, "class_name": "person", "confidence": 0.88,
                 "bbox": [255, 120, 365, 420]},
                {"track_id": 2, "class_id": 2, "class_name": "car", "confidence": 0.58,
                 "bbox": [560, 225, 640, 345]}]},
            {"frame_index": 2, "timestamp": 1791124511.0, "image": image, "detections": [
                {"track_id": 1, "class_id": 0, "class_name": "person", "confidence": 0.93,
                 "bbox": [235, 80, 385, 470]}]},
        ],
        "image_width": 640,
        "image_height": 480,
        "success": True,
    }


def by_id(features, track_id):
    """TrackFeatures 목록에서 track_id 로 하나를 찾는다."""
    return next(f for f in features if f.track_id == track_id)


def rel_err(est: float, true: float) -> float:
    """상대 오차 |est − true| / |true|."""
    return abs(est - true) / abs(true)
