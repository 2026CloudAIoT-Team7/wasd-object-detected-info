"""
run_video.py — PC 웹캠·카메라 스트림·동영상 파일로 전체 흐름(검출 → 추적 → 지표 → 출력)을 시험한다.

필요 패키지: ultralytics, opencv-python  (설치는 README 의 'PC 웹캠·동영상으로 시험' 참고)

실행 예:
    python examples/run_video.py --source 0 --show                          # 노트북 웹캠 (0 = 첫 번째 카메라)
    python examples/run_video.py --source 0 --show --height 1.0 --pitch 0   # 책상 위 노트북 (높이 약 1 m, 정면)
    python examples/run_video.py --source http://192.168.0.10:8080/video --show   # 스마트폰 IP 카메라·ESP32-CAM
    python examples/run_video.py --source walk.mp4 --show --save out.mp4    # 동영상 파일 + 결과 영상 저장

실시간 소스 (웹캠 번호, /dev/video*, http:// · rtsp:// 스트림)
    별도 스레드가 카메라를 계속 읽어 가장 최근 프레임 하나만 남기고, 본 루프는 --fps(기본 10) 간격으로
    그 프레임을 처리한다. 처리가 느려도 밀린 프레임을 처리하지 않으므로 지연이 쌓이지 않고, 처리 간격이
    실제 시스템(ESP32 카메라 → 폰, 약 10 FPS)과 추적기 설정(TrackerConfig.frame_rate)에 맞는다.
    timestamp 는 프레임을 받은 직후의 유닉스 시각(초)이다. 처리 시각이 아니라 촬영 시각에 가깝고,
    시스템 시계를 중간에 고쳐도 거꾸로 가지 않도록 단조 시계에 시작할 때의 차이를 더해 만든다.

동영상 파일
    모든 프레임을 순서대로 처리하고, timestamp 는 처리 속도와 상관없이 '영상 안의 시각'(프레임 번호 / FPS)이다.

결과 화면 (--show, --save)
    박스 색 = 경로 판정: 빨강 in_path, 주황 entering, 노랑 crossing, 파랑 leaving, 초록 clear,
    회색 = 위험도 분석 파트로 넘기지 않는 검출 (아직 ID 가 없거나 합의한 9종 클래스가 아님)
    박스 라벨에 카메라 움직임을 보정한 물체 상태(moving, stationary, unknown)를 표시한다.
    추적 ID를 아직 받지 못한 검출은 untracked로 표시한다.
    --recover-motion을 켜면 복구 후보를 자주색으로 그린다. observed는 검출 좌표, propagated는 이어 추정한 좌표다.
    --moving-only는 이동으로 판정된 박스만 원본 화면에 그린다.
    가는 박스와 '?' = reliable False.  왼쪽 위 = 트랙별 지표와 reliable False 원인.
    흰 사다리꼴 = 진행 통로(좌우 ±0.6 m, 8 m 까지)를 카메라 높이·기울기로 바닥에 투영한 것.
    키: q / Esc = 종료,  Space = 일시정지·재개,  r = 추적 상태 초기화

걸음 흔들림 보정
    카메라 각도를 영상 광류로 재서(motion.VisualRotationEstimator) 걸음 때문에 생기는 좌우·상하 흔들림을 뺀다.
    --no-stabilize 는 경로 계산의 걸음 흔들림 보정을 끈다. --no-motion-labels 는 물체 움직임 판정을 끈다.

위험도 분석 파트 연동
    hazard_evaluator 모듈을 불러올 수 있으면(저장소 루트에 hazard_evaluator.py 를 두거나 설치) HazardEvaluator 를
    루프 밖에서 한 번만 만들고, 프레임마다 evaluate(tracking_data) 를 부른다. 없으면 tracking_data 만 출력한다.

표준 출력에는 프레임마다 {"frame_index", "timestamp", "ms", "success", "tracks"} (평가했으면 "result" 도)를
한 줄 JSON 으로 쓴다 (--quiet 로 끔). 움직임 판정을 켜면 각 트랙에 motion_state 를 함께 출력한다.
--recover-motion을 켜면 recovered_movements에 복구 후보를 함께 출력한다.
진행 상황 안내는 표준 오류로 쓴다.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import logging
import math
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from object_detected_info import (
    UNRELIABLE_FLAGS,
    CameraModel,
    CorridorConfig,
    DetectorConfig,
    HazardPipeline,
    TrackerConfig,
    UltralyticsDetector,
    VisualRotationEstimator,
)
from object_detected_info.geometry import ground_range

WINDOW_NAME = "object-detected-info"
STREAM_PREFIXES = ("http://", "https://", "rtsp://", "rtmp://", "udp://", "tcp://")
FONT = cv2.FONT_HERSHEY_SIMPLEX
KEY_ESC = 27
MAX_PANEL_TRACKS = 8
CLOCK_OFFSET = time.time() - time.monotonic()  # 단조 시계 → 유닉스 시각 (시작할 때 한 번만 잰다)

PATH_COLORS = {  # BGR
    "in_path": (0, 0, 255),
    "entering": (0, 128, 255),
    "crossing": (0, 255, 255),
    "leaving": (255, 128, 0),
    "clear": (0, 200, 0),
}
UNTRACKED_COLOR = (160, 160, 160)
RECOVERY_COLOR = (219, 98, 211)
MOTION_COLOR = (57, 146, 255)
CORRIDOR_COLOR = (235, 235, 235)
WHITE = (255, 255, 255)


def parse_args() -> argparse.Namespace:
    """명령행 인자를 읽는다."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0",
                   help="웹캠 번호(0, 1, …), 장치 경로(/dev/video0), 스트림 URL(http://…, rtsp://…) 또는 동영상 경로")
    p.add_argument("--model", default="yolo26n.pt", help="YOLO 가중치 (.pt / .onnx / .tflite)")
    p.add_argument("--imgsz", type=int, nargs=2, default=(256, 320), metavar=("H", "W"), help="모델 입력 크기")
    p.add_argument("--conf", type=float, default=0.1, help="검출 최소 신뢰도 (ByteTrack 저신뢰 연결용으로 낮게)")
    p.add_argument("--hfov", type=float, default=70.0, help="카메라 수평 화각(도)")
    p.add_argument("--height", type=float, default=1.2, help="카메라 지면 높이(m)")
    p.add_argument("--pitch", type=float, default=5.0, help="카메라가 아래로 숙인 각도(도)")
    p.add_argument("--fps", type=float, default=10.0,
                   help="실시간 소스의 처리 FPS (기본 10). 동영상은 파일의 FPS 를 모를 때만 사용")
    p.add_argument("--cam-size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"),
                   help="웹캠에 요청할 해상도 (기본 640 480 = ESP32 VGA). 0 0 이면 카메라 기본값")
    p.add_argument("--show", action="store_true", help="결과 화면 표시 (q 또는 Esc 로 종료)")
    p.add_argument("--save", metavar="PATH", help="결과 화면을 동영상으로 저장 (예: out.mp4)")
    p.add_argument("--no-stabilize", action="store_true", help="경로 계산의 걸음 흔들림 보정을 끈다")
    p.add_argument("--no-motion-labels", action="store_true", help="물체 움직임 판정과 라벨을 끈다")
    p.add_argument("--recover-motion", action="store_true", help="놓친 움직임 후보의 보조 복구와 출력을 켠다")
    p.add_argument("--moving-only", action="store_true", help="영상에는 moving 박스만 표시한다")
    p.add_argument("--quiet", action="store_true", help="프레임마다 출력하는 JSON 을 끈다")
    p.add_argument("--max-frames", type=int, default=0, help="이 프레임 수만큼만 처리 (0 = 끝까지)")
    args = p.parse_args()
    if args.fps <= 0:
        p.error("--fps 는 0 보다 커야 합니다")
    return args


def log(message: str) -> None:
    """진행 상황을 표준 오류로 알린다 (표준 출력은 JSON 줄 전용)."""
    print(f"[run_video] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# 영상 소스
# ---------------------------------------------------------------------------
def resolve_source(source: str) -> Tuple[Any, bool, bool]:
    """--source 를 VideoCapture 인자로 바꾸고, 실시간 소스인지와 카메라 장치인지 판단한다.

    Returns:
        (VideoCapture 에 넘길 값, 실시간 여부, 카메라 장치 여부)
            "0", "1", …            → 웹캠 번호                (실시간, 장치)
            "/dev/video2" 등       → 같은 번호의 웹캠          (실시간, 장치)  /dev/v4l/by-id/… 링크도 따라간다
            "http://…", "rtsp://…" → 네트워크 스트림           (실시간)        스마트폰 IP 카메라, ESP32-CAM 등
            그 밖                  → 동영상 파일
    """
    if source.isdigit():
        return int(source), True, True
    if source.startswith("/dev/"):
        match = re.fullmatch(r"/dev/video(\d+)", os.path.realpath(source))
        return (int(match.group(1)) if match else source), True, True
    if source.lower().startswith(STREAM_PREFIXES):
        return source, True, False
    return source, False, False


def open_error_message(source: str, is_device: bool) -> str:
    """영상 소스를 열지 못했을 때 원인을 찾는 데 도움이 되는 안내문을 만든다."""
    lines = [f"영상 소스를 열 수 없습니다: {source}"]
    if is_device and sys.platform.startswith("linux") and not glob.glob("/dev/video*"):
        lines += [
            "  /dev/video* 장치가 없습니다. 운영체제가 카메라를 인식하지 못한 상태입니다 (코드 문제가 아님).",
            "  최근 노트북 내장 카메라 중 MIPI 방식(Intel IPU6 등)은 전용 드라이버를 설치해야 /dev/video* 가 생깁니다.",
            "  USB 웹캠, 스마트폰 IP 카메라 앱(--source http://…), 동영상 파일(--source 경로)로도 시험할 수 있습니다.",
        ]
    elif is_device:
        devices = sorted(glob.glob("/dev/video*"))
        if devices:
            lines.append(f"  연결된 카메라 장치: {', '.join(devices)}")
        lines.append("  다른 번호(--source 1 등)를 넣어 보거나, 카메라를 쓰는 다른 프로그램을 닫고 다시 시도하세요.")
    elif "://" in source:
        lines.append("  주소가 맞는지, 같은 네트워크에 연결되어 있는지 먼저 브라우저로 열어 확인하세요.")
    elif not os.path.exists(source):
        lines.append("  파일이 없습니다. 경로를 확인하세요.")
    return "\n".join(lines)


class LatestFrameReader:
    """실시간 소스를 별도 스레드에서 계속 읽어 가장 최근 프레임 하나만 보관한다.

    cap.read() 는 드라이버 버퍼에 쌓인 오래된 프레임부터 돌려주므로, 처리가 카메라보다 느리면
    화면과 timestamp 가 실제보다 수백 ms 늦어진다. 스레드가 쉬지 않고 읽어 최신 프레임만 남기면
    처리할 때마다 가장 최근 장면을 쓰고, timestamp(받은 직후의 시각)도 촬영 시각에 가깝게 유지된다.
    """

    def __init__(self, cap: Any) -> None:
        """읽기 스레드를 시작한다."""
        self._cap = cap
        self._cond = threading.Condition()
        self._frame: Any = None
        self._stamp = 0.0
        self._seq = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="frame-reader", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        """프레임을 받을 때마다 받은 시각과 함께 바꿔 넣는다. 읽기 실패(장치 분리, 스트림 끊김) 시 멈춘다."""
        while self._running:
            ok, frame = self._cap.read()
            stamp = time.monotonic() + CLOCK_OFFSET
            with self._cond:
                if ok:
                    self._frame, self._stamp = frame, stamp
                    self._seq += 1
                else:
                    self._running = False
                self._cond.notify_all()

    def latest(self, after_seq: int, timeout: float) -> Optional[Tuple[int, Any, float]]:
        """after_seq 번보다 새 프레임을 돌려준다. 아직 없으면 올 때까지 최대 timeout 초 기다린다.

        Returns:
            (프레임 일련번호, BGR 이미지, 받은 시각) 또는 None (소스가 끝났거나 시간 초과).
        """
        with self._cond:
            self._cond.wait_for(lambda: self._seq > after_seq or not self._running, timeout)
            if self._seq <= after_seq:
                return None
            return self._seq, self._frame, self._stamp

    def stop(self) -> bool:
        """읽기 스레드를 멈춘다. 스레드가 끝났으면 True (그때만 cap.release() 해도 안전하다)."""
        self._running = False
        self._thread.join(timeout=2.0)
        return not self._thread.is_alive()


class VideoSource:
    """영상 소스 하나. read() 는 (BGR 이미지, timestamp) 를, 끝나면 None 을 돌려준다."""

    def __init__(self, source: str, cam_size: Sequence[int], fps: float) -> None:
        """소스를 연다.

        Args:
            source: --source 값 (웹캠 번호, 장치 경로, 스트림 URL, 동영상 경로).
            cam_size: 웹캠에 요청할 해상도 (W, H). 0 이 있으면 요청하지 않는다.
            fps: 실시간 소스의 처리 FPS. 동영상은 파일의 FPS 를 쓰고, 알 수 없을 때만 이 값을 쓴다.

        Raises:
            SystemExit: 소스를 열 수 없을 때 (원인 안내문과 함께).
        """
        target, self.live, is_device = resolve_source(source)
        self.cap = cv2.VideoCapture(target)
        if not self.cap.isOpened():
            self.cap.release()
            raise SystemExit(open_error_message(source, is_device))
        self.requested_size: Optional[Tuple[int, int]] = None
        if is_device and min(cam_size) > 0:
            self.requested_size = (int(cam_size[0]), int(cam_size[1]))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_size[1])
        file_fps = 0.0 if self.live else float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = file_fps if file_fps > 0 else float(fps)  # NaN 도 여기서 걸러진다
        self._index = 0
        self._seq = 0
        self._reader = LatestFrameReader(self.cap) if self.live else None

    def read(self, timeout: float = 5.0) -> Optional[Tuple[Any, float]]:
        """다음에 처리할 프레임과 timestamp(초)를 돌려준다.

        실시간 소스는 아직 처리하지 않은 가장 최근 프레임과 받은 시각을,
        동영상은 다음 프레임과 영상 안의 시각(프레임 번호 / FPS)을 돌려준다.
        """
        if self._reader is not None:
            item = self._reader.latest(self._seq, timeout)
            if item is None:
                return None
            self._seq, frame, stamp = item
            return frame, stamp
        ok, frame = self.cap.read()
        if not ok:
            return None
        stamp = self._index / self.fps
        self._index += 1
        return frame, stamp

    def close(self) -> None:
        """읽기 스레드를 멈추고 장치를 놓는다."""
        if self._reader is not None and not self._reader.stop():
            return  # 스레드가 아직 cap.read() 안에 있으면 해제하지 않는다 (프로세스가 끝날 때 정리된다)
        self.cap.release()


# ---------------------------------------------------------------------------
# 결과 화면
# ---------------------------------------------------------------------------
def fmt(value: Optional[float], unit: str, digits: int = 1, sign: bool = False) -> str:
    """수치를 단위와 함께 짧게 쓴다. None 이면 '-'."""
    if value is None:
        return "-"
    value = round(value, digits) + 0.0  # -0.0 → 0.0 ("-0deg" 대신 "+0deg")
    return f"{value:{'+' if sign else ''}.{digits}f}{unit}"


def text_color(background: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """배경색 위에서 읽기 쉬운 글자색 (밝은 배경 → 검정, 어두운 배경 → 흰색)."""
    b, g, r = background
    return (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 128 else WHITE


def put_label(img: Any, text: str, x: int, y: int, color: Tuple[int, int, int]) -> None:
    """박스 위쪽에 색 배경 라벨을 쓴다 (화면 위로 넘치면 박스 안쪽에)."""
    (tw, th), base = cv2.getTextSize(text, FONT, 0.45, 1)
    top = y - th - base - 3
    if top < 0:
        top = max(0, y)
    x = max(0, min(x, img.shape[1] - tw - 4))
    cv2.rectangle(img, (x, top), (x + tw + 4, top + th + base + 3), color, cv2.FILLED)
    cv2.putText(img, text, (x + 2, top + th + 1), FONT, 0.45, text_color(color), 1, cv2.LINE_AA)


def project_ground(camera: CameraModel, x_m: float, z_m: float) -> Optional[Tuple[int, int]]:
    """바닥 위 점(좌우 X, 앞쪽 Z, m)을 화면 좌표 (u, v)로 투영한다. geometry.ground_range 의 역계산이다.

    카메라가 높이 H 에서 아래로 θ 숙였을 때 카메라 좌표는
        y_c = H·cosθ − Z·sinθ (아래 +),  z_c = H·sinθ + Z·cosθ (광축 방향)
    이고 u = cx + fx·X / z_c,  v = cy + fy·y_c / z_c 이다.
    """
    pitch = math.radians(camera.pitch_deg)
    y_c = camera.height_m * math.cos(pitch) - z_m * math.sin(pitch)
    z_c = camera.height_m * math.sin(pitch) + z_m * math.cos(pitch)
    if z_c <= 1e-3:
        return None
    return round(camera.cx + camera.fx * x_m / z_c), round(camera.cy + camera.fy * y_c / z_c)


def draw_corridor(img: Any, camera: CameraModel, corridor: CorridorConfig) -> None:
    """진행 통로(좌우 ±half_width_m, max_range_m 까지)를 바닥에 투영해 그리고 2 m 마다 거리를 적는다.

    실제 판정은 물체 반폭을 더한 폭으로 하므로 그림보다 조금 넓다. 카메라 높이·기울기(--height, --pitch)가
    실제와 다르면 그림도 실제 바닥과 어긋난다 (그만큼 지면 기하 거리도 틀린다).
    """
    z_near = ground_range(camera, camera.image_height - 1)  # 화면 맨 아래 행에 보이는 바닥까지의 거리
    z_far = corridor.max_range_m
    if z_near is None or z_near >= z_far:
        return
    half = corridor.half_width_m
    for x in (-half, half):
        near, far = project_ground(camera, x, z_near), project_ground(camera, x, z_far)
        if near is not None and far is not None:
            cv2.line(img, near, far, CORRIDOR_COLOR, 1, cv2.LINE_AA)
    ticks = [2.0 * k for k in range(1, int(z_far // 2.0) + 1)]
    if not ticks or ticks[-1] < z_far:
        ticks.append(z_far)
    for z in ticks:
        left, right = project_ground(camera, -half, z), project_ground(camera, half, z)
        if z <= z_near or left is None or right is None:
            continue
        cv2.line(img, left, right, CORRIDOR_COLOR, 1, cv2.LINE_AA)
        cv2.putText(img, f"{z:g}m", (right[0] + 4, right[1] + 4), FONT, 0.35, CORRIDOR_COLOR, 1, cv2.LINE_AA)


def draw_detection(img: Any, det: Dict[str, Any], track: Optional[Dict[str, Any]]) -> None:
    """검출 박스 하나와 라벨(ID, 클래스, 움직임 상태, 거리, TTC)을 그린다.

    색은 경로 판정, 가는 선은 reliable False 이거나 위험도 분석 파트로 넘기지 않는 검출(track = None)이다.
    """
    x1, y1, x2, y2 = (round(float(v)) for v in det["bbox"])
    if track is None:
        color, thickness = UNTRACKED_COLOR, 1
        label = f'{det["class_name"]} {det["confidence"] or 0.0:.2f}'
        if det["track_id"] is not None:
            label = f'#{det["track_id"]} {label}'
    else:
        color = PATH_COLORS.get(track["path"], UNTRACKED_COLOR)
        thickness = 2 if track["reliable"] else 1
        label = (f'#{track["track_id"]} {track["class_name"]} '
                 f'{fmt(track["distance_m"], "m")} {fmt(track["ttc_s"], "s")}')
        if not track["reliable"]:
            label += " ?"
    motion_state = det.get("motion_state")
    if motion_state is not None:
        label += f" [{motion_state if det['track_id'] is not None else 'untracked'}]"
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    put_label(img, label, x1, y1, color)


def draw_recovered_movement(img: Any, record: Dict[str, Any]) -> None:
    """검출에 기반한 복구는 실선으로, 이어 추정한 복구는 점선으로 그린다."""
    x1, y1, x2, y2 = (round(float(v)) for v in record["bbox"])
    observed = record["observed"]
    if observed:
        cv2.rectangle(img, (x1, y1), (x2, y2), RECOVERY_COLOR, 2)
    else:
        for x in range(x1, x2, 12):
            end = min(x2, x + 6)
            cv2.line(img, (x, y1), (end, y1), RECOVERY_COLOR, 1)
            cv2.line(img, (x, y2), (end, y2), RECOVERY_COLOR, 1)
        for y in range(y1, y2, 12):
            end = min(y2, y + 6)
            cv2.line(img, (x1, y), (x1, end), RECOVERY_COLOR, 1)
            cv2.line(img, (x2, y), (x2, end), RECOVERY_COLOR, 1)
    source = "observed" if observed else "propagated"
    if record.get("motion_evidence") == "dense":
        source += ", dense"
    label = f'R{record["motion_recovery_id"]} {record["class_name"]} [moving, {source}]'
    put_label(img, label, x1, y1, RECOVERY_COLOR)


def track_text(track: Dict[str, Any], flags: Sequence[str]) -> str:
    """패널에 쓰는 트랙 한 줄: ID, 클래스, 거리, 방위각, TTC, 접근 속도, 경로 판정, reliable False 원인."""
    text = (f'#{track["track_id"]} {track["class_name"]}  {fmt(track["distance_m"], "m")}  '
            f'{fmt(track["bearing_deg"], "deg", 0, sign=True)}  TTC {fmt(track["ttc_s"], "s")}  '
            f'{fmt(track["closing_speed_mps"], "m/s", sign=True)}  {track["path"]}')
    if not track["reliable"]:
        text += "  ? " + ",".join(f for f in flags if f in UNRELIABLE_FLAGS)
    return text


def draw_panel(img: Any, lines: List[Tuple[str, Optional[Tuple[int, int, int]]]]) -> None:
    """왼쪽 위에 어두운 배경을 깔고 흰 글자로 여러 줄을 쓴다.

    lines = [(문자열, 표시 색 또는 None), …]. 표시 색이 있으면 줄 앞에 그 색(경로 판정)의 네모를 그린다.
    """
    scale, marker = 0.4, 14
    sizes = [cv2.getTextSize(text, FONT, scale, 1)[0] for text, _ in lines]
    step = max(h for _, h in sizes) + 8
    x0, y0 = 4, 4
    x1 = min(img.shape[1], x0 + marker + max(w for w, _ in sizes) + 10)
    y1 = min(img.shape[0], y0 + step * len(lines) + 4)
    roi = img[y0:y1, x0:x1]
    roi[:] = roi // 3
    for i, (text, color) in enumerate(lines):
        x, y = x0 + 5, y0 + step * (i + 1) - 3
        if color is not None:
            cv2.rectangle(img, (x, y - 9), (x + 8, y - 1), color, cv2.FILLED)
            x += marker
        cv2.putText(img, text, (x, y), FONT, scale, WHITE, 1, cv2.LINE_AA)


def draw_legend(img: Any) -> None:
    """왼쪽 아래에 경로 판정 색 범례를 그린다."""
    scale = 0.4
    items = [*PATH_COLORS.items(), ("not sent", UNTRACKED_COLOR)]
    widths = [cv2.getTextSize(name, FONT, scale, 1)[0][0] for name, _ in items]
    y1 = img.shape[0] - 4
    roi = img[max(0, y1 - 18):y1, 4:min(img.shape[1], 8 + sum(widths) + 24 * len(items))]
    roi[:] = roi // 3
    x = 8
    for (name, color), width in zip(items, widths):
        cv2.rectangle(img, (x, y1 - 13), (x + 9, y1 - 4), color, cv2.FILLED)
        cv2.putText(img, name, (x + 13, y1 - 5), FONT, scale, color, 1, cv2.LINE_AA)
        x += width + 24


def draw_banner(img: Any, text: str) -> None:
    """화면 가운데에 큰 안내 문구를 쓴다 (일시정지 표시)."""
    (tw, th), base = cv2.getTextSize(text, FONT, 0.7, 2)
    x, y = (img.shape[1] - tw) // 2, img.shape[0] // 2
    cv2.rectangle(img, (x - 10, y - th - 10), (x + tw + 10, y + base + 10), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (x, y), FONT, 0.7, WHITE, 2, cv2.LINE_AA)


def draw(img: Any, tracking_data: Dict[str, Any], pipeline: HazardPipeline, corridor: CorridorConfig,
         status: str) -> Any:
    """최신 프레임 위에 통로, 검출 박스, 트랙 지표 패널, 범례를 그려 돌려준다."""
    if pipeline.camera is not None:
        draw_corridor(img, pipeline.camera, corridor)
    tracks = {t["track_id"]: t for t in tracking_data["tracks"]}
    flags = {f.track_id: f.flags for f in pipeline.last_features}
    for det in pipeline.last_detections:
        draw_detection(img, det, tracks.get(det["track_id"]))
    for record in pipeline.last_recovered_movements:
        draw_recovered_movement(img, record)
    lines: List[Tuple[str, Optional[Tuple[int, int, int]]]] = [(f"{status} | tracks {len(tracks)}", None)]
    lines += [(track_text(t, flags.get(t["track_id"], ())), PATH_COLORS.get(t["path"], UNTRACKED_COLOR))
              for t in tracking_data["tracks"][:MAX_PANEL_TRACKS]]
    if len(tracks) > MAX_PANEL_TRACKS:
        lines.append((f"... +{len(tracks) - MAX_PANEL_TRACKS}", None))
    draw_panel(img, lines)
    draw_legend(img)
    return img


def draw_moving(img: Any, pipeline: HazardPipeline) -> Any:
    """원본 프레임 위에 이동 판정과 복구 박스만 그린다."""
    for det in pipeline.last_detections:
        if det.get("motion_state") != "moving" or det["track_id"] is None:
            continue
        x1, y1, x2, y2 = (round(float(v)) for v in det["bbox"])
        cv2.rectangle(img, (x1, y1), (x2, y2), MOTION_COLOR, 2)
        put_label(img, f'#{det["track_id"]} {det["class_name"]} moving', x1, y1, MOTION_COLOR)
    for record in pipeline.last_recovered_movements:
        draw_recovered_movement(img, record)
    return img


class WindowKeys:
    """결과 화면 창의 키 입력과 창 닫힘을 확인한다."""

    def __init__(self) -> None:
        """크기를 바꿀 수 있는 창을 만든다 (고해상도 화면에서 640×480 창이 작으면 끌어서 키운다)."""
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        self._was_visible = False

    def closed(self) -> bool:
        """사용자가 창의 닫기 버튼을 눌렀는지.

        창 속성을 지원하지 않는 GUI 백엔드는 -1 을 돌려주므로, 한 번이라도 보였던 창이 사라졌을 때만 True.
        """
        try:
            visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            return self._was_visible
        if visible >= 1:
            self._was_visible = True
        return self._was_visible and visible < 1

    def wait(self, seconds: float) -> Optional[str]:
        """seconds 동안(최소 1 ms) 키 입력을 기다린다. 'quit' / 'pause' / 'reset' / None 을 돌려준다."""
        key = cv2.waitKey(max(1, round(seconds * 1000))) & 0xFF
        if key in (ord("q"), KEY_ESC) or self.closed():
            return "quit"
        if key == ord(" "):
            return "pause"
        if key == ord("r"):
            return "reset"
        return None


def pause(keys: WindowKeys, view: Any) -> Optional[str]:
    """Space 를 다시 누를 때까지 화면을 멈춘다. 멈춘 동안 q/Esc 를 누르면 'quit' 을 돌려준다."""
    frozen = view.copy()
    draw_banner(frozen, "PAUSED  (Space: resume)")
    cv2.imshow(WINDOW_NAME, frozen)
    while True:
        action = keys.wait(0.05)
        if action == "quit":
            return action
        if action == "pause":
            cv2.imshow(WINDOW_NAME, view)
            return None


class RateMeter:
    """처리 간격의 지수 이동 평균으로 실제 처리 FPS 를 잰다 (화면 표시용)."""

    def __init__(self, alpha: float = 0.2) -> None:
        """평활 계수 alpha 로 시작한다."""
        self.alpha = alpha
        self._last: Optional[float] = None
        self._interval: Optional[float] = None

    def reset(self) -> None:
        """측정을 다시 시작한다 (일시정지 뒤)."""
        self._last = self._interval = None

    def tick(self) -> Optional[float]:
        """프레임 하나를 처리했음을 알리고, 지금까지의 처리 FPS 를 돌려준다 (첫 프레임은 None)."""
        now = time.monotonic()
        if self._last is not None:
            dt = now - self._last
            self._interval = dt if self._interval is None else self._interval + self.alpha * (dt - self._interval)
        self._last = now
        return 1.0 / self._interval if self._interval else None


def open_writer(path: str, fps: float, frame: Any) -> Any:
    """결과 화면을 저장할 VideoWriter 를 연다 (.avi 는 XVID, 그 밖은 mp4v)."""
    fourcc = cv2.VideoWriter_fourcc(*("XVID" if path.lower().endswith(".avi") else "mp4v"))
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"결과 영상을 저장할 수 없습니다: {path}")
    log(f"결과 영상 저장: {path}")
    return writer


# ---------------------------------------------------------------------------
# 위험도 분석 파트
# ---------------------------------------------------------------------------
def load_evaluator() -> Any:
    """위험도 분석 파트의 HazardEvaluator 를 만든다 (프로그램에서 한 번만 부른다). 모듈이 없으면 None.

    프레임마다 새로 만들면 feedback_id 번호가 매번 0001 로 돌아가므로 루프 밖에서 만들어 계속 쓴다.
    모듈은 있는데 그 안에서 오류가 나면 숨기지 않고 그대로 보여 준다.
    """
    if importlib.util.find_spec("hazard_evaluator") is None:
        log("hazard_evaluator 모듈이 없어 위험도 평가는 건너뜁니다 (tracking_data 만 출력)")
        return None
    from hazard_evaluator import HazardEvaluator

    log("위험도 분석 파트(HazardEvaluator) 연결")
    return HazardEvaluator()


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def run(args: argparse.Namespace, source: VideoSource) -> None:
    """파이프라인을 만들고, 영상이 끝나거나 사용자가 끝낼 때까지 프레임을 처리한다."""
    first = source.read(timeout=10.0)
    if first is None:
        raise SystemExit(f"첫 프레임을 받지 못했습니다: {args.source}")
    height, width = first[0].shape[:2]
    if source.live:
        log(f"영상 소스: {args.source} (실시간) {width}x{height}, {source.fps:g} FPS 간격으로 처리")
    else:
        log(f"영상 소스: {args.source} (동영상) {width}x{height}, {source.fps:g} FPS")
    if source.requested_size not in (None, (width, height)):
        req_w, req_h = source.requested_size
        log(f"카메라가 요청한 {req_w}x{req_h} 대신 {width}x{height} 를 보내서 그대로 씁니다")

    camera = CameraModel(width, height, hfov_deg=args.hfov, height_m=args.height, pitch_deg=args.pitch)
    corridor = CorridorConfig()
    detector = UltralyticsDetector(DetectorConfig(model_path=args.model, imgsz=tuple(args.imgsz), conf=args.conf))
    rotation_source = None if args.no_stabilize else VisualRotationEstimator(camera)
    pipeline = HazardPipeline(detector=detector, camera=camera, corridor=corridor,
                              tracker=TrackerConfig(frame_rate=source.fps), rotation_source=rotation_source,
                              enable_motion_labels=not args.no_motion_labels,
                              enable_motion_recovery=args.recover_motion)
    t0 = time.perf_counter()
    detector(first[0])  # 첫 추론은 모델 준비 때문에 느리므로 미리 한 번 돌려 둔다 (결과는 버림)
    log(f"검출기: {args.model} (입력 {args.imgsz[0]}x{args.imgsz[1]}, 신뢰도 >= {args.conf:g}), "
        f"준비 {time.perf_counter() - t0:.1f} s")
    log(f"카메라 모델: 높이 {args.height:g} m, 아래로 {args.pitch:g}도, 수평 화각 {args.hfov:g}도")
    log("걸음 흔들림 보정: " + ("끔" if rotation_source is None else "켬 (영상 광류로 카메라 각도 추정)"))
    if args.show:
        log("키: q/Esc 종료, Space 일시정지·재개, r 추적 상태 초기화")
    evaluator = load_evaluator()  # 루프 밖에서 한 번만

    keys = WindowKeys() if args.show else None
    meter = RateMeter()
    period = 1.0 / source.fps
    next_tick = time.monotonic()
    pending = None if source.live else first  # 실시간이면 모델 준비 동안 낡은 첫 프레임 대신 새 프레임부터
    writer = None
    index = 0
    try:
        while True:
            item = pending if pending is not None else source.read()
            pending = None
            if item is None:
                break
            frame, timestamp = item
            t0 = time.perf_counter()
            tracking_data = pipeline.process_image(frame, timestamp, frame_index=index)
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            result = None if evaluator is None else evaluator.evaluate(tracking_data)
            rate = meter.tick()
            if not args.quiet:
                tracks = tracking_data["tracks"]
                if not args.no_motion_labels:
                    motion_by_id = {det["track_id"]: det.get("motion_state", "unknown")
                                    for det in pipeline.last_detections}
                    tracks = [dict(track, motion_state=motion_by_id.get(track["track_id"], "unknown"))
                              for track in tracks]
                line = {"frame_index": index, "timestamp": round(timestamp, 3), "ms": round(elapsed_ms, 1),
                        "success": tracking_data["success"], "tracks": tracks}
                if args.recover_motion:
                    line["recovered_movements"] = pipeline.last_recovered_movements
                if evaluator is not None:
                    line["result"] = result
                print(json.dumps(line, ensure_ascii=False, default=str), flush=True)
            index += 1

            view = None
            if args.show or args.save:
                if args.moving_only:
                    view = draw_moving(frame.copy(), pipeline)
                else:
                    if source.live:
                        status = f"{'-' if rate is None else format(rate, '.1f')}/{source.fps:g} FPS"
                    else:
                        status = f"t={timestamp:.1f}s"
                    turn = next((f.turn_rate_dps for f in pipeline.last_features if f.turn_rate_dps is not None), None)
                    extra = "" if turn is None else f" | turn {turn:+.0f}deg/s"
                    view = draw(frame.copy(), tracking_data, pipeline, corridor,
                                f"{status} | proc {elapsed_ms:.0f} ms{extra}")
                if args.save:
                    if writer is None:
                        writer = open_writer(args.save, source.fps, view)
                    writer.write(view)
                if keys is not None:
                    cv2.imshow(WINDOW_NAME, view)

            if args.max_frames and index >= args.max_frames:
                break

            wait_s = 0.0
            if source.live:  # 다음 처리 시각까지 기다린다. 늦었으면 밀린 몫을 몰아서 처리하지 않고 지금부터 센다
                now = time.monotonic()
                next_tick = max(next_tick + period, now)
                wait_s = next_tick - now
            if keys is None:
                time.sleep(wait_s)
                continue
            action = keys.wait(wait_s)
            if action == "pause":
                action = pause(keys, view)
                next_tick = time.monotonic()
                meter.reset()
            if action == "quit":
                break
            if action == "reset":
                pipeline.reset()
                log("추적 상태를 초기화했습니다")
    finally:
        if writer is not None:
            writer.release()
    log(f"처리한 프레임: {index}")


def main() -> None:
    """영상 소스를 열어 처리하고, 끝나면 장치와 창을 정리한다."""
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format="[%(name)s] %(levelname)s: %(message)s")
    source = VideoSource(args.source, args.cam_size, args.fps)
    try:
        run(args, source)
    except KeyboardInterrupt:
        log("중단 (Ctrl+C)")
    finally:
        source.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
