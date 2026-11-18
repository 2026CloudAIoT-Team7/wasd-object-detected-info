"""
run_video.py — PC 웹캠이나 동영상 파일로 전체 흐름(검출 → 추적 → 지표 → 출력)을 시험한다.

필요 패키지: ultralytics, opencv-python  (pip install ultralytics opencv-python)

실행 예:
    python examples/run_video.py --source 0                      # 웹캠
    python examples/run_video.py --source walk.mp4 --show        # 동영상 + 결과 화면
    python examples/run_video.py --source 0 --height 1.3 --pitch 8 --hfov 62

시각(timestamp)
    웹캠은 프레임을 읽은 직후의 단조 시계(time.monotonic)를 쓰고,
    동영상은 처리 속도와 상관없이 '영상 안의 시각'(프레임 번호 / FPS)을 쓴다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from object_detected_info import (
    CameraModel,
    DetectorConfig,
    HazardPipeline,
    TrackerConfig,
    UltralyticsDetector,
)

PATH_COLORS = {  # BGR
    "in_path": (0, 0, 255),
    "entering": (0, 128, 255),
    "crossing": (0, 255, 255),
    "leaving": (255, 128, 0),
    "clear": (0, 200, 0),
}


def parse_args() -> argparse.Namespace:
    """명령행 인자를 읽는다."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="웹캠 번호(0, 1, …) 또는 동영상 경로")
    p.add_argument("--model", default="yolo26n.pt", help="YOLO 가중치 (.pt / .onnx / .tflite)")
    p.add_argument("--imgsz", type=int, nargs=2, default=(256, 320), metavar=("H", "W"), help="모델 입력 크기")
    p.add_argument("--conf", type=float, default=0.1, help="검출 최소 신뢰도 (ByteTrack 저신뢰 연결용으로 낮게)")
    p.add_argument("--hfov", type=float, default=70.0, help="카메라 수평 화각(도)")
    p.add_argument("--height", type=float, default=1.2, help="카메라 지면 높이(m)")
    p.add_argument("--pitch", type=float, default=5.0, help="카메라가 아래로 숙인 각도(도)")
    p.add_argument("--fps", type=float, default=10.0, help="처리 FPS (동영상 FPS 를 모를 때 사용)")
    p.add_argument("--show", action="store_true", help="결과 화면 표시 (q 로 종료)")
    p.add_argument("--max-frames", type=int, default=0, help="이 프레임 수만큼만 처리 (0 = 끝까지)")
    return p.parse_args()


def draw(frame, output):
    """최신 프레임의 검출 bbox 와 트랙 지표를 이미지에 그린다 (경로 판정별 색)."""
    import cv2

    tracks = {t["track_id"]: t for t in output["tracks"]}
    for det in output["frames"][-1]["detections"] if output["frames"] else []:
        x1, y1, x2, y2 = (round(v) for v in det["bbox"])
        track = tracks.get(det["track_id"])
        color = PATH_COLORS.get(track["path"], (200, 200, 200)) if track else (160, 160, 160)
        label = f'{det["class_name"]} {det["confidence"]:.2f}'
        if track:
            ttc = "-" if track["ttc_s"] is None else f'{track["ttc_s"]:.1f}s'
            dist = "-" if track["distance_m"] is None else f'{track["distance_m"]:.1f}m'
            mark = "" if track["reliable"] else "?"
            label = f'#{track["track_id"]} {track["class_name"]} {dist} TTC {ttc} {track["path"]}{mark}'
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return frame


def main() -> None:
    """영상을 한 프레임씩 읽어 파이프라인에 넣고, tracks 를 한 줄 JSON 으로 출력한다."""
    import cv2

    args = parse_args()
    is_camera = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_camera else args.source)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"cannot open source: {args.source}")

    fps = args.fps if is_camera else (cap.get(cv2.CAP_PROP_FPS) or args.fps)
    height, width = frame.shape[:2]
    camera = CameraModel(width, height, hfov_deg=args.hfov, height_m=args.height, pitch_deg=args.pitch)
    detector = UltralyticsDetector(DetectorConfig(model_path=args.model, imgsz=tuple(args.imgsz), conf=args.conf))
    pipeline = HazardPipeline(detector=detector, camera=camera, tracker=TrackerConfig(frame_rate=fps))

    index = 0
    try:
        while ok:
            timestamp = time.monotonic() if is_camera else index / fps
            t0 = time.perf_counter()
            output = pipeline.process_image(frame, timestamp, frame_index=index)
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            print(json.dumps({"frame_index": index, "ms": round(elapsed_ms, 1), "tracks": output["tracks"]},
                             ensure_ascii=False), flush=True)
            if args.show:
                cv2.imshow("object-detected-info", draw(frame.copy(), output))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            index += 1
            if args.max_frames and index >= args.max_frames:
                break
            ok, frame = cap.read()
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
