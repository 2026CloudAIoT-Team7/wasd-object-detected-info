"""
example_window.py — 대화에서 정한 예시 3프레임을 처리해 출력 형식을 확인한다.

입력: 기존 출력 형식 (이미 track_id 가 붙은 frames)
출력: 같은 형식 + "tracks" (위험도 파트용 9개 필드)

실행:
    python examples/example_window.py           # 출력 dict (이미지는 요약 문자열로 표시)
    python examples/example_window.py --debug   # 트랙별 전체 지표(TrackFeatures)도 함께 출력
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

# 패키지를 설치하지 않고 저장소 루트에서 바로 실행할 수 있도록 경로를 추가한다.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from object_detected_info import HazardPipeline, to_jsonable


def example_window() -> dict:
    """예시 입력: 사람(track 1)이 정면에서 다가오고, 자동차(track 2)는 오른쪽 화면 밖으로 나간다."""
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


def main() -> None:
    """예시를 파이프라인에 넣고 결과를 JSON 으로 출력한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--debug", action="store_true", help="트랙별 전체 지표도 출력")
    args = parser.parse_args()

    pipeline = HazardPipeline()
    output = pipeline.process_window(example_window())
    print(json.dumps(to_jsonable(output), ensure_ascii=False, indent=2))

    if args.debug:
        print("\n# TrackFeatures (lost 트랙 포함, 디버깅용)")
        for feat in pipeline.last_features:
            print(json.dumps(feat.to_dict(), ensure_ascii=False))


if __name__ == "__main__":
    main()
