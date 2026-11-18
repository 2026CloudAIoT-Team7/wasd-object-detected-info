# object-detected-info

시각장애인 보행 보조 프로젝트의 **영상 인식 파트**입니다.
카메라 이미지에서 YOLO로 물체를 검출하고, 물체마다 `track_id`를 붙여 추적한 뒤,
사용자 정면 진행 경로를 기준으로 **충돌까지 남은 시간(TTC)·거리·방위각·접근 속도·경로 판정**을 계산해
위험도 파트로 넘길 출력 dict를 만듭니다.

> 프로세스 간 통신(ESP32 → 폰 이미지 수신, 위험도 파트로 전송)은 아직 포함하지 않았습니다.
> 이 저장소는 영상 인식 파트 내부의 함수와 로직만 담고 있습니다.

## 저장소 구조

```
object_detected_info/
├── config.py      설정값(카메라·통로·추적기·검출기·출력)과 클래스 사전정보(실제 높이 등)
├── regression.py  가중 최소제곱 직선 회귀 (TTC·방위각·거리 평활의 기본 도구)
├── geometry.py    화면 좌표 → 방위각, 지면 기하 거리, 크기 기반 거리, 거리 융합, 통로 판정
├── detector.py    Detection 자료형, (N, 6) 배열 변환, ultralytics 검출기 연결, JPEG 디코딩
├── tracker.py     ByteTrack 방식 추적기 (칼만 필터 + 고/저신뢰 2단계 연결, numpy만 사용)
├── features.py    트랙별 위험 지표 계산 (TTC, 거리, 방위각, 접근 속도, 경로 판정, 품질 플래그)
├── output.py      출력 형식 만들기 (frames + tracks)
└── pipeline.py    검출 → 추적 → 지표 → 출력을 프레임마다 묶어 실행하는 HazardPipeline
examples/
├── example_window.py  예시 3프레임으로 출력 형식 확인
└── run_video.py       PC 웹캠/동영상으로 전체 흐름 시험 (ultralytics, opencv-python 필요)
tests/                 시험 80개 (핀홀 카메라 투영 시뮬레이션으로 정답과 비교)
```

모든 함수에 한국어 docstring으로 역할, 계산식, 인자, 반환값을 적어 두었습니다.

## 처리 흐름

```mermaid
flowchart TD
    A["이미지 + 촬영 시각"] --> B["YOLO26n 검출 (입력 256×320, 신뢰도 0.1 이상)"]
    B --> C["ByteTrack: 검출마다 track_id 부여 (bbox는 원본 유지)"]
    C --> D["트랙별 최근 1초 관측 기록"]
    D --> E["크기 1/h 회귀 → 확장률 ε, TTC"]
    D --> F["p = tanφ / h 회귀 → 방위각, 좌우 속도"]
    D --> G["거리 = 지면 기하 ⊕ 물체 크기"]
    E & F & G --> H["접근 속도, 접촉 시점 좌우 위치"]
    H --> I["경로 판정: in_path / entering / crossing / leaving / clear"]
    I --> J["품질 플래그 → reliable"]
    J --> K["출력: frames 최근 3프레임 + tracks"]
```

1. **검출**: YOLO26n(NMS 없는 구조)으로 검출합니다. ByteTrack의 저신뢰 연결을 위해 신뢰도 0.1까지 받습니다.
2. **추적** (`tracker.py`): ByteTrack 순서를 그대로 따릅니다.
   - 고신뢰(≥ 0.5) 검출 ↔ 기존 트랙(칼만 예측 위치) 1차 연결
   - 남은 트랙 ↔ 저신뢰(0.1~0.5) 검출 2차 연결 → 가려지거나 흐려진 물체도 끊기지 않음
   - 새 물체는 신뢰도 0.6 이상이면 후보가 되고, **다음 프레임에도 검출되면 확정되어 ID를 받음**
     (스트림 첫 프레임은 바로 확정). 한 프레임짜리 오검출은 ID를 받지 못하고, ID 번호도 건너뛰지 않습니다.
   - 사라진 트랙은 약 1초(10 FPS 기준 10프레임) 동안 기다렸다가 같은 ID로 다시 잇습니다.
3. **TTC** (`features.fit_expansion`): 다가오는 물체의 bbox 높이 h는 거리에 반비례하므로 `y = 1/h`는 시간에 대해 직선입니다.
   최근 1초의 y를 직선 회귀해 `ε = −(dy/dt) / y`, `TTC = 1/ε`를 구합니다. 카메라 보정이 필요 없고,
   관측이 2개면 Mobileye의 `TTC = Δt / (S − 1)`과 같습니다. 위·아래가 잘리면 너비를 대신 씁니다.
4. **방위각·좌우 속도** (`features.fit_lateral`): `p = tanφ / h`는 좌우 위치 X에 비례해 시간에 대해 직선이므로
   p를 회귀합니다. tanφ를 직접 회귀할 때 생기는 지연이 없습니다.
5. **거리** (`features.estimate_track_range`): bbox 하단의 지면 기하(카메라 높이·기울기)와
   클래스 평균 높이 기반 거리를 로그 영역에서 오차 가중 평균합니다. 거리는 지금 값 하나만 쓰고,
   속도는 `거리 × 영상 변화율`로 구합니다(거리를 미분하면 잡음이 커지기 때문).
6. **경로 판정** (`features.classify_path`): 통로 = 좌우 ±(0.6 m + 물체 반폭), 앞 8 m 이내.

## 출력 형식

기존 형식은 그대로 두고 `tracks`만 추가했습니다.

```python
{
    "frames": [                                   # 최근 3프레임, 오래된 것부터
        {
            "frame_index": 2,
            "timestamp": 1791124511.0,
            "image": np.ndarray,
            "detections": [
                {"track_id": 1, "class_id": 0, "class_name": "person",
                 "confidence": 0.93, "bbox": [235, 80, 385, 470]}
            ]
        }
    ],
    "image_width": 640,
    "image_height": 480,
    "success": True,
    "tracks": [
        {
            "track_id": 1,
            "class_name": "person",
            "confidence": 0.88,
            "distance_m": 1.92,
            "bearing_deg": -1.25,
            "ttc_s": 1.42,
            "closing_speed_mps": 1.35,
            "path": "in_path",
            "reliable": True
        }
    ]
}
```

위 값은 `python examples/example_window.py`의 실제 결과입니다 (사람이 정면에서 다가오고, 자동차는 오른쪽 화면 밖으로 사라진 예시).

### detections

- 검출기가 낸 **bbox 원본**에 추적기가 붙인 `track_id`만 더한 것입니다 (칼만 필터로 보정한 좌표가 아님).
- `track_id`가 있거나 신뢰도가 0.25 이상인 검출만 넣습니다. 추적용으로만 받은 저신뢰 검출(0.1~0.25)은 빠집니다.
- `track_id`가 `None`인 경우: 새 물체가 처음 보인 프레임(스트림 첫 프레임 제외),
  이어 붙일 트랙이 없는 저신뢰 검출, 새 트랙 기준(0.6)에 못 미치는 검출.

### tracks

**최신 프레임에 `track_id`를 달고 보인 물체 전부**가 들어갑니다 (`track_id` 오름차순).
클래스·거리·경로·신뢰도로는 거르지 않고, 그 판단은 위험도 파트에 맡깁니다.
최신 프레임에서 사라진 물체는 넣지 않습니다.

| 필드 | 의미 |
|---|---|
| `track_id` | 추적 ID (`detections`의 `track_id`와 같음) |
| `class_name` | 최근 1초 동안 신뢰도 합이 가장 큰 클래스 (클래스 깜빡임 방지) |
| `confidence` | 최근 1초 검출 신뢰도 평균 |
| `distance_m` | 지금 거리(m). 추정할 수 없으면 `None` |
| `bearing_deg` | 방위각(도). 0 = 정면, + 오른쪽, − 왼쪽 |
| `ttc_s` | 충돌까지 남은 시간(s). 다가오지 않거나 TTC가 20초를 넘으면 `None` |
| `closing_speed_mps` | 접근 속도(m/s). + 다가옴, − 멀어짐 |
| `path` | 진행 경로와의 관계 (아래 표) |
| `reliable` | 위 지표를 믿을 만한지 |

| `path` | 뜻 |
|---|---|
| `in_path` | 지금 통로 안 |
| `entering` | 지금은 통로 밖이지만 접촉 시점에는 통로 안 (비스듬히 다가오는 충돌 코스) |
| `crossing` | 통로 쪽으로 움직여 4초 안에 통로에 들어오지만 충돌 코스는 아님 (앞을 가로지르는 보행자 등) |
| `leaving` | 지금 통로 안이지만 접촉 시점에는 벗어날 것으로 예상 |
| `clear` | 위에 해당하지 않음 |

거리를 모르는 물체는 화면 가운데 띠(가로 중앙 ±25 %)에 걸치면 `in_path`, 아니면 `clear`로 판정합니다.

`reliable`은 다음 중 하나라도 해당하면 `False`입니다.

| 원인 | 기준 |
|---|---|
| `few_obs` | 최근 1초 관측이 3개 미만 (새로 ID를 받은 직후) |
| `scale_unavailable` | bbox가 위·아래와 좌·우 모두 화면에 잘려 크기 변화를 쓸 수 없음 |
| `small_bbox` | bbox가 12 px보다 작음 |
| `poor_fit` | 1/h 회귀의 R²가 0.5 미만 (bbox가 들쭉날쭉) |
| `no_distance` | 거리 추정 불가 |
| `low_confidence` | 평균 신뢰도 0.4 미만 |

## 사용법

```bash
pip install -r requirements.txt            # numpy (필수), scipy (선택), pytest
python examples/example_window.py          # 예시 3프레임 → 출력 확인 (--debug: 트랙별 전체 지표)
python -m pytest                           # 시험 실행
```

PC 웹캠·동영상으로 시험 (`yolo26n.pt`는 ultralytics가 처음 실행할 때 내려받습니다):

```bash
pip install ultralytics opencv-python
python examples/run_video.py --source 0 --show
python examples/run_video.py --source walk.mp4 --height 1.2 --pitch 5 --hfov 70
```

코드에서 쓰기:

```python
from object_detected_info import CameraModel, HazardPipeline, TrackerConfig, UltralyticsDetector

# 1) 파이썬에서 검출까지 (PC)
pipeline = HazardPipeline(detector=UltralyticsDetector(), camera=CameraModel(640, 480))
output = pipeline.process_image(bgr_image, capture_time)

# 2) 검출은 다른 곳(Kotlin + LiteRT)에서 하고 (N, 6) 배열 [x1, y1, x2, y2, conf, cls]만 넘겨받을 때
pipeline = HazardPipeline(camera=CameraModel(640, 480, height_m=1.2, pitch_deg=5.0),
                          tracker=TrackerConfig(frame_rate=10))
output = pipeline.process_detections(nx6_array, capture_time, 640, 480, image=bgr_image)
```

- `timestamp`는 수신 시각이 아니라 **촬영 시각**(초)을 넣어야 TTC가 정확합니다. 시각이 거꾸로 가면 추적 상태를 초기화합니다.
- 해상도가 바뀌면 카메라 내부 파라미터를 같은 비율로 조정하고 추적 상태를 초기화합니다.
- `TrackerConfig.frame_rate`를 실제 처리 FPS에 맞추면 사라진 물체를 기다리는 시간이 약 1초로 유지됩니다.

### 안드로이드 적용 시 참고

- 안드로이드에서는 PyTorch를 쓸 수 없어 ultralytics의 `model.track()`을 쓸 수 없습니다. 그래서 추적기를 numpy만으로 구현했습니다.
- 검출은 Kotlin에서 YOLO26n LiteRT(TFLite) 모델로 하고, bbox를 원본 이미지 좌표로 되돌린 뒤(레터박스 해제)
  `(N, 6)` 배열로 넘기는 구성을 가정했습니다 (`detections_from_array`, `process_detections`).
- 필수 의존성은 numpy 하나이며, Python 3.8(numpy 1.24)과 3.13(numpy 2.x)에서 시험을 통과합니다. scipy가 없으면 추적기의 할당을 탐욕 방식으로 대신합니다.

## 주요 설정값 (`config.py`)

| 구분 | 값 |
|---|---|
| 카메라 | 수평 화각 70°, 높이 1.2 m(가슴 착용), 아래로 5° 숙임. 캘리브레이션 값(fx, fy, cx, cy)이 있으면 직접 입력 |
| 통로 | 반폭 0.6 m(+ 물체 반폭), 최대 거리 8 m, 예측 시간 4 s, 거리 모를 때 화면 중앙 ±25 % |
| 지표 | 회귀 창 1 s, 최소 bbox 12 px, 접근 판정 ε > 0.05 /s(TTC 20 s 이내), 사라진 트랙 1 s 유지, 기록 3 s 보관 |
| 추적기 | 고신뢰 0.5, 저신뢰 0.1, 새 트랙 0.6, 대기 30프레임(30 FPS 기준) |
| 검출기 | `yolo26n.pt`, 입력 256×320, 신뢰도 0.1 |
| 출력 | 최근 3프레임, 이미지 모두 포함(`keep_images="all"`), ID 없는 검출은 신뢰도 0.25 이상만 |

클래스별 실제 높이(`CLASS_PRIORS`, 예: 사람 1.65 m ± 12 %)는 대략값이라 실제 데이터로 보정하는 것을 권장합니다.

## 검증

`tests/`의 시험 80개는 핀홀 카메라로 3차원 물체 움직임을 투영해 bbox를 만들고, 추정값을 정답과 비교합니다.

- 사용자가 1.2 m/s로 걸을 때 정면 볼라드: TTC 오차 8 % 이내, 거리 10 % 이내
- 앞을 가로지르는 보행자 → `crossing`, 비스듬히 다가오는 충돌 코스 → `entering`, 옆을 지나가는 차 → `clear`
- bbox 좌표 잡음 1.5 px: TTC 오차 중앙값 15 % 이내
- 추적기: 첫 프레임 즉시 ID, 새 물체는 두 번째 프레임부터 ID, 저신뢰 검출로 트랙 유지, 1초 이내 재등장 시 같은 ID
- 예시 3프레임의 출력이 위 출력 형식과 정확히 일치

처리 시간(추적 + 지표 + 출력, 검출 제외)은 서버 CPU 1코어 기준 물체 5개 약 0.7 ms, 20개 약 1.7 ms/프레임입니다.
폰에서는 이보다 몇 배 느릴 수 있습니다.

## 아직 구현하지 않은 것

- ESP32 → 폰 이미지 수신 (받은 JPEG를 이미지로 바꾸는 `decode_jpeg`만 준비)
- 위험도 파트 프로세스로의 전송 (프로세스 간 통신)
- Kotlin LiteRT 추론과 레터박스 좌표 변환
- 실제 착용 위치에 맞춘 카메라 높이·기울기 보정, 클래스 높이 사전정보 보정
