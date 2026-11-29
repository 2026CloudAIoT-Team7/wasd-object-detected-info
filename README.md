# object-detected-info

시각장애인 보행 보조 프로젝트의 **영상 인식 파트**입니다.
카메라 이미지에서 YOLO로 물체를 검출하고, 물체마다 `track_id`를 붙여 추적한 뒤,
사용자 정면 진행 경로를 기준으로 **충돌까지 남은 시간(TTC)·거리·방위각·접근 속도·경로 판정**을 계산해
위험도 분석 파트에 넘길 `tracking_data`를 만듭니다.

> 위험도 분석 파트(`HazardEvaluator`)와 **같은 프로세스**에서 이어 쓰는 것을 전제로 합니다. 연동 방법은 아래 '위험도 분석 파트 연동'을 참고하세요.
> ESP32 → 폰 이미지 수신은 아직 포함하지 않았습니다.

## 저장소 구조

```
object_detected_info/
├── config.py      설정값(카메라·통로·추적기·검출기·출력)과 클래스 사전정보(실제 높이 등)
├── regression.py  가중 최소제곱 직선 회귀 (TTC·방위각·거리 평활의 기본 도구)
├── geometry.py    화면 좌표 → 방위각, 지면 기하 거리, 크기 기반 거리, 거리 융합, 통로 판정
├── detector.py    Detection 자료형, (N, 6) 배열 변환, ultralytics 검출기 연결, JPEG 디코딩
├── tracker.py     ByteTrack 방식 추적기 (칼만 필터 + 고/저신뢰 2단계 연결, 카메라 회전 보정, numpy만 사용)
├── features.py    트랙별 위험 지표 계산 (TTC, 거리, 방위각, 접근 속도, 경로 판정, 품질 플래그)
├── stabilize.py   걸음 흔들림을 뺀 걷는 방향 추정(칼만 필터), 판정 시간 필터 (numpy만 사용)
├── motion.py      영상 광류로 카메라 회전을 재는 선택 모듈 (opencv 필요, IMU가 있으면 쓰지 않음)
├── multi_frame_motion.py  배경 기하와 물체 특징점으로 이동 상태를 구하는 모듈 (OpenCV 필요)
├── dense_motion.py  카메라 움직임을 보정한 뒤 움직이는 영상 영역 추정
├── motion_recovery.py  검출과 추적이 잠깐 끊긴 이동 물체 복구
├── output.py      위험도 분석 파트로 넘길 tracking_data 만들기
└── pipeline.py    검출 → 추적 → 지표 → 출력을 프레임마다 묶어 실행하는 HazardPipeline (회전 출처 연결)
examples/
├── example_window.py  예시 3프레임으로 tracking_data 형식 확인
└── run_video.py       PC 웹캠·카메라 스트림·동영상으로 전체 흐름 시험 (ultralytics, opencv-python 필요)
                       hazard_evaluator 모듈이 있으면 위험도 평가까지 이어서 실행
tests/                 핀홀 카메라 투영 시뮬레이션 등의 자동 시험
```

모든 함수에 한국어 docstring으로 역할, 계산식, 인자, 반환값을 적어 두었습니다.

## 처리 흐름

```mermaid
flowchart TD
    A["이미지 + 촬영 시각"] --> B["YOLO26n 검출 (입력 256×320, 신뢰도 0.1 이상)"]
    A --> R["카메라 회전 (IMU 또는 영상 광류) → 걸음 흔들림을 뺀 걷는 방향"]
    B --> C["ByteTrack: 검출마다 track_id 부여 (bbox는 원본 유지, 카메라 회전만큼 예측 위치 보정)"]
    R --> C
    C --> D["트랙별 최근 관측 기록 (bbox를 걷는 방향 기준으로 되돌림)"]
    R --> D
    D --> E["크기 1/h 회귀 → 확장률 ε, TTC"]
    D --> F["p = tanφ / h 회귀 → 방위각, 좌우 속도(1.5초 창)"]
    D --> G["거리 = 지면 기하 ⊕ 물체 크기"]
    E & F & G --> H["접근 속도, 접촉 시점 좌우 위치"]
    H --> I["경로 판정 (프레임별)"]
    I --> L["시간 필터로 안정화: in_path / entering / crossing / leaving / clear"]
    L --> J["품질 플래그 → reliable"]
    J --> K["tracking_data → HazardEvaluator.evaluate()"]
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
   p를 회귀합니다. tanφ를 직접 회귀할 때 생기는 지연이 없습니다. 위치는 최근 1초, 흔들림에 예민한 **속도**는 최근 1.5초를 씁니다.
5. **거리** (`features.estimate_track_range`): bbox 하단의 지면 기하(카메라 높이·기울기)와
   클래스 평균 높이 기반 거리를 로그 영역에서 오차 가중 평균합니다. 거리는 지금 값 하나만 쓰고,
   속도는 `거리 × 영상 변화율`로 구합니다(거리를 미분하면 잡음이 커지기 때문).
   바로 앞(약 1.9 m 안쪽)까지 와서 발이 화면 아래로 잘리면 이 방법을 쓸 수 없어, 기억해 둔 물체의 폭 → 마지막 거리와 속도로 이어 가기
   → 화면 맨 아래 바닥까지의 거리(상한) 순으로 근사합니다 (`approx_distance` 플래그, `reliable=False`).
6. **경로 판정** (`features.classify_path`): 통로 = 좌우 ±(0.6 m + 물체 반폭), 앞 8 m 이내. 자세한 조건은 아래 '경로 상태(path)'를 참고하세요.
   예측에 기대는 판정(entering·crossing·leaving)은 좌우 속도가 0.3 m/s(표준오차의 2배)보다 빠를 때만, 관측이 충분하고
   사용자가 빠르게 돌지 않을 때만 냅니다.
7. **흔들림 보정과 판정 안정화** (`stabilize.py`): 걸을 때 카메라가 좌우로 흔들려 정지한 물체도 옆으로 움직이는 것처럼 보입니다.
   카메라 각도에서 걸음 진동을 뺀 '걷는 방향'을 추정해 관측을 그 방향으로 되돌리고, 프레임마다 나온 판정을 시간 필터로 안정화합니다.
   아래 '걸음 흔들림 보정'을 참고하세요.

## 출력 형식 (`tracking_data`)

`process_image` / `process_detections` / `process_window`는 모두 아래 형식의 dict를 돌려줍니다.
키 이름과 순서는 위험도 분석 파트와 합의한 것이며, 이미지(`np.ndarray`)는 들어가지 않습니다.

```python
tracking_data = {
    "success": True,                                            # 추론 성공 여부
    "frames": [
        {"frame_index": 2, "timestamp": 1791124511.0}           # 최신 프레임 하나 (초)
    ],
    "tracks": [                                                 # 최신 프레임에 보인 물체, track_id 오름차순
        {
            "track_id": 1,
            "class_name": "person",
            "distance_m": 1.92,
            "closing_speed_mps": 1.35,
            "bearing_deg": -1.25,
            "ttc_s": 1.42,
            "path": "in_path",
            "reliable": True
        }
    ]
}
```

위 값은 `python examples/example_window.py`의 실제 결과입니다.

| 필드 | 의미 |
|---|---|
| `track_id` | 추적 ID |
| `class_name` | `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `fire hydrant`, `stop sign`, `dog` 중 하나 (소문자, 띄어쓰기). 최근 1초 동안 신뢰도 합이 가장 큰 클래스 |
| `distance_m` | 거리(m). 항상 실수 |
| `closing_speed_mps` | 접근 속도(m/s). + 다가옴, − 멀어짐. 사용자의 걷는 속도가 포함된 상대 속도. 항상 실수 |
| `bearing_deg` | 방위각(도). 0 = 정면, + 오른쪽, − 왼쪽 |
| `ttc_s` | 충돌까지 남은 시간(s). 다가오지 않거나, 20초를 넘거나, 계산할 수 없으면 `None` (`None`이 될 수 있는 유일한 값) |
| `path` | 진행 경로와의 관계 (아래 표) |
| `reliable` | 위 지표를 믿을 만한지 |

**값을 직접 잴 수 없을 때**

| 상황 | 내보내는 값 |
|---|---|
| 발이 화면 아래로 잘림 (약 1.9 m 안쪽) | 근사 거리, `reliable=False` |
| 화면을 가득 채워 크기 변화를 못 잼 | 1초 동안 마지막 접근 속도를 이어 씀, `reliable=False` |
| 접근 속도를 아예 모름 (처음 보인 프레임 등) | `1.11` (보행 속도 = 정지한 물체로 가정), `reliable=False`. `OutputConfig(assumed_closing_mps=None)`이면 그 트랙을 뺌 |
| 거리를 알 근거가 전혀 없음 | 그 트랙을 `tracks`에서 뺌 (필수 값이라 넘길 수 없음) |
| 합의한 9종이 아닌 클래스 (의자, 벤치 등) | `tracks`에 넣지 않음. `OutputConfig(class_names=...)`로 바꿀 수 있음 |
| 이미지 없음·검출기 오류 | `success=False`, `tracks=[]`. `frames`에는 그 프레임의 번호와 시각이 들어감 |

`tracking_data`에 없는 값은 화면 표시·디버깅용으로 `pipeline.last_detections`(bbox, 신뢰도)와 `pipeline.last_features`(전체 지표)에서 볼 수 있습니다.

### 위험도 분석 파트 연동

```python
from hazard_evaluator import HazardEvaluator
from object_detected_info import CameraModel, HazardPipeline, UltralyticsDetector, VisualRotationEstimator

cam = CameraModel(640, 480)
pipeline = HazardPipeline(detector=UltralyticsDetector(), camera=cam, rotation_source=VisualRotationEstimator(cam))
evaluator = HazardEvaluator()                          # 루프 밖에서 1번만 (feedback_id 번호가 이어지도록)

while True:
    image, timestamp = read_camera()                   # 촬영 시각(초)
    tracking_data = pipeline.process_image(image, timestamp)
    result = evaluator.evaluate(tracking_data)         # 실패한 프레임(success=False)도 넘긴다
```

- `examples/run_video.py`도 같은 순서입니다. `hazard_evaluator.py`를 저장소 루트에 두거나 설치하면 자동으로 연결하고 결과를 JSON의 `result`에 넣습니다.
- **정지 물체의 접근 속도는 '사용자의 걷는 속도'로 나옵니다.** 위험도 분석 파트는 1.11 m/s를 기준으로 정지/접근을 구분하므로,
  거리 척도를 정하는 카메라 화각(`CameraModel.hfov_deg`)이 맞아야 합니다. `example.mp4`에서 정지한 물체 12개(주차된 차 11대, 자전거 1대)의 값(`reliable=True`)은 화각 70°(기본값)일 때
  중앙값 0.8 m/s, 60°에서 0.95 m/s, 52°에서 1.1 m/s였습니다. 실제 카메라의 화각을 재서 넣으세요:
  폭 W(m)인 물체를 거리 D(m)에서 정면으로 찍어 화면에서 w(px)이면 `hfov_deg = 2·atan(영상폭·W / (2·w·D))`.

### 경로 상태(path)

| `path` | 뜻 | 조건 |
|---|---|---|
| `in_path` | 지금 사용자 앞 통로 안에 있음 | 좌우 위치가 통로(±0.6 m + 물체 반폭) 안이고 앞쪽 8 m 이내 |
| `entering` | 지금은 통로 밖이지만, 충돌(접촉) 시점에는 통로 안에 들어옴 | 접촉 시점(TTC ≤ 4초)에 통로 안으로 예측. 옆에 있는 물체는 통로 쪽으로 0.3 m/s보다 빠르게 움직여야 함 |
| `crossing` | 통로 쪽으로 움직이지만 충돌 코스는 아니고, 4초 안에 통로 경계에 닿음 | 통로 쪽 속도 > 0.3 m/s, 통로에 닿는 시점이 4초 이내·TTC 이내, 그때 거리 8 m 이내 |
| `leaving` | 지금 통로 안이지만 접촉 시점에는 통로 밖으로 나갈 것으로 예측 | 통로 안 + 바깥쪽으로 0.3 m/s보다 빠르게 움직임 |
| `clear` | 위에 해당하지 않음 (지금도, 예상으로도 통로와 무관) | 나머지 |

- 출력되는 `path`는 **시간 필터를 거친 판정**입니다. 한두 프레임의 깜빡임은 무시하고, 위험한 판정은 2프레임 연속(약 0.1~0.3초)이면 켜지고
  사라진 뒤 0.4초 유지합니다(물체가 통로에서 0.5 m 이상 확실히 벗어나면 0.2초). 위험 순서는 in_path > entering > crossing > leaving > clear입니다.
- 사용자가 15도/초보다 빠르게 방향을 바꾸는 동안에는 미래 위치 예측이 틀리기 쉬워 `entering`·`crossing`·`leaving`을 내지 않습니다 (`turning` 플래그).
- 관측이 적거나(3개 미만) bbox가 잘리거나 너무 작으면 예측에 기대는 판정은 내지 않습니다.
- 프레임별 원래 판정은 `TrackFeatures.path_raw`(디버깅용)에 남습니다.
- 카메라가 흔들리면 `bearing_deg`·`distance_m`은 걷는 방향 기준으로 계산됩니다. 카메라 회전 정보가 없으면 카메라 광축 기준입니다.

거리를 모르거나 근사값뿐인 물체는 화면 가운데 띠(가로 중앙 ±25 %)에 걸치면 `in_path`, 아니면 `clear`로 판정합니다.

`reliable`은 다음 중 하나라도 해당하면 `False`입니다.

| 원인 | 기준 |
|---|---|
| `few_obs` | 최근 1초 관측이 3개 미만 (새로 ID를 받은 직후) |
| `scale_unavailable` | bbox가 위·아래와 좌·우 모두 화면에 잘려 크기 변화를 쓸 수 없음 |
| `small_bbox` | bbox가 12 px보다 작음 |
| `poor_fit` | 1/h 회귀의 R²가 0.5 미만 (bbox가 들쭉날쭉) |
| `no_distance` | 거리 추정 불가 |
| `approx_distance` | 거리를 직접 잴 수 없어 근사값을 씀 (발이 화면 아래로 잘린 물체 등) |
| `low_confidence` | 평균 신뢰도 0.4 미만 |

## 사용법

```bash
uv sync                                   # Python 3.12 환경에 PC 영상 예제와 테스트 의존성 설치
uv run python examples/example_window.py    # 예시 3프레임 → tracking_data 확인 (--debug: 트랙별 전체 지표)
uv run pytest                             # 시험 실행
```

웹캠·동영상으로 YOLO 검출까지 시험하는 방법은 아래 'PC 웹캠·동영상으로 시험'을 참고하세요.

코드에서 쓰기:

```python
from object_detected_info import CameraModel, HazardPipeline, TrackerConfig, UltralyticsDetector

# 1) 파이썬에서 검출까지 (PC)
pipeline = HazardPipeline(detector=UltralyticsDetector(), camera=CameraModel(640, 480))
tracking_data = pipeline.process_image(bgr_image, capture_time)

# 2) 검출은 다른 곳(Kotlin + LiteRT)에서 하고 (N, 6) 배열 [x1, y1, x2, y2, conf, cls]만 넘겨받을 때
pipeline = HazardPipeline(camera=CameraModel(640, 480, height_m=1.2, pitch_deg=5.0),
                          tracker=TrackerConfig(frame_rate=10))
tracking_data = pipeline.process_detections(nx6_array, capture_time, 640, 480)
```

- `timestamp`는 수신 시각이 아니라 **촬영 시각**(초)을 넣어야 TTC가 정확합니다. 시각이 거꾸로 가면 추적 상태를 초기화합니다.
- 해상도가 바뀌면 카메라 내부 파라미터를 같은 비율로 조정하고 추적 상태를 초기화합니다.
- `TrackerConfig.frame_rate`를 실제 처리 FPS에 맞추면 사라진 물체를 기다리는 시간이 약 1초로 유지됩니다.

### PC 웹캠·동영상으로 시험

저장소 루트에서 `uv sync`를 실행하면 `.venv`에 YOLO, OpenCV, SciPy, pytest가 설치됩니다.
Linux와 Windows에서는 CPU용 PyTorch를 설치합니다.

```bash
uv sync
```

`yolo26n.pt`는 처음 실행할 때 ultralytics가 내려받습니다.

```bash
uv run python examples/run_video.py --source 0 --show                          # 노트북 웹캠
uv run python examples/run_video.py --source 0 --show --height 1.0 --pitch 0   # 책상 위 노트북 (카메라 높이 약 1 m, 정면)
uv run python examples/run_video.py --source http://192.168.0.10:8080/video --show   # 스마트폰 IP 카메라 앱, ESP32-CAM 스트림
uv run python examples/run_video.py --source walk.mp4 --show --save out.mp4    # 동영상 파일, 결과 영상 저장
```

- 박스와 JSON 트랙에 `moving`, `stationary`, `unknown`을 표시합니다. 최대 세 개의 과거 표본과 현재 프레임 사이에서
  배경점과 물체 박스 내부의 여러 점을 광류로 추적합니다. 배경에 맞춘 에피폴라 기하와 영상 변환으로 카메라 움직임을 반영하고,
  지면을 추정할 수 있으면 접지점과 물체 내부 광류를 함께 비교해 정면 접근을 확인합니다. 보행자는 약 0.85초 이내의 추가 표본에서
  몸통을 기준으로 다리의 움직임을 비교합니다. 약한 이동 근거는 0.46초 안에서 세 번, 강한 근거는 0.36초 안에서 두 번 확인합니다.
  근거가 잠깐 빠지면 `moving`은 최대 0.40초, `stationary`는 최대 0.24초 유지하며, 추적이 끊어지면 다시 판정합니다.
  움직임 라벨은 `--no-motion-labels`로 끌 수 있습니다.
- 잘린 박스도 내부 특징점이 충분하면 사용할 수 있습니다. 처음 보인 물체, 추적이 끊긴 물체, 특징점이 적거나 판정이 서로
  다른 물체는 `unknown`으로 표시합니다. 카메라와 나란히 움직이는 물체는 단안 영상에서 구분하기 어려울 수 있습니다.
- 웹캠·스트림은 별도 스레드가 가장 최근 프레임만 남기고 `--fps`(기본 10) 간격으로 처리합니다.
  처리 간격을 실제 시스템(ESP32 → 폰, 약 10 FPS)에 맞추고, 처리가 늦어도 지연이 쌓이지 않게 하기 위해서입니다.
- 결과 화면의 박스 색은 경로 판정입니다: 빨강 `in_path`, 주황 `entering`, 노랑 `crossing`, 파랑 `leaving`, 초록 `clear`, 회색은 위험도 분석 파트로 넘기지 않는 검출(ID 없음 또는 합의한 9종이 아님).
  가는 박스와 `?`는 `reliable=False`이고, 왼쪽 위 패널에 트랙별 거리·방위각·TTC·접근 속도와 `reliable=False` 원인이 나옵니다.
  흰 사다리꼴은 통로(좌우 ±0.6 m, 8 m까지)를 `--height`·`--pitch`로 바닥에 투영한 것입니다.
- 키: `q`/`Esc` 종료, `Space` 일시정지, `r` 추적 초기화. 터미널에는 프레임마다 `tracks`(평가했으면 `result`도)를 한 줄 JSON으로 출력합니다 (`--quiet`로 끔).
- 거리는 몸 전체(머리~발)가 보여야 제대로 나옵니다. 노트북 바로 앞에 앉아 있으면 bbox 아래쪽이 화면에 잘려 근사값(`reliable=False`)이 됩니다.
  2~5 m 떨어진 곳에서 카메라 쪽으로 걸어오면 TTC·거리·`in_path`를 확인할 수 있습니다.

라이브러리에서 움직임 라벨을 쓰려면 `HazardPipeline(enable_motion_labels=True, ...)`로 만들고 `process_image`에 원본 프레임을 넘깁니다.
검출 결과를 따로 받는 경우 `process_detections(..., image=bgr_image)`에 같은 프레임을 함께 넘깁니다. 결과는
`pipeline.last_detections`의 `motion_state`입니다. `HazardEvaluator`에 전달되는 `tracking_data`는 기존 8개 트랙 필드를 사용합니다.
- 영상은 좌우 반전하지 않습니다. 방위각 +는 카메라 기준 오른쪽이라, 카메라를 마주 본 사람에게는 왼쪽입니다.
- `영상 소스를 열 수 없습니다`와 함께 `/dev/video*`가 없다고 나오면 운영체제가 카메라를 인식하지 못한 것입니다.
  최근 노트북의 MIPI 카메라(Intel IPU6 등)는 별도 드라이버가 필요하니 USB 웹캠, 스마트폰 IP 카메라 앱, 동영상 파일로 시험하세요.

### 이동 물체만 표시하고 짧은 검출 누락 복구

```bash
uv run python examples/run_video.py --source walk.mp4 --imgsz 480 640 \
  --recover-motion --moving-only --save walk-fusion-moving-only.mp4
```

`--moving-only`는 전체 영상에 `moving`으로 판정된 트랙과 복구된 이동 물체의 박스만 표시합니다.

`--recover-motion`은 약한 이륜차 검출과 이미 `moving`으로 확인된 트랙을 광류로 이어 봅니다. 이륜차 바로 위의 탑승자 검출도
위치가 일치할 때 후보에 사용합니다. 검출이 빠진 프레임에서는 왕복 광류로 검증된 특징점이 있을 때만 박스를 이어 쓰며,
마지막 검출과의 간격이 0.20초를 넘으면 종료합니다. 복구된 박스는 보라색이고, 광류만으로 이은 프레임은 점선으로 표시합니다.
Python에서는 `HazardPipeline(enable_motion_labels=True, enable_motion_recovery=True)`의 `last_recovered_movements`로,
영상 예제에서는 JSON의 `recovered_movements`로 확인할 수 있습니다. 위험도 평가는 `tracking_data`를 받습니다.

`--recover-motion`의 추가 단서로 밀집 광류를 사용합니다. 검출 관측이 세 번 이상 이어진 후보의 위치와 밀집 광류 영역이
두 프레임 연속 일치할 때 보조 `moving` 근거로 사용합니다. 정지 판정이 있으면 이 단서를 사용하지 않습니다.
화면에는 복구한 물체 박스를 그리고, 이 단서로 표시된 항목은 JSON에 `motion_evidence="dense"`로 기록합니다.

### 걸음 흔들림 보정

카메라를 몸에 붙이면 걸을 때 몸이 약 0.9 Hz로 좌우로, 약 1.8 Hz로 위아래로 흔들립니다.
보정하지 않으면 정지한 물체의 좌우 위치·속도가 흔들려, 옆에 주차된 차도 `crossing`처럼 나옵니다.

```python
from object_detected_info import CameraModel, HazardPipeline, UltralyticsDetector, VisualRotationEstimator

cam = CameraModel(640, 480, height_m=1.2, pitch_deg=5.0)
pipeline = HazardPipeline(detector=UltralyticsDetector(), camera=cam,
                          rotation_source=VisualRotationEstimator(cam))   # 영상 광류로 카메라 각도 추정 (PC 시험용, opencv 필요)
tracking_data = pipeline.process_image(bgr_image, capture_time)
```

- 카메라 각도의 출처는 `(image, boxes) → CameraRotation(yaw, pitch, roll)` 함수입니다. IMU(자이로)가 있으면 그 값을 넣는 것을 권장하고,
  없으면 `motion.VisualRotationEstimator`(배경 특징점 광류)를 씁니다. 부호: yaw 오른쪽 +, pitch 아래 +, roll 영상이 시계 방향 + (모두 rad, 누적).
  검출을 다른 곳(Kotlin)에서 하면 `pipeline.process_detections(..., camera_rotation=CameraRotation(...))`로 직접 넘깁니다.
- `stabilize.GaitReference`가 각도에서 걸음 진동만 빼고 사용자의 회전은 남깁니다 (주기 0.55~1.15 Hz 여러 개를 동시에 추정하는 칼만 필터).
- 이 각도로 관측 bbox를 되돌려 TTC를 제외한 모든 지표(거리, 방위각, 좌우 속도, 경로)를 계산하고, 추적기의 예측 위치도 옮깁니다.
- 회전 출처를 주지 않으면 흔들림 보정 없이 계산합니다 (판정 시간 필터는 그대로 동작).

### 안드로이드 적용 시 참고

- 안드로이드에서는 PyTorch를 쓸 수 없어 ultralytics의 `model.track()`을 쓸 수 없습니다. 그래서 추적기를 numpy만으로 구현했습니다.
- 검출은 Kotlin에서 YOLO26n LiteRT(TFLite) 모델로 하고, bbox를 원본 이미지 좌표로 되돌린 뒤(레터박스 해제)
  `(N, 6)` 배열로 넘기는 구성을 가정했습니다 (`detections_from_array`, `process_detections`).
- 필수 의존성은 numpy 하나이며, Python 3.8(numpy 1.24)과 3.13(numpy 2.x)에서 시험을 통과합니다. scipy가 없으면 추적기의 할당을 탐욕 방식으로 대신합니다.
- 흔들림 보정은 카메라 각도가 있을 때만 쓰며, 폰의 자이로(회전 벡터)가 가장 좋습니다. `motion.VisualRotationEstimator`는 OpenCV가 있을 때 쓰는 PC/시험용입니다.

## 주요 설정값 (`config.py`)

| 구분 | 값 |
|---|---|
| 카메라 | 수평 화각 70°, 높이 1.2 m(가슴 착용), 아래로 5° 숙임. 캘리브레이션 값(fx, fy, cx, cy)이 있으면 직접 입력 |
| 통로 | 반폭 0.6 m(+ 물체 반폭), 최대 거리 8 m, 예측 시간 4 s, 거리 모를 때 화면 중앙 ±25 % |
| 지표 | 회귀 창 1 s(좌우 속도 1.5 s), 최소 bbox 12 px, 접근 판정 ε > 0.05 /s(TTC 20 s 이내), 사라진 트랙 1 s 유지, 기록 3 s 보관 |
| 걸음 흔들림 | 걸음 주기 후보 0.55~1.15 Hz, 회전 속도 15 °/s 이상이면 예측 판정 차단 |
| 판정 필터 | 켜짐 0.1(in_path)~0.3 s(crossing), 꺼짐 유지 0.4 s (통로에서 0.5 m 이상 벗어나면 0.2 s) |
| 추적기 | 고신뢰 0.5, 저신뢰 0.1, 새 트랙 0.6, 대기 30프레임(30 FPS 기준) |
| 검출기 | `yolo26n.pt`, 입력 256×320, 신뢰도 0.1 |
| 출력 | 합의한 9종 클래스만, 접근 속도를 모르면 1.11 m/s(`assumed_closing_mps`), 화면 표시용 검출은 ID가 있거나 신뢰도 0.25 이상 |
| 가까운 물체 | 근사 거리 하한 0.3 m, 접근 속도 1 s 이어 쓰기(`speed_hold_s`), 사람 평균 폭 0.5 m |

클래스별 실제 높이(`CLASS_PRIORS`, 예: 사람 1.65 m ± 12 %)는 대략값이라 실제 데이터로 보정하는 것을 권장합니다.
좌우 속도 문턱 0.3 m/s(`lateral_speed_eps`), 시간 필터(`PathFilterConfig`)와 흔들림 보정(`GaitConfig`)도 여기서 바꿉니다.

## 검증

`tests/`의 시험 145개는 핀홀 카메라로 3차원 물체 움직임을 투영해 bbox를 만들고, 추정값을 정답과 비교합니다.

- 사용자가 1.2 m/s로 걸을 때 정면 볼라드: TTC 오차 8 % 이내, 거리 10 % 이내
- 앞을 가로지르는 보행자 → `crossing`, 비스듬히 다가오는 충돌 코스 → `entering`, 옆을 지나가는 차 → `clear`
- bbox 좌표 잡음 1.5 px: TTC 오차 중앙값 15 % 이내
- 추적기: 첫 프레임 즉시 ID, 새 물체는 두 번째 프레임부터 ID, 저신뢰 검출로 트랙 유지, 1초 이내 재등장 시 같은 ID, 카메라 회전 보정
- 흔들림 보정: 걸음 주기 0.6~1.05 Hz 어디서든 흔들림이 줄고, 회전해도 방향을 지연 없이 따라감. 판정 시간 필터(10·24 FPS 같은 시각 동작, 저프레임 동작)
- `tracking_data`: 예시 3프레임의 출력이 합의한 형식과 정확히 일치, 키·순서·타입·클래스 이름 검사, 필수 값은 항상 실수, 실패 프레임 형식
- 위험도 분석 파트 연동: 요구사항대로 값을 엄격하게 검사하는 대역 평가기로 55프레임 연속 처리, 평가기는 한 번만 생성
  (실제 `hazard_evaluator` 모듈은 이 저장소에 없어 시험하지 못함)
- 가까운 물체: 정면 물체가 0.6 m(낮은 물체 0.8 m)까지 사라지지 않고 거리 오차 25 % 이내, 옆을 지나는 차는 `in_path`가 되지 않음

### 가까운 물체의 거리·접근 속도 (측정)

시뮬레이션(보행 1.2 m/s, 걸음 흔들림, 좌표 잡음 2 px, 10 FPS, 20회)에서 정면 사람·자전거·차·볼라드의 0.5~2 m 구간
거리 오차는 중앙값 3 % 이내, 90 %가 12 % 이내이고 접근 속도 오차는 중앙값 0.1 m/s 이내입니다. 1.8 m 앞에 갑자기 나타난 사람은 거리 오차 중앙값 −7 %입니다.
시뮬레이션의 물체는 폭이 일정하므로, 팔을 흔들거나 옆으로 선 실제 사람은 오차가 더 클 수 있습니다.

### 흔들림 보정 효과 (측정)

- **실제 영상** `example.mp4`(몸에 부착한 카메라, 24 fps, 70초): 경로 판정이 바뀌는 횟수(트랙 1초당)가 2.56회에서 **0.37회**로 줄었습니다
  (`--no-stabilize`로 보정을 끄면 0.67회). 추적이 끊기지 않아 트랙도 105개 → 47개로 줄었습니다. 이 영상에는 정답이 없어 판정이 맞는지는 잴 수 없습니다.
- **시뮬레이션** (걸음 흔들림 ±3.5~6.5도, 직진·회전·곡선 보행, 사람·차·볼라드의 위험/안전 상황 수십 가지, 10 FPS, 회전 측정 오차 포함):
  거짓 위험 판정 13.7 % → 4.6 %, 거짓 `crossing` 26 % → 0.5 %, 판정 변화 2.1회/초 → 0.33회/초, 위험 구간 포착 67 % → 94 %, 감지 지연 중앙값 0.1초.
  몸을 45~60도 빠르게 돌 때 지나치는 물체의 위험은 `in_path`로 잠깐 잡히거나(지나간 뒤 최대 약 0.5초) 놓칠 수 있습니다(위험 구간의 약 14 %).
  시뮬레이션은 정답 ID를 쓰고 카메라 각도 오차만 넣었으므로 실제 영상과 다를 수 있습니다.

처리 시간(추적 + 지표 + 출력, 검출 제외)은 노트북 CPU(i5-1340P) 기준 물체 5개 약 1 ms(보정 켬 약 1.8 ms), 20개 약 3.3 ms(켬 약 5.5 ms)/프레임이고,
영상 광류로 카메라 각도를 재면 여기에 약 2 ms가 더 듭니다. 폰에서는 이보다 몇 배 느릴 수 있습니다.

## 아직 구현하지 않은 것

- ESP32 → 폰 이미지 수신 (받은 JPEG를 이미지로 바꾸는 `decode_jpeg`만 준비)
- 실제 `hazard_evaluator` 모듈과의 연동 시험 (대역으로만 확인)
- Kotlin LiteRT 추론과 레터박스 좌표 변환
- 실제 카메라의 화각과 착용 위치에 맞춘 높이·기울기 보정, 클래스 높이 사전정보 보정 (`stop sign` 0.75 m는 국내 규격 미확인)
