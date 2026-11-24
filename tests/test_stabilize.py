"""
stabilize.py · geometry.rotate_bbox 검증: 걸음 흔들림을 뺀 기준 방향, 카메라 회전에 따른 bbox 이동, 판정 시간 필터.
"""
import math

import numpy as np
import pytest

from object_detected_info.config import CameraModel, GaitConfig, PathFilterConfig
from object_detected_info.features import HazardFeatureExtractor
from object_detected_info.geometry import rotate_bbox
from object_detected_info.stabilize import CameraRotation, GaitReference, PathFilter

CAM = CameraModel(640, 480, hfov_deg=70.0, height_m=1.2, pitch_deg=5.0)


def point_bearing(u, v):
    """화면 점의 (좌우 각도, 아래 각도) (라디안, 오른쪽+, 아래+)."""
    return math.atan((u - CAM.cx) / CAM.fx), math.atan((v - CAM.cy) / CAM.fy)


# ------------------------------------------------------------------ rotate_bbox
def test_rotate_bbox_yaw_moves_content_back():
    """카메라가 오른쪽으로 10° 돌아가 있을 때 본 정지 물체를 기준 자세로 옮기면 10° 오른쪽에 있는 것으로 보인다."""
    bbox = (300.0, 200.0, 340.0, 300.0)                     # 카메라 정면(기준보다 10° 오른쪽에 있는 카메라가 본 위치)
    out = rotate_bbox(CAM, bbox, math.radians(10), 0.0)
    cu = (out[0] + out[2]) / 2
    assert point_bearing(cu, 240)[0] == pytest.approx(math.radians(10), abs=0.002)
    assert out[2] - out[0] == pytest.approx(40, abs=2.5)    # 크기는 크게 달라지지 않는다
    # 세로는 그대로
    assert out[1] == pytest.approx(200.0, abs=1e-6) and out[3] == pytest.approx(300.0, abs=1e-6)


def test_rotate_bbox_pitch_and_inverse():
    """아래로 5° 숙여 본 물체를 기준 자세로 옮기면 아래로 옮겨가고, 반대로 옮기면 원래 자리로 돌아온다."""
    bbox = (310.0, 180.0, 350.0, 280.0)
    down = rotate_bbox(CAM, bbox, 0.0, math.radians(5))
    assert down[3] > bbox[3]                                # 카메라가 더 숙이면 물체는 위로 보임 → 되돌리면 아래로
    back = rotate_bbox(CAM, down, 0.0, -math.radians(5))
    assert back == pytest.approx(bbox, abs=1e-6)
    both = rotate_bbox(CAM, rotate_bbox(CAM, bbox, 0.1, 0.05), -0.1, -0.05)
    assert both == pytest.approx(bbox, abs=1e-6)


def test_rotate_bbox_roll_keeps_size_and_returns():
    """기울어진 화면은 박스 중심만 돌려 되돌리고 크기는 유지한다."""
    bbox = (400.0, 220.0, 440.0, 320.0)                    # 화면 오른쪽에 있는 물체
    rolled = rotate_bbox(CAM, bbox, 0.0, 0.0, math.radians(10))  # 영상이 10° 시계 방향으로 기울어 있던 관측
    assert rolled[2] - rolled[0] == pytest.approx(40.0, abs=1e-6)
    assert rolled[3] - rolled[1] == pytest.approx(100.0, abs=1e-6)
    assert rolled[0] > bbox[0] - 60 and rolled[3] < bbox[3]   # 오른쪽 물체는 반시계로 되돌리면 아래로 내려간다
    assert rotate_bbox(CAM, bbox, 0.0, 0.0, 0.0) == bbox


# ------------------------------------------------------------------ GaitReference
def sway_signal(duration, fps, amp_deg, freq, turns=(), seed=0):
    """(시각, 실제 방향[도], 카메라 yaw[도]) 을 만든다. 실제 방향은 일정 속도 회전의 합."""
    rng = np.random.default_rng(seed)
    n = int(duration * fps)
    t = np.arange(n) / fps
    psi = np.zeros(n)
    for start, angle, length in turns:
        psi += angle * np.clip((t - start) / length, 0, 1)
    phase = rng.uniform(0, 2 * math.pi)
    yaw = psi + amp_deg * np.sin(2 * math.pi * freq * t + phase) + rng.normal(0, 0.1, n)
    return t, psi, yaw


def run_reference(t, yaw, cfg=None):
    ref = GaitReference(cfg)
    out = []
    for ti, y in zip(t, yaw):
        out.append(math.degrees(ref.update(float(ti), CameraRotation(math.radians(y), 0.0, 0.0)).yaw))
    return np.array(out)


@pytest.mark.parametrize("freq", [0.6, 0.75, 0.9, 1.05])
def test_gait_reference_removes_sway_at_any_stride(freq):
    """걸음 주기가 0.6~1.05 Hz 어디든 흔들림(±5°)이 크게 줄어든다."""
    t, psi, yaw = sway_signal(20.0, 10.0, 5.0, freq, seed=1)
    ref = run_reference(t, yaw)
    settled = t > 5.0
    rms = math.sqrt(np.mean((ref[settled] - psi[settled]) ** 2))
    assert rms < 1.6, rms                                  # 흔들림 표준편차는 약 3.5°
    assert rms < 0.45 * math.sqrt(np.mean((yaw[settled] - psi[settled]) ** 2))


def test_gait_reference_follows_turn_without_lag():
    """흔들리면서 돌아도 기준 방향이 실제 방향을 따라간다 (1초 평균은 0.5~0.9초 늦는다)."""
    t, psi, yaw = sway_signal(12.0, 10.0, 5.0, 0.9, turns=[(4.0, 60.0, 2.0)], seed=2)
    ref = run_reference(t, yaw)
    turning = (t >= 5.0) & (t <= 7.0)
    err_ref = np.sqrt(np.mean((ref[turning] - psi[turning]) ** 2))
    mean_1s = np.array([yaw[(t > ti - 1.0) & (t <= ti)].mean() for ti in t])
    err_mean = np.sqrt(np.mean((mean_1s[turning] - psi[turning]) ** 2))
    assert err_ref < 6.0 and err_ref < 0.5 * err_mean


def test_gait_reference_turn_rate_and_drift():
    """일정하게 흘러가는 측정 오차(드리프트)는 방향 변화로 보지 않고, 회전하면 turn_rate_dps 가 커진다."""
    t = np.arange(0, 20, 0.1)
    yaw = 5.0 * np.sin(2 * math.pi * 0.9 * t) + 0.3 * t    # 실제 방향 변화 없음 + 0.3°/s 드리프트
    ref = GaitReference()
    last = None
    for ti, y in zip(t, yaw):
        last = ref.update(float(ti), CameraRotation(math.radians(y), 0.0, 0.0))
    assert abs(last.turn_rate_dps) < 3.0
    t2 = np.arange(0, 12, 0.1)
    yaw2 = 5.0 * np.sin(2 * math.pi * 0.9 * t2) + 40.0 * np.clip((t2 - 6.0) / 1.0, 0, 1)
    ref2 = GaitReference()
    rates = [ref2.update(float(ti), CameraRotation(math.radians(y), 0.0, 0.0)).turn_rate_dps for ti, y in zip(t2, yaw2)]
    assert max(rates) > 10.0


def test_gait_reference_restart_and_reset():
    ref = GaitReference()
    assert not ref.started
    ref.update(0.0, CameraRotation(0.1, 0.0, 0.0))
    assert ref.started and ref.state.yaw == pytest.approx(0.1)
    ref.update(0.1, CameraRotation(0.12, 0.0, 0.0))
    ref.update(5.0, CameraRotation(0.9, 0.0, 0.0))          # 5초 끊김 → 새 방향에서 다시 시작
    assert ref.state.yaw == pytest.approx(0.9)
    ref.reset()
    assert not ref.started


def test_gait_frequency_configurable():
    cfg = GaitConfig(stride_hz=(0.9,), rate_noise_dps=30.0)
    ref = GaitReference(cfg)
    assert ref.update(0.0, CameraRotation()).angles() == (0.0, 0.0, 0.0)


# ------------------------------------------------------------------ PathFilter
def drive(filt, seq, fps=10.0, start=100.0, margin=None, track=1):
    """라벨 열을 한 프레임씩 넣고 출력을 모은다."""
    out = []
    for k, lab in enumerate(seq):
        out.append(filt.update(track, start + k / fps, lab, margin))
    return out


def test_path_filter_confirms_after_two_frames():
    f = PathFilter()
    assert drive(f, ["in_path", "in_path", "in_path"])[:1] == ["clear"]     # 첫 프레임은 아직
    f = PathFilter()
    assert drive(f, ["clear", "in_path", "in_path"])[1] == "clear"
    assert drive(PathFilter(), ["clear", "in_path", "in_path"])[2] == "in_path"


def test_path_filter_ignores_single_frame_blips():
    f = PathFilter()
    out = drive(f, ["clear", "entering", "clear", "crossing", "clear", "clear"])
    assert set(out) == {"clear"}


def test_path_filter_orders_danger():
    f = PathFilter()
    out = drive(f, ["in_path", "in_path", "in_path", "leaving", "leaving", "leaving", "clear"])
    # 위험에서 leaving 으로 내려가도 hold 동안 더 위험한 판정을 유지한다
    assert out[2] == "in_path" and out[4] == "in_path"
    assert drive(PathFilter(), ["crossing"] * 4)[-1] == "crossing"
    assert drive(PathFilter(), ["entering"] * 4)[-1] == "entering"


def test_path_filter_holds_then_releases():
    f = PathFilter(PathFilterConfig(hold_s=0.4))
    drive(f, ["in_path"] * 5, fps=10)                   # 10 FPS, 0.5 s
    out = [f.update(1, 100.5 + k / 10, "clear", -0.3) for k in range(8)]
    assert out[0] == "in_path" and out[3] == "in_path"   # 0.4 s 동안 유지
    assert out[-1] == "clear"


def test_path_filter_releases_fast_when_clearly_outside():
    cfg = PathFilterConfig(hold_s=1.0, release_fast_s=0.2, release_margin_m=0.5)
    f = PathFilter(cfg)
    drive(f, ["in_path"] * 5)
    t0 = 200.0
    out_far = [f.update(1, t0 + k / 10, "clear", 1.2) for k in range(5)]   # 1.2 m 벗어남
    assert out_far[2] == "clear" and out_far[-1] == "clear"
    f2 = PathFilter(cfg)
    drive(f2, ["in_path"] * 5)
    out_near = [f2.update(1, t0 + k / 10, "clear", 0.1) for k in range(5)]  # 통로 바로 밖 → 천천히 해제
    assert out_near[3] == "in_path"


def test_path_filter_frame_rate_independent():
    """같은 시간 동안 10 FPS 와 24 FPS 에서 같은 시각에 켜지고 꺼진다."""
    def first_on_off(fps):
        f = PathFilter()
        labs = ["clear"] * round(0.4 * fps) + ["in_path"] * round(1.0 * fps) + ["clear"] * round(1.0 * fps)
        out = drive(f, labs, fps=fps)
        on = next(i for i, lab in enumerate(out) if lab == "in_path") / fps
        start = int(1.6 * fps)
        off = next(i for i, lab in enumerate(out[start:], start) if lab == "clear") / fps
        return on, off
    on10, off10 = first_on_off(10.0)
    on24, off24 = first_on_off(24.0)
    assert abs(on10 - on24) < 0.15 and abs(off10 - off24) < 0.15


def test_path_filter_works_at_low_fps():
    """프레임 간격이 확인 창(0.1초)보다 길어도(5 FPS) 켜진다."""
    f = PathFilter()
    out = [f.update(1, 100 + k / 5.0, "in_path", -0.5) for k in range(4)]
    assert out[-1] == "in_path"


def test_path_filter_forget_and_disable():
    f = PathFilter()
    drive(f, ["in_path"] * 4)
    f.forget([2])                                            # 1번 트랙은 사라짐
    assert f.get(1) is None
    disabled = HazardFeatureExtractor(CAM, path_filter=PathFilterConfig(enabled=False))
    assert disabled._filter is None


# ------------------------------------------------------------------ 걸음 흔들림 속 판정
def walking_scene(cls, X0, D0, height, width, seed, fps=10.0, dur=6.0, user_v=1.2, sway_deg=5.0):
    """1.2 m/s 로 걷는 동안 정지한 물체의 bbox 를 (걸음 흔들림이 있는) 카메라로 본 검출과 카메라 각도를 만든다."""
    from gait_scene import bbox_of_static

    rng = np.random.default_rng(seed)
    n = int(dur * fps) + 1
    f = 0.9
    phase = rng.uniform(0, 2 * math.pi)
    frames, rots, dets = [], [], []
    for k in range(n):
        t = k / fps
        psi = math.radians(sway_deg) * math.sin(2 * math.pi * f * t + phase)
        theta = math.radians(2.5) * math.sin(2 * math.pi * 2 * f * t + phase)
        bbox = bbox_of_static(CAM, X0, D0 - user_v * t, height, width, psi, theta)
        if bbox is not None:
            b = [c + rng.normal(0, 1.0) for c in bbox]
            dets.append({"track_id": 1, "class_id": 0, "class_name": cls, "confidence": 0.9, "bbox": b})
        else:
            dets.append(None)
        rots.append(CameraRotation(psi, theta, 0.0))
        frames.append(t)
    return frames, dets, rots


def count_flips_and_labels(with_rotation, cls="car", X0=3.0, D0=15.0, height=1.5, width=1.8, seeds=(1, 2, 3)):
    flips, labels = 0, {}
    for seed in seeds:
        frames, dets, rots = walking_scene(cls, X0, D0, height, width, seed)
        ex = HazardFeatureExtractor(CAM)
        prev = None
        for k, (t, d) in enumerate(zip(frames, dets)):
            feats = ex.update(k, 100.0 + t, [d] if d is not None else [], rots[k] if with_rotation else None)
            for f in feats:
                if f.status != "tracked":
                    continue
                labels[f.path_raw] = labels.get(f.path_raw, 0) + 1
                if prev is not None and f.path_raw != prev:
                    flips += 1
                prev = f.path_raw
    total = sum(labels.values())
    return flips, {k: v / total for k, v in labels.items()}


def test_parked_car_labels_are_stable_with_camera_rotation():
    """흔들리는 카메라로 옆에 주차된 차를 볼 때, 카메라 각도를 주면 판정이 덜 흔들리고 거짓 crossing 이 줄어든다."""
    flips_rot, share_rot = count_flips_and_labels(True)
    flips_none, share_none = count_flips_and_labels(False)
    assert flips_rot < 0.5 * max(1, flips_none) or flips_none < 3
    assert share_rot.get("crossing", 0) <= share_none.get("crossing", 0) + 1e-9
    assert share_rot.get("clear", 0) > 0.8
