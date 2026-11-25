"""
features.py 검증.
핀홀 카메라로 3D 물체 움직임을 투영해 bbox 를 만들고(simulation.py), 추정값을 정답과 비교한다.
"""
import pytest

from object_detected_info.config import CameraModel, FeatureConfig
from object_detected_info.features import (
    HazardFeatureExtractor,
    Observation,
    choose_scale_dim,
    exit_hint_from_borders,
    vote_class,
)
from simulation import CAM, by_id, example_window, rel_err, simulate_features


def det(tid, bbox, conf=0.9, cls="person", cid=0):
    return {"track_id": tid, "class_id": cid, "class_name": cls, "confidence": conf, "bbox": bbox}


def obs(t, bbox=(300, 100, 340, 200), conf=0.9, cid=0, name="person", borders=()):
    return Observation(t, int(t * 10), tuple(bbox), conf, cid, name, tuple(borders))


# ------------------------------------------------------------------ 예시 / 공식
def test_user_example_window():
    ex = HazardFeatureExtractor(CameraModel(640, 480))
    for fr in example_window(with_images=False)["frames"]:
        feats = ex.update(fr["frame_index"], fr["timestamp"], fr["detections"])
    person, car = by_id(feats, 1), by_id(feats, 2)

    assert person.status == "tracked" and person.motion == "approaching" and person.path == "in_path"
    assert person.ttc_s == pytest.approx(1.42, abs=0.005)
    assert person.distance_m == pytest.approx(1.92, abs=0.005)
    assert person.bearing_deg == pytest.approx(-1.25, abs=0.005)
    assert person.closing_speed_mps == pytest.approx(1.352, abs=0.001)
    assert abs(person.lateral_at_contact_m) < 0.05          # 방위각이 일정 → 정면 충돌 코스
    assert person.flags == [] and person.reliable

    assert car.status == "lost" and car.exit_hint == "exited_right"
    assert car.motion == "receding" and car.path == "clear"
    assert {"truncated", "few_obs", "bearing_biased", "distance_inconsistent"} <= set(car.flags)
    assert not car.reliable


def test_two_frames_match_mobileye_formula():
    ex = HazardFeatureExtractor(CAM)
    ex.update(0, 0.0, [det(7, [300, 100, 340, 200])])
    feats = ex.update(1, 0.5, [det(7, [295, 90, 345, 215])])
    # S = 125 / 100 → TTC = Δt / (S − 1) = 0.5 / 0.25 = 2.0
    assert by_id(feats, 7).ttc_s == pytest.approx(2.0)
    assert "few_obs" in by_id(feats, 7).flags                # 관측 2개는 아직 신뢰하지 않음


# ------------------------------------------------------------------ 시뮬레이션 장면
def test_static_bollard_ahead_while_user_walks():
    feats, truth = simulate_features([dict(id=1, cls="bollard", X0=0.1, D0=5.0, H=0.85, W=0.2)], user_speed=1.2)
    tr, gt = by_id(feats, 1), truth[1]
    assert tr.path == "in_path" and tr.motion == "approaching" and tr.reliable
    assert rel_err(tr.ttc_s, gt["D"] / gt["closing"]) < 0.08
    assert rel_err(tr.distance_m, gt["D"]) < 0.10
    assert rel_err(tr.closing_speed_mps, 1.2) < 0.10


def test_crossing_pedestrian_while_user_stands():
    feats, _ = simulate_features([dict(id=2, cls="person", X0=-2.4, D0=4.0, vX=1.2, H=1.70, W=0.5)])
    tr = by_id(feats, 2)
    assert tr.motion == "steady" and tr.ttc_s is None
    assert tr.lateral_motion == "left_to_right"
    assert tr.path == "crossing"
    assert rel_err(tr.lateral_speed_mps, 1.2) < 0.15
    assert tr.time_to_corridor_entry_s is not None and tr.time_to_corridor_entry_s < 1.0


def test_receding_person_ahead():
    feats, _ = simulate_features([dict(id=3, cls="person", X0=0.0, D0=3.0, vZ=-1.5, H=1.70, W=0.5)], user_speed=1.0)
    tr = by_id(feats, 3)
    assert tr.motion == "receding" and tr.ttc_s is None and tr.path == "in_path"
    assert tr.closing_speed_mps < 0


def test_car_passing_beside_is_clear():
    feats, truth = simulate_features([dict(id=4, cls="car", X0=2.5, D0=12.0, vZ=3.0, H=1.5, W=1.8)])
    tr, gt = by_id(feats, 4), truth[4]
    assert tr.motion == "approaching"
    assert rel_err(tr.ttc_s, gt["D"] / gt["closing"]) < 0.08
    assert tr.path == "clear"
    assert tr.lateral_at_contact_m == pytest.approx(2.5, abs=0.4)


def test_diagonal_collision_course_is_entering():
    feats, truth = simulate_features(
        [dict(id=5, cls="person", X0=1.6, D0=5.0, vX=-0.5, vZ=0.5, H=1.70, W=0.5)], user_speed=1.0)
    tr, gt = by_id(feats, 5), truth[5]
    ttc_true = gt["D"] / gt["closing"]
    x_contact_true = gt["X"] + gt["vX"] * ttc_true             # 약 −0.07 m: 정면으로 들어옴
    assert tr.path == "entering"
    assert tr.lateral_at_contact_m == pytest.approx(x_contact_true, abs=0.3)
    assert rel_err(tr.ttc_s, ttc_true) < 0.08


def test_ttc_is_robust_to_bbox_noise():
    errs = []
    for seed in range(20):
        feats, truth = simulate_features([dict(id=6, cls="bollard", X0=0.1, D0=5.0, H=0.85, W=0.2)],
                                         user_speed=1.2, noise_px=1.5, seed=seed)
        errs.append(rel_err(by_id(feats, 6).ttc_s, truth[6]["D"] / truth[6]["closing"]))
    errs.sort()
    assert errs[len(errs) // 2] < 0.15                         # 중앙값
    assert errs[-1] < 0.40                                     # 최악값


def test_obstacle_leaving_bottom_edge_reports_exit_bottom():
    feats, _ = simulate_features([dict(id=10, cls="bollard", X0=0.0, D0=3.0, H=0.85, W=0.2)],
                                 user_speed=1.2, duration=2.3)
    tr = by_id(feats, 10)
    assert tr.status == "lost" and tr.exit_hint == "exited_bottom" and tr.frames_since_seen > 0


# ------------------------------------------------------------------ 잘림 / 품질 플래그
def test_bottom_truncation_switches_to_width():
    ex = HazardFeatureExtractor(CAM)
    for k, (x1, x2) in enumerate([(280, 360), (270, 370), (260, 380)]):
        feats = ex.update(k, k * 0.1, [det(8, [x1, 200, x2, 480])])
    tr = by_id(feats, 8)
    assert tr.scale_dim == "width" and tr.ttc_s is not None and "truncated" in tr.flags


def test_double_truncation_disables_ttc():
    ex = HazardFeatureExtractor(CAM)
    for k in range(3):
        feats = ex.update(k, k * 0.1, [det(9, [0, 0, 640, 480])])
    tr = by_id(feats, 9)
    assert tr.ttc_s is None and "scale_unavailable" in tr.flags and not tr.reliable


def test_small_bbox_disables_ttc():
    ex = HazardFeatureExtractor(CAM)
    for k in range(3):
        feats = ex.update(k, k * 0.1, [det(3, [300, 200, 305, 210 + k])])
    tr = by_id(feats, 3)
    assert tr.ttc_s is None and "small_bbox" in tr.flags and not tr.reliable


def test_unknown_class_without_distance_uses_center_band():
    ex = HazardFeatureExtractor(CAM)
    for k in range(3):   # 실제 크기를 모르고 바닥에도 닿지 않는 클래스 → 거리를 알 근거가 없음
        feats = ex.update(k, k * 0.1, [det(4, [280, 100, 360, 180], cls="traffic light")])
    tr = by_id(feats, 4)
    assert tr.distance_m is None and "no_distance" in tr.flags and not tr.reliable
    assert tr.path == "in_path"


def test_bottom_cut_object_gets_upper_bound_distance():
    ex = HazardFeatureExtractor(CAM)
    for k in range(3):   # 실제 크기를 모르는 클래스 + 하단 잘림 → 화면 맨 아래 바닥(약 1.9 m)보다 가깝다는 것만 안다
        feats = ex.update(k, k * 0.1, [det(4, [280, 300, 360, 480], cls="mystery")])
    tr = by_id(feats, 4)
    assert tr.distance_m == pytest.approx(1.88, abs=0.03) and tr.distance_source == "near_bound"
    assert "approx_distance" in tr.flags and not tr.reliable
    assert tr.path == "in_path" and tr.category == "unknown"


def test_bottom_cut_object_on_the_side_stays_clear():
    ex = HazardFeatureExtractor(CAM)
    for k in range(4):   # 화면 오른쪽 아래 구석에 잘린 물체: 근사 거리가 있어도 통로 안으로 보지 않는다
        feats = ex.update(k, k * 0.1, [det(4, [520, 300, 640, 480], cls="car")])
    tr = by_id(feats, 4)
    assert tr.distance_m is not None and tr.path == "clear"


def test_low_confidence_flag():
    ex = HazardFeatureExtractor(CAM)
    for k in range(3):
        feats = ex.update(k, k * 0.1, [det(5, [300, 100, 340, 200], conf=0.3)])
    assert "low_confidence" in by_id(feats, 5).flags


def test_reliable_ignores_warning_flags():
    feats, _ = simulate_features([dict(id=1, cls="bollard", X0=0.1, D0=5.0, H=0.85, W=0.2)], user_speed=1.2)
    tr = by_id(feats, 1)
    tr.flags = ["truncated", "bearing_biased", "lateral_approx", "distance_inconsistent"]
    assert tr.reliable
    tr.flags = ["poor_fit"]
    assert not tr.reliable


# ------------------------------------------------------------------ 기록 관리
def test_detection_without_track_id_is_ignored():
    ex = HazardFeatureExtractor(CAM)
    assert ex.update(0, 0.0, [det(None, [300, 150, 340, 300])]) == []


def test_duplicate_track_id_keeps_highest_confidence():
    ex = HazardFeatureExtractor(CAM)
    feats = ex.update(0, 0.0, [det(1, [100, 100, 140, 200], conf=0.5), det(1, [300, 100, 340, 200], conf=0.9)])
    assert by_id(feats, 1).bbox == (300.0, 100.0, 340.0, 200.0)


def test_same_timestamp_replaces_observation():
    ex = HazardFeatureExtractor(CAM)
    ex.update(0, 0.0, [det(1, [300, 100, 340, 200])])
    feats = ex.update(0, 0.0, [det(1, [300, 100, 340, 202])])
    assert by_id(feats, 1).n_obs == 1 and by_id(feats, 1).bbox[3] == 202.0


def test_time_going_backwards_resets_history():
    ex = HazardFeatureExtractor(CAM)
    ex.update(0, 10.0, [det(1, [300, 100, 340, 200])])
    ex.update(1, 10.1, [det(1, [300, 100, 340, 202])])
    feats = ex.update(2, 5.0, [det(1, [300, 100, 340, 204])])
    assert by_id(feats, 1).n_obs == 1 and by_id(feats, 1).age_s == 0.0


def test_lost_track_expires_then_history_is_deleted():
    cfg = FeatureConfig()
    ex = HazardFeatureExtractor(CAM, features=cfg)
    ex.update(0, 0.0, [det(1, [300, 100, 340, 200])])
    assert by_id(ex.update(1, 0.5, []), 1).status == "lost"
    assert ex.update(2, 0.5 + cfg.lost_ttl_s, []) == []        # lost_ttl_s 지나면 결과에서 빠짐
    assert ex.track_ids == [1]                                 # 기록은 아직 남아 있음
    ex.update(3, cfg.history_ttl_s + 0.1, [])
    assert ex.track_ids == []                                  # history_ttl_s 지나면 기록도 삭제


# ------------------------------------------------------------------ 순수 함수
def test_vote_class_uses_confidence_sum():
    window = [obs(0.0, cid=1, name="bicycle", conf=0.9),
              obs(0.1, cid=3, name="motorcycle", conf=0.5),
              obs(0.2, cid=3, name="motorcycle", conf=0.5)]
    assert vote_class(window) == (3, "motorcycle")


def test_choose_scale_dim():
    assert choose_scale_dim([obs(0.0), obs(0.1, borders=("left",))]) == "height"
    assert choose_scale_dim([obs(0.0), obs(0.1, borders=("bottom",))]) == "width"
    assert choose_scale_dim([obs(0.0, borders=("top",)), obs(0.1, borders=("right",))]) is None


def test_exit_hint_priority():
    assert exit_hint_from_borders(("left", "bottom")) == "exited_bottom"
    assert exit_hint_from_borders(("top", "right")) == "exited_right"
    assert exit_hint_from_borders(()) == "missed"
