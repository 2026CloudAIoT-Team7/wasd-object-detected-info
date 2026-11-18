import math

import pytest

from object_detected_info.config import CameraModel, CorridorConfig
from object_detected_info.geometry import (
    RangeEstimate,
    bearing_deg,
    fuse_ranges,
    ground_range,
    ground_range_rel_error,
    in_center_band,
    in_corridor,
    object_half_width_m,
    size_range,
    tan_bearing,
    touching_borders,
)

CAM = CameraModel(640, 480)


def test_camera_defaults_from_hfov():
    assert CAM.fx == pytest.approx(320 / math.tan(math.radians(35)))
    assert CAM.fx == pytest.approx(457.01, abs=0.01)
    assert CAM.fy == CAM.fx and (CAM.cx, CAM.cy) == (320.0, 240.0)


def test_camera_resized_scales_intrinsics():
    small = CAM.resized(320, 240)
    assert (small.fx, small.cx, small.cy) == pytest.approx((CAM.fx / 2, 160.0, 120.0))
    assert small.height_m == CAM.height_m and small.pitch_deg == CAM.pitch_deg


def test_touching_borders():
    assert touching_borders([100, 100, 200, 200], 640, 480) == ()
    assert touching_borders([0, 100, 200, 480], 640, 480) == ("left", "bottom")
    assert touching_borders([500, 1, 639, 300], 640, 480) == ("top", "right")


def test_bearing_sign_and_center():
    assert tan_bearing(CAM, 320) == 0.0
    assert bearing_deg(tan_bearing(CAM, 640)) == pytest.approx(35.0)
    assert bearing_deg(tan_bearing(CAM, 0)) == pytest.approx(-35.0)


def test_ground_range_at_principal_row_and_above_horizon():
    # 주점 행(v = cy)은 수평선 아래 pitch(5°) 방향 → D = H / tan(5°)
    assert ground_range(CAM, 240) == pytest.approx(1.2 / math.tan(math.radians(5)))
    # 수평선 위쪽 행은 지면과 만나지 않음
    assert ground_range(CAM, 150) is None
    # 아래쪽 행일수록 가깝다
    assert ground_range(CAM, 470) < ground_range(CAM, 400) < ground_range(CAM, 300)


def test_ground_range_error_grows_with_distance():
    near, far = ground_range_rel_error(CAM, 2.0, 2.0), ground_range_rel_error(CAM, 10.0, 2.0)
    assert near == pytest.approx(0.079, abs=0.003)
    assert far > 3 * near


def test_size_range():
    assert size_range(CAM, 100.0, 1.65) == pytest.approx(CAM.fy * 1.65 / 100.0)


def test_fuse_single_and_weighted():
    single = fuse_ranges([RangeEstimate("ground", 4.0, 0.1)])
    assert (single.distance_m, single.source, single.inconsistent) == (4.0, "ground", False)

    fused = fuse_ranges([RangeEstimate("ground", 4.0, 0.05), RangeEstimate("size", 5.0, 0.2)])
    assert fused.source == "fused" and not fused.inconsistent
    assert 4.0 < fused.distance_m < 4.2          # 오차가 작은 쪽(ground)에 가깝다
    assert fused.rel_err < 0.05


def test_fuse_flags_inconsistent_and_caps_distance():
    bad = fuse_ranges([RangeEstimate("ground", 2.0, 0.05), RangeEstimate("size", 6.0, 0.1)])
    assert bad.inconsistent
    assert fuse_ranges([RangeEstimate("size", 100.0, 0.1)], max_distance_m=30.0).distance_m == 30.0
    assert fuse_ranges([]) is None


def test_corridor_checks():
    corridor = CorridorConfig()
    half = object_half_width_m(CAM, 50, 3.0)
    assert half == pytest.approx(0.5 * 50 / CAM.fx * 3.0)
    assert in_corridor(0.7, 3.0, 0.2, corridor)          # 가장자리가 걸침
    assert not in_corridor(0.9, 3.0, 0.2, corridor)
    assert not in_corridor(0.0, 9.0, 0.2, corridor)      # 최대 거리 밖
    assert in_center_band(300, 340, CAM, 0.25)
    assert not in_center_band(500, 600, CAM, 0.25)
