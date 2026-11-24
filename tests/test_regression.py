import math

import pytest

from object_detected_info.regression import weighted_linear_fit


def test_exact_line_is_recovered():
    ts = [-1.0, -0.5, 0.0]
    ys = [3.0 + 2.0 * t for t in ts]
    fit = weighted_linear_fit(ts, ys)
    assert fit.slope == pytest.approx(2.0)
    assert fit.at(0.0) == pytest.approx(3.0)
    assert fit.r2 == pytest.approx(1.0)


def test_weights_pull_line_toward_heavy_points():
    ts = [0.0, 1.0, 2.0]
    ys = [0.0, 1.0, 0.0]
    light_middle = weighted_linear_fit(ts, ys, [1.0, 0.01, 1.0])
    heavy_middle = weighted_linear_fit(ts, ys, [1.0, 10.0, 1.0])
    assert light_middle.at(1.0) < heavy_middle.at(1.0)
    assert light_middle.slope == pytest.approx(0.0)


def test_constant_values_give_r2_one():
    fit = weighted_linear_fit([0.0, 1.0, 2.0], [5.0, 5.0, 5.0])
    assert fit.slope == pytest.approx(0.0)
    assert fit.r2 == 1.0


@pytest.mark.parametrize(
    "ts, ys, ws",
    [
        ([0.0], [1.0], None),                  # 점 1개
        ([1.0, 1.0], [1.0, 2.0], None),        # 시각이 모두 같음
        ([0.0, 1.0], [1.0, 2.0], [0.0, 0.0]),  # 가중치 합 0
        ([0.0, 1.0], [1.0], None),             # 길이 불일치
    ],
)
def test_degenerate_inputs_return_none(ts, ys, ws):
    assert weighted_linear_fit(ts, ys, ws) is None


def test_slope_standard_error():
    """점이 2개면 표준오차를 알 수 없고, 정확한 직선이면 0, 잡음이 있으면 알려진 공식과 같다."""
    assert weighted_linear_fit([0.0, 1.0], [0.0, 2.0]).slope_se is None
    exact = weighted_linear_fit([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0])
    assert exact.slope_se == pytest.approx(0.0, abs=1e-12)
    ts = [0.0, 1.0, 2.0, 3.0]
    ys = [1.0, 3.1, 4.9, 7.2]
    fit = weighted_linear_fit(ts, ys)
    resid = [y - fit.at(t) for t, y in zip(ts, ys)]
    tm = sum(ts) / 4
    expected = math.sqrt(sum(r * r for r in resid) / 2 / sum((t - tm) ** 2 for t in ts))
    assert fit.slope_se == pytest.approx(expected, rel=1e-9)
