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
