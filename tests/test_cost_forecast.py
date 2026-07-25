import numpy as np

from modules.module3_cost import forecast_price_arima, backtest_arima_full


def _series(n=30):
    # Deterministic upward series with mild noise.
    rng = np.random.RandomState(0)
    return list(100 + np.arange(n) * 0.5 + rng.normal(0, 1.0, n))


def test_forecast_length_and_valid_interval():
    point, lower, upper = forecast_price_arima(_series(30), steps=3)
    assert len(point) == len(lower) == len(upper) == 3
    for lo, pt, hi in zip(lower, point, upper):
        assert lo <= pt <= hi          # valid 95% interval ordering
        assert np.isfinite([lo, pt, hi]).all()


def test_short_series_still_returns_requested_length():
    # < 4 points falls back to a linear trend but must honor `steps`.
    point, lower, upper = forecast_price_arima([1.0, 2.0, 3.0], steps=4)
    assert len(point) == 4
    for lo, pt, hi in zip(lower, point, upper):
        assert lo <= pt <= hi


def test_backtest_reports_mase_vs_naive():
    res = backtest_arima_full(_series(40), holdout=3)
    assert res is not None
    assert res["mape"] is not None and res["mape"] >= 0
    assert res["mase_arima"] > 0 and res["mase_naive"] > 0
    # Order is a (p,d,q) tuple when pmdarima is available, else None
    # (module3 falls back to a linear trend) — tolerate both for CI.
    assert res["order"] is None or (
        isinstance(res["order"], tuple) and len(res["order"]) == 3)
