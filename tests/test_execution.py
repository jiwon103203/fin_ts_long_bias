"""UPGRADE P1-1 실행 계층: 기존과 동치 · rf · 시가 체결 · 미래 교란."""

import numpy as np
import pandas as pd
import pytest

from long_bias.execution import (apply_execution, effective_delay, parse_rf_spec, period_rf, rf_region)
from long_bias.features import make_dataset
from long_bias.strategy import evaluate, theta_grid
from tests.test_long_bias import _pset, synthetic_ohlc


def _old_apply_execution(pos, ret, cost_bps=0.0, delay=0):   # 작업 전 strategy.apply_execution 그대로
    held = pos.astype(float)
    if delay > 0:
        shifted = np.zeros_like(held)
        shifted[..., delay:] = held[..., :-delay]
        held = shifted
    turnover = np.abs(np.diff(held, axis=-1, prepend=0.0))
    return held * ret - cost_bps * 1e-4 * turnover, held, turnover


@pytest.mark.parametrize("cost,delay", [(0, 0), (5, 0), (5, 1), (10, 2)])
def test_default_is_bitwise_identical(cost, delay):
    rng = np.random.default_rng(0)
    pos = rng.random((3, 7, 400)) > 0.3
    ret = 0.01 * rng.standard_normal(400)
    for a, b in zip(apply_execution(pos, ret, cost, delay), _old_apply_execution(pos, ret, cost, delay)):
        assert np.array_equal(a, b)


def test_next_close_equals_delay1():
    rng = np.random.default_rng(1)
    pos = rng.random((2, 300))
    ret = 0.01 * rng.standard_normal(300)
    a = apply_execution(pos, ret, 5, 0, exec_mode="next_close")
    b = apply_execution(pos, ret, 5, 1)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert effective_delay(2, "next_close") == 2 and effective_delay(0, "close") == 0


def test_constant_half_weight_with_rf():
    rng = np.random.default_rng(2)
    ret = 0.01 * rng.standard_normal(200)
    rf = np.full(200, 1e-4)
    pos = np.full(200, 0.5)
    r, held, turn = apply_execution(pos, ret, 0, 0, rf=rf)
    np.testing.assert_allclose(r, 0.5 * ret + 0.5 * rf)
    # 비용: 처음 한 번 0.5 만큼 회전
    r, _, turn = apply_execution(pos, ret, 10, 0, rf=rf)
    assert turn[0] == 0.5 and turn[1:].sum() == 0
    np.testing.assert_allclose(r[0], 0.5 * ret[0] + 0.5 * rf[0] - 10e-4 * 0.5)


def test_open_close_identity():
    px = synthetic_ohlc("2000-01-03", "2003-12-31")
    ds, _ = make_dataset(px, "paper")
    lhs = 1 + ds["target_ret"]
    rhs = (1 + ds["ret_on"]) * (1 + ds["ret_id"])
    np.testing.assert_allclose(lhs, rhs, rtol=1e-12)


def test_next_open_full_weight_equals_buy_and_hold():
    px = synthetic_ohlc("2000-01-03", "2002-12-31")
    ds, _ = make_dataset(px, "paper")
    ret, on, idr = (ds[c].to_numpy() for c in ("target_ret", "ret_on", "ret_id"))
    pos = np.ones(len(ret))
    r, held, _ = apply_execution(pos, ret, 0, 0, exec_mode="next_open", ret_on=on, ret_id=idr)
    # 첫날은 이전 비중 0 → 장중만 받는다. 이후는 R 과 같다.
    assert r[0] == pytest.approx(idr[0])
    np.testing.assert_allclose(r[1:], ret[1:], rtol=1e-12, atol=1e-15)


def test_next_open_switch_and_fallback():
    ret = np.array([0.02, -0.01, 0.03])
    on = np.array([0.01, 0.005, np.nan])
    idr = (1 + ret) / (1 + np.nan_to_num(on)) - 1
    pos = np.array([1.0, 0.0, 1.0])
    r, held, turn = apply_execution(pos, ret, 0, 0, exec_mode="next_open", ret_on=on, ret_id=idr)
    assert r[0] == pytest.approx(idr[0])             # 0 → 1: 장중만
    assert r[1] == pytest.approx(on[1])              # 1 → 0: 야간만
    assert r[2] == pytest.approx(0.0)                # 시가 없음 → 종가 체결, 이전 비중 0
    np.testing.assert_allclose(held, [1, 0, 0])


@pytest.mark.parametrize("mode", ["close", "next_close", "next_open"])
def test_future_perturbation(mode):
    rng = np.random.default_rng(3)
    T, t = 300, 150
    ret = 0.01 * rng.standard_normal(T)
    on = 0.003 * rng.standard_normal(T)
    idr = (1 + ret) / (1 + on) - 1
    rf = np.full(T, 1e-4)
    pos = rng.random((4, T))
    kw = dict(rf=rf, exec_mode=mode, ret_on=on, ret_id=idr)
    r1, h1, _ = apply_execution(pos, ret, 5, 0, **kw)
    ret2, on2 = ret.copy(), on.copy()
    ret2[t + 1:] = 0.05 * rng.standard_normal(T - t - 1)
    on2[t + 1:] = 0.0
    idr2 = (1 + ret2) / (1 + on2) - 1
    pos2 = pos.copy()
    pos2[:, t + 1:] = rng.random((4, T - t - 1))
    r2, h2, _ = apply_execution(pos2, ret2, 5, 0, **{**kw, "ret_on": on2, "ret_id": idr2})
    np.testing.assert_array_equal(r1[:, :t + 1], r2[:, :t + 1])
    np.testing.assert_array_equal(h1[:, :t + 1], h2[:, :t + 1])


def test_period_rf_uses_rate_at_feat_date():
    rate = pd.Series([3.65, 7.30], index=pd.to_datetime(["2020-01-01", "2020-01-06"]))
    feat = pd.to_datetime(["2020-01-03", "2020-01-06"])
    target = pd.to_datetime(["2020-01-06", "2020-01-07"])
    out = period_rf(rate, feat, target)
    np.testing.assert_allclose(out, [3.65 / 100 * 3 / 365, 7.30 / 100 * 1 / 365])


def test_rf_region_and_spec():
    assert rf_region("^KS11") == "kr" and rf_region("005930.KS") == "kr" and rf_region("KOSDAQ") == "kr"
    assert rf_region("SPY") == "us" and rf_region("SPY", {"SPY": "kr"}) == "kr"
    assert parse_rf_spec("none") == {} and parse_rf_spec("us=a.csv,kr=b.csv") == {"us": "a.csv", "kr": "b.csv"}


def test_evaluate_rf_excess_sharpe_and_default_unchanged():
    ps = _pset()
    base = evaluate(ps, theta_grid(), 252)
    same = evaluate(ps, theta_grid(), 252, exec_mode="close", use_rf=True)   # rf 없음 → 기존과 같음
    pd.testing.assert_frame_equal(base.summary, same.summary)
    ps.rf = np.full(len(ps.ret), 1e-4)
    ev = evaluate(ps, theta_grid(), 252, use_rf=True)
    s = ev.summary.set_index("strategy")
    ex = ps.ret - ps.rf
    from long_bias.strategy import yearly_stats, year_starts
    assert s.loc["B&H", "avg_sharpe"] == pytest.approx(yearly_stats(ex, year_starts(ps.year), 252)["sharpe"].mean())
    # 비중이 실수면 accuracy 는 0.5 기준
    from long_bias.strategy import _metrics
    m = _metrics(np.full((1, len(ps.ret)), 0.6), ps, year_starts(ps.year), 252, 0, 0)
    assert m["accuracy"][0] == pytest.approx((ps.y == 1).mean()) and m["frac_long"][0] == pytest.approx(0.6)
