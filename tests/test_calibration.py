"""UPGRADE P1-2 보정: 과거만 사용 · 항등 · 단조 · Venn-Abers 구간."""

import numpy as np
import pytest

from long_bias.calibration import (calibrate, calibration_report, rolling_rank, venn_abers, with_prob)
from long_bias.strategy import evaluate, theta_grid
from tests.test_long_bias import _pset


def _ps(n_years=5, per_year=300, seed=4):
    ps = _pset(n_years=n_years, n_seeds=2, per_year=per_year, seed=seed)
    rng = np.random.default_rng(seed)
    # p̂ 가 결과와 약하게 관련되도록
    ps.prob = np.clip(0.5 + 0.05 * (ps.y - 0.5) + 0.05 * rng.standard_normal(ps.prob.shape), 0.01, 0.99)
    return ps


@pytest.mark.parametrize("method", ["platt", "beta", "isotonic", "venn_abers", "return_map", "rolling_rank"])
def test_future_years_do_not_change_past(method):
    ps = _ps()
    a = calibrate(ps, method, min_obs=300)
    ps2 = _ps()
    cut = ps.year >= 2014
    rng = np.random.default_rng(9)
    ps2.y[cut] = rng.integers(0, 2, cut.sum())
    ps2.ret[cut] = 0.05 * rng.standard_normal(cut.sum())
    ps2.prob[:, cut] = rng.random((2, cut.sum()))
    b = calibrate(ps2, method, min_obs=300)
    np.testing.assert_array_equal(a[:, ~cut], b[:, ~cut])


@pytest.mark.parametrize("method", ["platt", "beta", "isotonic", "venn_abers"])
def test_first_year_identity(method):
    ps = _ps()
    a = calibrate(ps, method, min_obs=300)
    first = ps.year == ps.year[0]
    np.testing.assert_array_equal(a[:, first], ps.prob[:, first])


def test_identity_calibration_keeps_results():
    ps = _ps()
    cal = calibrate(ps, "none")
    e1 = evaluate(ps, theta_grid(), 252).summary
    e2 = evaluate(with_prob(ps, cal), theta_grid(), 252).summary
    assert e1.equals(e2)


def test_isotonic_monotone_and_fallback():
    ps = _ps()
    cal = calibrate(ps, "isotonic", min_obs=300)
    for Y in np.unique(ps.year)[1:]:
        m = ps.year == Y
        o = np.argsort(ps.prob[0, m])
        assert (np.diff(cal[0, m][o]) >= -1e-12).all()
    # 표본이 모자라면 platt 와 같다
    a = calibrate(ps, "isotonic", min_obs=10 ** 6)
    b = calibrate(ps, "platt")
    np.testing.assert_allclose(a, b)


def test_venn_abers_interval():
    rng = np.random.default_rng(0)
    p_tr = rng.random(800)
    y_tr = (rng.random(800) < p_tr).astype(float)
    p0, p1, p = venn_abers(p_tr, y_tr, rng.random(100))
    assert (p0 <= p + 1e-12).all() and (p <= p1 + 1e-12).all()
    ps = _ps()
    p, lo, hi = calibrate(ps, "venn_abers", min_obs=300, return_interval=True)
    assert (lo <= p + 1e-12).all() and (p <= hi + 1e-12).all()


def test_rolling_rank_causal():
    p = np.random.default_rng(1).random(600)
    r = rolling_rank(p, 250)
    np.testing.assert_array_equal(r[:250], p[:250])
    t = 400
    assert r[t] == pytest.approx(((p[t - 250:t] < p[t]).sum() + 0.5 * (p[t - 250:t] == p[t]).sum()) / 250)
    p2 = p.copy()
    p2[t + 1:] = 0
    np.testing.assert_array_equal(rolling_rank(p2, 250)[:t + 1], r[:t + 1])


def test_seedmean_and_lowfreq_fallback():
    ps = _ps()
    assert calibrate(ps, "platt", on="seedmean").shape == (1, len(ps.ret))
    ps.freq = "W"
    np.testing.assert_allclose(calibrate(ps, "isotonic"), calibrate(ps, "platt"))


def test_report():
    ps = _ps()
    cal = calibrate(ps, "platt")
    rep = calibration_report(ps, cal, "platt")
    assert len(rep) == len(np.unique(ps.year)) and {"ece_before", "brier_after"} <= set(rep.columns)
    first = rep.iloc[0]
    assert first["brier_before"] == pytest.approx(first["brier_after"])
