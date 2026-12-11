"""UPGRADE P1-3 · P1-4 결정 규칙: 퇴화 동치 · 미래 교란 · 중첩 선택."""

import numpy as np
import pandas as pd
import pytest

from long_bias.decision import (DECISION_RULES, DecisionConfig, aci, ema, ev_band, hedge, hysteresis, ramp,
                                select_params, smooth_axis)
from long_bias.execution import apply_execution
from long_bias.strategy import evaluate, theta_grid, year_starts
from tests.test_long_bias import _pset


def _p(S=3, T=500, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(0.5 + 0.06 * rng.standard_normal((S, T)), 0, 1), 0.01 * rng.standard_normal(T)


def test_hysteresis_band0_is_threshold_rule():
    p, _ = _p()
    for th in (0.45, 0.5):
        np.testing.assert_array_equal(hysteresis(ema(p, 1), th, 0.0), (p >= th).astype(float))


def test_ramp_width0_is_threshold_rule():
    p, _ = _p()
    np.testing.assert_array_equal(ramp(p, 0.47, 0.0), (p >= 0.47).astype(float))
    r = ramp(p, 0.45, 0.1)
    assert ((r >= 0) & (r <= 1)).all() and np.allclose(r, np.clip((p - 0.45) / 0.1, 0, 1))


def test_band_reduces_turnover():
    p, ret = _p(S=1, T=3000)
    turns = []
    for band in (0.0, 0.01, 0.02, 0.03, 0.05):
        _, _, turn = apply_execution(hysteresis(p, 0.48, band), ret)
        turns.append(turn.sum())
    assert all(a >= b for a, b in zip(turns, turns[1:]))


def test_ema_causal_and_identity():
    p, _ = _p()
    assert ema(p, 1) is p
    e = ema(p, 5)
    a = 2 / 6
    manual = np.empty_like(p)
    manual[:, 0] = p[:, 0]
    for t in range(1, p.shape[1]):
        manual[:, t] = a * p[:, t] + (1 - a) * manual[:, t - 1]
    np.testing.assert_allclose(e, manual)


def test_ev_band_rule():
    m = np.array([0.0, 2e-4, 0.5e-4, -0.5e-4, -2e-4, 2e-4])
    pos = ev_band(m, cost_bps=1.0, rf=0.0, kappa=1.0)           # c = 1e-4
    np.testing.assert_array_equal(pos, [0, 1, 1, 1, 0, 1])


def test_hedge_single_expert_equals_expert():
    p, ret = _p()
    pos, th, w = hedge(p, ret, np.array([0.48]), 30.0, 0.996)
    np.testing.assert_array_equal(pos[:, 0], (p >= 0.48).astype(float))
    assert np.allclose(w, 1.0)


def test_hedge_eta0_is_uniform_mix():
    p, ret = _p()
    grid = theta_grid()
    pos, _, _ = hedge(p, ret, grid, 0.0, 0.99)
    np.testing.assert_allclose(pos[:, 0], (p[:, None, :] >= grid[None, :, None]).mean(1))


def test_aci_gamma0_is_fixed_theta():
    p, _ = _p()
    th0 = np.full(p.shape, 0.47)
    pos, path = aci(p, th0, 0.9, 0.0)
    np.testing.assert_array_equal(pos, (p >= 0.47).astype(float))
    assert (path == 0.47).all()


def test_aci_tracks_long_ratio():
    p, _ = _p(S=1, T=20000)
    pos, path = aci(p, np.full(p.shape, 0.5), 0.85, 0.005)
    assert abs(pos[0, 5000:].mean() - 0.85) < 0.02
    assert (path >= 0).all() and (path <= 0.5).all()


@pytest.mark.parametrize("rule", ["hysteresis", "ev_band", "ramp", "ema", "hedge", "aci"])
def test_future_perturbation_primitives(rule):
    p, ret = _p(T=400)
    t = 200
    rng = np.random.default_rng(5)
    p2, ret2 = p.copy(), ret.copy()
    p2[:, t + 1:] = rng.random((p.shape[0], 400 - t - 1))
    ret2[t:] = 0.05 * rng.standard_normal(400 - t)               # R_t 부터 바꿔도 t 의 결정은 그대로
    f = {"hysteresis": lambda q, r: hysteresis(q, 0.48, 0.02),
         "ev_band": lambda q, r: ev_band(q - 0.5, 5, 0.0, 1.0),
         "ramp": lambda q, r: ramp(q, 0.45, 0.05),
         "ema": lambda q, r: ema(q, 5),
         "hedge": lambda q, r: hedge(q, r, theta_grid(), [10, 100], [0.99, 0.999], cost_bps=5)[0],
         "aci": lambda q, r: aci(q, np.full(q.shape, 0.48), 0.9, 0.01)[0]}[rule]
    np.testing.assert_array_equal(f(p, ret)[..., :t + 1], f(p2, ret2)[..., :t + 1])


def test_smooth_axis_edges():
    x = np.arange(6, dtype=float)[None, :]
    np.testing.assert_allclose(smooth_axis(x, 2, axis=1), [[1, 1.5, 2, 3, 3.5, 4]])
    np.testing.assert_array_equal(smooth_axis(x, 0, axis=1), x)


def test_select_params_past_only_and_ties():
    rng = np.random.default_rng(0)
    sc = rng.standard_normal((2, 10, 5))
    sel = select_params(sc, 3)
    assert (sel[:, 0] == 3).all()
    np.testing.assert_array_equal(sel[:, 2], np.argmax(sc[:, :, :2].mean(-1), axis=1))
    sc2 = sc.copy()
    sc2[:, :, 3:] = 99 * rng.standard_normal((2, 10, 2))
    np.testing.assert_array_equal(select_params(sc2, 3)[:, :4], sel[:, :4])
    tie = np.zeros((1, 10, 3))
    assert (select_params(tie, 5)[:, 1:] == 0).all()


# ---------------------------------------------------------------------------
# evaluate 통합
# ---------------------------------------------------------------------------

def _ps():
    ps = _pset(n_years=5, n_seeds=2, per_year=120, seed=3)
    rng = np.random.default_rng(3)
    ps.prob = np.clip(0.5 + 0.03 * (ps.y - 0.5) + 0.05 * rng.standard_normal(ps.prob.shape), 0.01, 0.99)
    return ps


def test_evaluate_default_rows_unchanged_with_rules():
    ps = _ps()
    base = evaluate(ps, theta_grid(), 252, cost_bps=5, delay=1)
    ev = evaluate(ps, theta_grid(), 252, cost_bps=5, delay=1, strategies=list(DECISION_RULES))
    cols = list(base.summary.columns)
    pd.testing.assert_frame_equal(ev.summary[cols].iloc[:4].reset_index(drop=True), base.summary)
    assert list(ev.summary["strategy"]) == ["50%", "B&H", "Update", "Best", *DECISION_RULES]
    assert {"theta_sd", "n_configs"} <= set(ev.summary.columns)
    assert ev.returns.shape == (len(ps.ret), 3 + len(DECISION_RULES))
    s = ev.summary.set_index("strategy")
    assert s.loc["hysteresis", "n_configs"] == 51 * 4 * 3 and s.loc["hedge", "n_configs"] == 9
    assert s.loc["aci", "n_configs"] == 15 and s.loc["Update", "n_configs"] == 51


def test_plateau_w0_equals_update():
    ps = _ps()
    cfg = DecisionConfig(rules=("plateau",), plateau_w=0)
    ev = evaluate(ps, theta_grid(), 252, cost_bps=5, strategies=["plateau"], decision=cfg)
    np.testing.assert_allclose(ev.returns["plateau"], ev.returns["Update"])


@pytest.mark.parametrize("rule", DECISION_RULES)
def test_rules_future_perturbation_end_to_end(rule):
    ps = _ps()
    ev1 = evaluate(ps, theta_grid(), 252, cost_bps=5, delay=1, strategies=[rule])
    ps2 = _ps()
    last = ps2.year == ps2.year.max()
    rng = np.random.default_rng(11)
    ps2.ret[last] = 0.05 * rng.standard_normal(last.sum())
    ps2.y[last] = (ps2.ret[last] > 0).astype(int)
    ps2.prob[:, last] = rng.random((2, last.sum()))
    ev2 = evaluate(ps2, theta_grid(), 252, cost_bps=5, delay=1, strategies=[rule])
    np.testing.assert_array_equal(ev1.returns[rule].to_numpy()[~last], ev2.returns[rule].to_numpy()[~last])


@pytest.mark.parametrize("calib,on", [("platt", "seed"), ("isotonic", "seedmean"), ("rolling_rank", "seed")])
def test_rules_with_calibration(calib, on):
    ps = _ps()
    cfg = DecisionConfig(rules=("hysteresis", "aci"), calib=calib, decision_on=on)
    ev = evaluate(ps, theta_grid(), 252, cost_bps=5, strategies=["hysteresis", "aci"], decision=cfg)
    assert np.isfinite(ev.summary.set_index("strategy").loc[["hysteresis", "aci"], "avg_sharpe"]).all()


def test_fixed_mode():
    ps = _ps()
    cfg = DecisionConfig(rules=DECISION_RULES, nested=False)
    ev = evaluate(ps, theta_grid(), 252, cost_bps=5, strategies=list(DECISION_RULES), decision=cfg)
    s = ev.summary.set_index("strategy")
    assert s.loc["hedge", "n_configs"] == 1 and s.loc["aci", "n_configs"] == 1
