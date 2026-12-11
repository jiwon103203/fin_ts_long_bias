"""UPGRADE P3-2 · P3-3 · P3-4: 패널 · 프록시 · 성과 행렬 · 메타모델 · DDG-DA 공급자."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from long_bias.features import make_dataset
from long_bias.reweight.meta import (TaskLoss, TimeWeightMeta, apply_meta, fit_dynamic, make_meta_tasks)
from long_bias.reweight.panel import build_panel, seg_index
from long_bias.reweight.proxy import (demean_fill, fit_segment_proxies, perf_matrix, segment_stats,
                                      standardized_design)
from tests.test_long_bias import synthetic_ohlc


def _datasets(n=3, start="1996-01-01", end="2006-12-31"):
    out = {}
    for i in range(n):
        ds, cols = make_dataset(synthetic_ohlc(start, end, seed=10 + i), "paper")
        out[f"A{i}"] = ds
    return out, cols


@pytest.fixture(scope="module")
def panel():
    ds, cols = _datasets()
    return build_panel(ds, cols, "M")


def test_panel_columns_and_sigma(panel):
    df = panel.df
    assert {"z", "target_ret", "seg_id", "block_id", "asset_id", "is_meta_only"} <= set(df.columns)
    assert (df["seg_id"] == df["block_id"]).all() and df["seg_id"].min() == 0
    ds, cols = _datasets(1)
    p1 = build_panel(ds, cols, "M").df
    r = ds["A0"]["target_ret"]
    sig = r.shift(1).rolling(60).std()
    d = p1["date"].iloc[100]
    assert p1["z"].iloc[100] == pytest.approx(r.loc[d] / sig.loc[d])
    assert (seg_index(p1["date"], "Q") >= 0).all()


def test_panel_no_lookahead():
    ds, cols = _datasets(1)
    a = build_panel(ds, cols, "M").df
    ds2 = {k: v.copy() for k, v in ds.items()}
    cut = ds2["A0"].index[1500]
    ds2["A0"].loc[ds2["A0"].index > cut, "target_ret"] *= 3
    b = build_panel(ds2, cols, "M").df
    keep = a["date"] <= cut
    pd.testing.assert_series_equal(a.loc[keep, "z"], b.loc[keep[:len(b)], "z"], check_names=False)


def test_proxy_matches_numpy_ridge_and_segment_isolation(panel):
    prox = fit_segment_proxies(panel, alpha=0.01, device=torch.device("cpu"))
    st = segment_stats(panel)
    df = panel.df
    X = df[[f"X_{c}" for c in panel.feature_cols]].to_numpy()
    j = 40
    m = (df["seg_id"] == j).to_numpy()
    A = standardized_design(X[m], np.full(m.sum(), j), st.mu, st.sd)
    pen = 0.01 * np.eye(A.shape[1])
    pen[0, 0] = 1e-10
    beta = np.linalg.solve(A.T @ A + pen, A.T @ df["z"].to_numpy()[m])
    np.testing.assert_allclose(prox.coef[j], beta, atol=1e-10)
    # 다른 조각을 교란해도 조각 j 계수는 그대로
    p2 = type(panel)(panel.df.copy(), panel.feature_cols, panel.seg_freq, panel.seg_offset, panel.tickers)
    other = (p2.df["seg_id"] != j).to_numpy()
    p2.df.loc[other, "z"] = np.random.default_rng(0).standard_normal(other.sum())
    prox2 = fit_segment_proxies(p2, alpha=0.01, device=torch.device("cpu"))
    np.testing.assert_allclose(prox2.coef[j], prox.coef[j], atol=1e-12)


def test_perf_matches_naive(panel):
    prox = fit_segment_proxies(panel, device=torch.device("cpu"))
    perf = perf_matrix(panel, prox, device=torch.device("cpu"))
    df = panel.df
    X = df[[f"X_{c}" for c in panel.feature_cols]].to_numpy()
    C, b = prox.raw()
    for bb, j in ((10, 30), (55, 3), (70, 70)):
        m = (df["block_id"] == bb).to_numpy()
        pred = X[m] @ C[j] + b[j]
        expect = np.nan if bb == j else np.corrcoef(pred, df["z"].to_numpy()[m])[0, 1]
        if np.isnan(expect):
            assert np.isnan(perf[bb, j])
        else:
            assert perf[bb, j] == pytest.approx(expect, abs=1e-8)
    d = demean_fill(perf)
    assert np.isfinite(d).all()


def test_perf_past_blocks_invariant_to_future(panel):
    prox = fit_segment_proxies(panel, device=torch.device("cpu"))
    perf = perf_matrix(panel, prox, device=torch.device("cpu"))
    b = 60
    p2 = type(panel)(panel.df.copy(), panel.feature_cols, panel.seg_freq, panel.seg_offset, panel.tickers)
    fut = (p2.df["block_id"] >= b).to_numpy()
    p2.df.loc[fut, "z"] = np.random.default_rng(1).standard_normal(fut.sum())
    prox2 = fit_segment_proxies(p2, device=torch.device("cpu"))
    perf2 = perf_matrix(p2, prox2, device=torch.device("cpu"))
    np.testing.assert_allclose(perf2[:b, :b], perf[:b, :b], atol=1e-12, equal_nan=True)


def test_meta_tasks_respect_embargo_and_window(panel):
    prox = fit_segment_proxies(panel, device=torch.device("cpu"))
    perf = perf_matrix(panel, prox, device=torch.device("cpu"))
    tasks = make_meta_tasks(panel, perf, H=6, meta_train_years=2, embargo_days=2)
    assert tasks
    last = panel.df.groupby("block_id")["date"].max()
    for t in tasks:
        assert (last[t.hist_blocks] < t.test_start).all()
        assert (t.train_segs < t.test_seg).all()
        assert all(panel.seg_start(int(j)) >= t.test_start - pd.DateOffset(years=2) for j in t.train_segs)
        assert t.time_perf.shape == (6, len(t.train_segs))


def test_clip_weight_one_gives_unit_weights():
    m = TimeWeightMeta(5, clip_weight=1.0)
    w = m.weights(torch.randn(5, 12, dtype=torch.float64))
    assert torch.allclose(w, torch.ones(12, dtype=torch.float64))
    st = {"w": np.random.default_rng(0).standard_normal(5), "b": 0.3, "k": 8.0}
    q = apply_meta(st, np.random.default_rng(1).standard_normal((5, 9)), clip_weight=2.0)
    assert ((q >= 0.5 - 1e-12) & (q <= 2 + 1e-12)).all()


def test_fit_dynamic_uses_only_past_tasks(panel):
    prox = fit_segment_proxies(panel, device=torch.device("cpu"))
    perf = perf_matrix(panel, prox, device=torch.device("cpu"))
    tasks = make_meta_tasks(panel, perf, H=6, meta_train_years=2)
    fit = fit_dynamic(tasks, [2004, 2006], segment_stats(panel), H=6, n_meta_seeds=2, epochs=2)
    for Y in (2004, 2006):
        assert fit.n_tasks[Y] == sum(t.test_end <= pd.Timestamp(Y, 1, 1) for t in tasks)
    assert fit.n_tasks[2006] > fit.n_tasks[2004]
    # 2004 년 이후 태스크를 바꿔도 2004 년 모델은 그대로
    tasks2 = [t for t in tasks if t.test_end <= pd.Timestamp(2004, 1, 1)]
    fit2 = fit_dynamic(tasks2, [2004], segment_stats(panel), H=6, n_meta_seeds=2, epochs=2)
    np.testing.assert_allclose(fit2.states[2004]["w"], fit.states[2004]["w"])


def test_meta_learns_to_upweight_recent_segments():
    """합성: 계수가 천천히 바뀌어 최근 조각이 테스트와 같은 계수를 갖는다 → 최근 조각 가중치가 커진다."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("1995-01-02", "2008-12-31")
    T = len(dates)
    phase = np.linspace(0, 6 * np.pi, T)
    datasets = {}
    for a in range(4):
        X = rng.standard_normal((T, 2))
        beta = np.c_[np.sin(phase), np.cos(phase)]               # 시간에 따라 도는 계수
        r = 0.01 * ((X * beta).sum(1) * 0.8 + 0.6 * rng.standard_normal(T))
        ds = pd.DataFrame({"f1": X[:, 0], "f2": X[:, 1], "target_ret": r}, index=dates)
        datasets[f"S{a}"] = ds
    pn = build_panel(datasets, ["f1", "f2"], "M")
    prox = fit_segment_proxies(pn, device=torch.device("cpu"))
    perf = perf_matrix(pn, prox, device=torch.device("cpu"))
    tasks = make_meta_tasks(pn, perf, H=6, meta_train_years=3)
    fit = fit_dynamic(tasks, [2008], segment_stats(pn), H=6, loss="ic", n_meta_seeds=2, epochs=15, lr=1e-2)
    st = fit.states[2008]
    t = tasks[-1]
    q = apply_meta(st, t.time_perf)
    recent, old = q[-6:].mean(), q[:6].mean()
    assert recent > old and q.std() > 0.05


def test_fit_dynamic_parallel_same_as_serial(panel):
    prox = fit_segment_proxies(panel, device=torch.device("cpu"))
    perf = perf_matrix(panel, prox, device=torch.device("cpu"))
    tasks = make_meta_tasks(panel, perf, H=6, meta_train_years=2)
    st = segment_stats(panel)
    a = fit_dynamic(tasks, [2005, 2006], st, H=6, n_meta_seeds=2, epochs=2)
    b = fit_dynamic(tasks, [2005, 2006], st, H=6, n_meta_seeds=2, epochs=2, n_jobs=2)
    for Y in (2005, 2006):
        np.testing.assert_allclose(a.states[Y]["w"], b.states[Y]["w"], rtol=1e-10)
        assert a.states[Y]["k"] == pytest.approx(b.states[Y]["k"])
