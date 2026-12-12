"""MetaDA (arXiv 2401.03865) 이식: 과제 추론 모듈 · 증분 적응 · 러너."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from long_bias.features import make_dataset
from long_bias.predict import WindowConfig, evaluation_years, fit_predict, run_rolling, split_masks
from long_bias.reweight.metada import MetaDAConfig, TaskInference, adapt_year, run_metada
from long_bias.schedule import periods
from tests.test_long_bias import synthetic_ohlc

SMALL = dict(lookback=4, epochs=3, patience=2, meta_train_years=5, gru_hidden=8, att_dim=4)


def _jobs(n=2, end="2009-12-31"):
    jobs = []
    for i in range(n):
        px = synthetic_ohlc("1996-01-01", end, seed=20 + i)
        ds, cols = make_dataset(px, "paper")
        jobs.append({"ticker": f"A{i}", "freq": "D", "feature_set": "paper", "ds": ds, "cols": cols,
                     "data_start": px.index[0]})
    return jobs


CFG = WindowConfig(train_years=6, test_start=2008, test_end=2009, n_seeds=2,
                   lgbm={**WindowConfig().lgbm, "n_estimators": 20})


def _months(ds, year, te, latest_months=1, hist=None):
    d = ds.index
    out = []
    for p, te_p in periods(ds, year, "M", te):
        latest = np.asarray((d >= p - pd.DateOffset(months=latest_months)) & (d < p))
        out.append((te_p, latest, hist))
    return out


def test_no_adaptation_equals_base_model():
    """적응 · 지속 갱신 나무 0 개면 연 1회 학습(rr_y) 예측과 같다."""
    job = _jobs(1)[0]
    ds, cols = job["ds"], job["cols"]
    X, y = ds[cols].to_numpy(float), ds["y"].to_numpy(int)
    tr, te = split_masks(ds, 2008, CFG.train_years, "paper")
    ap = {**MetaDAConfig().adapt_params(), "adapt_trees": 0, "ogd_trees": 0}
    got = adapt_year(X, y, tr, _months(ds, 2008, te), CFG.model_params(), ap, CFG.seeds)
    ref = fit_predict(X[tr], y[tr], X[te], CFG.model_params(), CFG.seeds)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


def test_adaptation_uses_only_past_labels():
    """그달 이후(평가 행 포함)의 라벨을 바꿔도 그달 예측은 같다 (적응 · 갱신은 기간 시작 전 행만 쓴다)."""
    job = _jobs(1)[0]
    ds, cols = job["ds"], job["cols"]
    X, y = ds[cols].to_numpy(float), ds["y"].to_numpy(int)
    tr, te = split_masks(ds, 2008, CFG.train_years, "paper")
    ap = MetaDAConfig().adapt_params()
    hist = np.asarray((ds.index >= "2003-05-01") & (ds.index < "2003-06-01"))
    ms = _months(ds, 2008, te, hist=hist)
    a = adapt_year(X, y, tr, ms, CFG.model_params(), ap, CFG.seeds)
    cut = pd.Timestamp("2008-07-01")
    y2 = y.copy()
    y2[np.asarray(ds.index >= cut)] = 1 - y2[np.asarray(ds.index >= cut)]
    b = adapt_year(X, y2, tr, ms, CFG.model_params(), ap, CFG.seeds)
    n_before = int((te & np.asarray(ds.index < cut)).sum())
    np.testing.assert_array_equal(a[:, :n_before], b[:, :n_before])
    assert not np.array_equal(a[:, n_before:], b[:, n_before:])


@pytest.fixture(scope="module")
def selector():
    jobs = _jobs(2)
    cfg = replace(MetaDAConfig(), kappa=100.0, **SMALL)
    return TaskInference(cfg, {j["ticker"]: j["ds"] for j in jobs}, jobs[0]["cols"], [2008, 2009]), jobs


def test_selection_is_past_and_in_memory(selector):
    sel, _ = selector
    for m in range(1, 13):
        P = pd.Timestamp(2009, m, 1)
        h = sel.select(P)
        assert h is not None                                  # κ = 100 → 항상 넣음
        start = sel.panel.seg_start(h)
        latest_start = P - pd.DateOffset(months=1)
        assert start < latest_start                           # 최신 조각보다 앞선 조각
        assert start >= P - pd.DateOffset(years=sel.config.meta_train_years) - pd.DateOffset(months=1)
    t = sel.selection_table()
    assert t["included"].all() and len(t) == 12


def test_selection_no_lookahead():
    """기간 시작 P 이후 행을 바꿔도 P 의 선택 · 그해 모듈은 같다."""
    jobs = _jobs(2)
    cfg = replace(MetaDAConfig(), **SMALL)
    a = TaskInference(cfg, {j["ticker"]: j["ds"] for j in jobs}, jobs[0]["cols"], [2009])
    P = pd.Timestamp(2009, 6, 1)
    ds2 = {}
    for j in jobs:
        d = j["ds"].copy()
        late = d.index >= P
        d.loc[late, j["cols"]] = d.loc[late, j["cols"]] * 5 + 1
        d.loc[late, "target_ret"] = -d.loc[late, "target_ret"]
        ds2[j["ticker"]] = d
    b = TaskInference(cfg, ds2, jobs[0]["cols"], [2009])
    np.testing.assert_allclose(a.models[2009].tau, b.models[2009].tau)
    assert a.select(P) == b.select(P)
    for m in range(1, 7):
        assert a.select(pd.Timestamp(2009, m, 1)) == b.select(pd.Timestamp(2009, m, 1))


def test_selector_cache_roundtrip(tmp_path):
    jobs = _jobs(2)
    cfg = replace(MetaDAConfig(), **SMALL)
    data = {j["ticker"]: j["ds"] for j in jobs}
    a = TaskInference(cfg, data, jobs[0]["cols"], [2009], cache_dir=str(tmp_path))
    b = TaskInference(cfg, data, jobs[0]["cols"], [2009], cache_dir=str(tmp_path))
    np.testing.assert_allclose(a.models[2009].emb, b.models[2009].emb)
    for m in (1, 5, 11):
        P = pd.Timestamp(2009, m, 1)
        assert a.select(P) == b.select(P)


def test_run_metada_rows_match_rr_y(selector, tmp_path):
    sel, jobs = selector
    base = run_rolling(jobs, CFG, 1, None)
    il = run_metada(jobs, CFG, replace(MetaDAConfig(), name="metail_m", use_history=False), None, 1, str(tmp_path))
    da = run_metada(jobs, CFG, sel.config, sel, 1, str(tmp_path))
    for b, x, z in zip(base, il, da):
        assert x.ticker == b.ticker and np.array_equal(x.dates, b.dates) and np.array_equal(z.dates, b.dates)
        np.testing.assert_array_equal(x.ret, b.ret)
        assert x.prob.shape == b.prob.shape == z.prob.shape
        assert not np.allclose(x.prob, z.prob)                # 과거 조각이 예측을 바꾼다
    # 캐시에서 다시 읽어도 같다
    again = run_metada(jobs, CFG, sel.config, sel, 1, str(tmp_path))
    for z, w in zip(da, again):
        np.testing.assert_array_equal(z.prob, w.prob)


def test_run_reweight_metada_end_to_end(tmp_path):
    from run_reweight import main

    paths = []
    for name, seed in (("SA", 0), ("SB", 5)):
        p = tmp_path / f"{name}.csv"
        synthetic_ohlc("1995-01-02", "2013-12-31", seed=seed).reset_index().to_csv(p, index=False)
        paths.append(str(p))
    cfgp = tmp_path / "metada.json"
    json.dump({**SMALL, "meta_train_years": 8}, open(cfgp, "w"))
    out = tmp_path / "out"
    rc = main(["--tickers", ",".join(paths), "--feature-sets", "paper", "--seeds", "2", "--n-estimators", "15",
               "--train-years", "8", "--test-start", "2012", "--test-end", "2013", "--metada-config", str(cfgp),
               "--decision-rules", "plateau", "--scenarios", "5:next_close", "--n-boot", "30",
               "--variants", "rr_y,rr_m,metail_m,metada_m", "--out", str(out), "--n-jobs", "1", "-q",
               "--device", "cpu", "--no-plots"])
    assert rc == 0
    dec = pd.read_csv(out / "decision_summary.csv")
    assert set(dec["variant"]) == {"rr_y", "rr_m", "metail_m", "metada_m"}
    bh = dec[dec["strategy"] == "B&H"].groupby("variant")["sharpe_full"].mean()
    np.testing.assert_allclose(bh.to_numpy(), bh.iloc[0])
    v = pd.read_csv(out / "metada_verdict.csv")
    assert set(v["variant"]) == {"metail_m", "metada_m"}
    assert {"vs_rr_y_lo", "vs_rr_m_lo", "vs_metail_m_diff", "h_rate", "adopt"} <= set(v.columns)
    assert not v[v["strategy"].isin(["B&H"]) | v["strategy"].str.endswith("%")]["adopt"].any()
    # 시행 기록: 새 변형도 trials.jsonl 에 들어가고, DSR 은 모든 변형이 같은 시행 수를 쓴다
    tr = pd.read_json(out / "trials.jsonl", lines=True)
    assert {"metail_m", "metada_m"} <= set(tr["variant"])
    sub = dec[(dec["strategy"] == "plateau")]
    assert sub.groupby("ticker")["n_trials"].nunique().max() == 1
    assert (out / "metada_selection_D_paper.csv").exists() and (out / "metada_meta_D_paper.json").exists()
    assert "MetaDA 판정" in (out / "summary.md").read_text(encoding="utf-8")
    cfg = json.load(open(out / "run_config.json", encoding="utf-8"))
    assert cfg["metada"]["metada_m"]["lookback"] == SMALL["lookback"]
    before = pd.read_csv(out / "metada_verdict.csv")
    assert main(["--out", str(out), "--resummarize", "--n-boot", "30", "-q"]) == 0
    pd.testing.assert_frame_equal(before, pd.read_csv(out / "metada_verdict.csv"))


def test_default_variants_unchanged():
    from run_reweight import VARIANTS, parse_args

    assert parse_args([]).variants == list(VARIANTS)
    assert "metada_m" not in VARIANTS and "metail_m" not in VARIANTS
