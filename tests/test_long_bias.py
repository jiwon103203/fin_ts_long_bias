"""특징 식 · 미래 정보 미사용 · 분할 규칙 · 전략 · 업데이트 규칙 · 전체 실행 (네트워크 없이 합성 데이터)."""

import os

import numpy as np
import pandas as pd
import pytest

from long_bias.data import load_csv, load_dataguide, load_prices, mask_untrusted_ohlc, resample
from long_bias.features import PAPER_FEATURES, make_dataset, paper_features, ti_features
from long_bias.predict import PredictionSet, WindowConfig, split_masks, evaluation_years
from long_bias.strategy import (apply_execution, evaluate, select_update_thresholds, theta_grid, year_starts,
                                yearly_stats)


def synthetic_ohlc(start="1995-01-02", end="2014-12-31", seed=0, drift=3e-4, vol=0.012):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    r = drift + vol * rng.standard_normal(len(idx))
    close = 100 * np.exp(np.cumsum(r))
    open_ = close * np.exp(0.002 * rng.standard_normal(len(idx)))
    high = np.maximum(open_, close) * (1 + np.abs(0.004 * rng.standard_normal(len(idx))))
    low = np.minimum(open_, close) * (1 - np.abs(0.004 * rng.standard_normal(len(idx))))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=pd.DatetimeIndex(idx, name="date"))


@pytest.fixture(scope="module")
def prices():
    return synthetic_ohlc()


# ---------------------------------------------------------------------------
# 특징 · 표본
# ---------------------------------------------------------------------------

def test_paper_features_formula(prices):
    f = paper_features(prices["close"])
    r = prices["close"].pct_change().to_numpy()
    i = 100
    assert f["ret"].iloc[i] == pytest.approx(r[i])
    assert f["ma5"].iloc[i] == pytest.approx(r[i - 4:i + 1].mean())
    assert f["ma20"].iloc[i] == pytest.approx(r[i - 19:i + 1].mean())
    assert f["vol10"].iloc[i] == pytest.approx(np.sqrt(((r[i - 9:i + 1] - r[i - 9:i + 1].mean()) ** 2).sum() / 9))


@pytest.mark.parametrize("feature_set", ["paper", "ti"])
def test_dataset_alignment(prices, feature_set):
    ds, cols = make_dataset(prices, feature_set)
    r = prices["close"].pct_change()
    d = ds.index[500]
    t = ds.loc[d, "feat_date"]
    assert prices.index.get_loc(t) == prices.index.get_loc(d) - 1
    assert ds.loc[d, "ret"] == pytest.approx(r.loc[t])          # 특징 = 직전 기간
    assert ds.loc[d, "target_ret"] == pytest.approx(r.loc[d])   # 목표 = 이번 기간
    assert ds.loc[d, "y"] == int(r.loc[d] > 0)
    assert ds[list(PAPER_FEATURES)].notna().all().all()
    if feature_set == "ti":
        assert len(cols) == 4 + 10 * 2 and "rsi_20" in cols


@pytest.mark.parametrize("feature_set", ["paper", "ti"])
def test_no_lookahead(prices, feature_set):
    """d0 이후 가격을 바꿔도 특징 날짜가 d0 이하인 표본의 특징은 그대로다."""
    ds, cols = make_dataset(prices, feature_set)
    d0 = prices.index[3000]
    bumped = prices.copy()
    bumped.loc[bumped.index > d0] *= 1.7
    ds2, _ = make_dataset(bumped, feature_set)
    keep = ds["feat_date"] <= d0
    pd.testing.assert_frame_equal(ds.loc[keep, cols], ds2.loc[keep, cols])


@pytest.mark.parametrize("freq,rule", [("W", "W-SAT"), ("M", "M")])
def test_resample(prices, freq, rule):
    out = resample(prices, freq)
    key = prices.index.to_period(rule)
    g = prices.groupby(key)
    assert (out.index == pd.DatetimeIndex(g.apply(lambda x: x.index[-1]).to_numpy())).all()
    np.testing.assert_allclose(out["close"].to_numpy(), g["close"].last().to_numpy())
    np.testing.assert_allclose(out["high"].to_numpy(), g["high"].max().to_numpy())
    np.testing.assert_allclose(out["open"].to_numpy(), g["open"].first().to_numpy())


def test_weekly_weekday_data_same_as_friday_weeks(prices):
    """월~금만 있는 데이터는 토요일 경계(W-SAT)와 금요일 경계(W-FRI)의 주가 같다."""
    out = resample(prices, "W")
    key = prices.index.to_period("W-FRI")
    g = prices.groupby(key)
    assert len(out) == g.ngroups
    np.testing.assert_allclose(out["close"].to_numpy(), g["close"].last().to_numpy())
    np.testing.assert_allclose(out["open"].to_numpy(), g["open"].first().to_numpy())


def test_weekly_saturday_session_joins_preceding_week():
    """토요일 장(DataGuide 1998 년까지)은 앞선 월~금과 한 주다 (다음 주 월요일과 묶이면 안 된다)."""
    idx = pd.DatetimeIndex(["1998-03-02", "1998-03-03", "1998-03-06", "1998-03-07", "1998-03-09", "1998-03-10"])
    df = pd.DataFrame({"open": [10, 11, 12, 13, 14, 15.0], "high": [11, 12, 13, 14, 15, 16.0],
                       "low": [9, 10, 11, 12, 13, 14.0], "close": [10.5, 11.5, 12.5, 13.5, 14.5, 15.5]}, index=idx)
    out = resample(df, "W")
    assert list(out.index) == [pd.Timestamp("1998-03-07"), pd.Timestamp("1998-03-10")]
    assert out.loc["1998-03-07", "open"] == 10 and out.loc["1998-03-07", "close"] == 13.5
    assert out.loc["1998-03-07", "high"] == 14 and out.loc["1998-03-07", "low"] == 9
    assert out.loc["1998-03-10", "open"] == 14


def _write_dataguide(path, rows):
    """DataGuide 형식: 메타데이터 줄 + ``D A T E | 종가지수 | 시가지수 | 고가지수 | 저가지수`` 머리행."""
    meta = [["Refresh", "Last Update : 2026-12-04 13:21:42", None, None, None], [0, None, None, None, None],
            ["Time Series (Sector)", None, None, None, None], ["Frequency", "D", "Ascending", 0, None],
            ["Period(From)", 19900102, "Korean", 0, None], [None] * 5, ["Code", "IKQ900", "IKQ900", "IKQ900", "IKQ900"],
            ["Name", "코스닥", "코스닥", "코스닥", "코스닥"], ["Unit", "P", "P", "P", "P"], [None] * 5,
            ["D A T E", "종가지수", "시가지수", "고가지수", "저가지수"]]
    pd.DataFrame(meta + rows).to_excel(path, header=False, index=False)


def test_load_dataguide(tmp_path):
    ts = pd.Timestamp
    rows = [[ts("1996-07-01"), 1000, 1000, 1000, 1000],        # 자리채움 (시가 = 고가 = 저가 = 종가)
            [ts("1996-07-02"), 1001.7, 1001.7, 1001.7, 1001.7],
            [ts("1996-07-06"), 1010.0, 1004.0, 1012.0, 1003.0],  # 토요일 장
            [ts("1996-07-08"), 1020.0, 1011.0, 1022.0, 1010.0],  # 정상
            [ts("1996-07-09"), 1015.0, 1021.0, 1021.5, 1014.0],  # 정상
            [ts("1996-07-10"), 1000.0, 1021.0, 1021.5, 1014.0],  # 종가가 저가 밖 (stale)
            [ts("1996-07-11"), 1012.0, 1013.5, 1018.0, 1012.0],  # 시가가 고가 · 저가 안 (정상)
            [ts("1996-07-12"), 1015.0, 1025.0, 1018.0, 1012.0],  # 시가가 고가 밖 (stale)
            [ts("1996-07-13"), np.nan, np.nan, np.nan, np.nan]]  # 마지막 날 종가 없음
    path = tmp_path / "kosdaq_data.xlsx"
    _write_dataguide(path, rows)
    df = load_dataguide(str(path))
    assert list(df.columns) == ["open", "high", "low", "close"]          # 열 순서(종가 먼저)와 무관하게 이름으로 읽는다
    assert len(df) == 8 and df.index[-1] == ts("1996-07-12")             # 종가 없는 행 제거
    assert df.loc["1996-07-06", ["open", "high", "low", "close"]].tolist() == [1004.0, 1012.0, 1003.0, 1010.0]
    bad = ["1996-07-01", "1996-07-02", "1996-07-10", "1996-07-12"]
    assert df.loc[bad, ["open", "high", "low"]].isna().all().all()       # 자리채움 · stale 은 시가 · 고가 · 저가만 비움
    assert df.loc[bad, "close"].notna().all() and df.loc["1996-07-10", "close"] == 1000.0
    ok = ["1996-07-06", "1996-07-08", "1996-07-09", "1996-07-11"]
    assert df.loc[ok, ["open", "high", "low"]].notna().all().all()


def test_load_dataguide_needs_header(tmp_path):
    path = tmp_path / "x.xlsx"
    pd.DataFrame([[1, 2], [3, 4]]).to_excel(path, header=False, index=False)
    with pytest.raises(ValueError, match="D A T E"):
        load_dataguide(str(path))


def test_mask_untrusted_ohlc_keeps_close_and_good_rows():
    df = pd.DataFrame({"open": [10, 10, 11], "high": [10, 12, 12], "low": [10, 9, 10], "close": [10, 11, 11.5]})
    out = mask_untrusted_ohlc(df)
    assert out.iloc[0][["open", "high", "low"]].isna().all()
    assert out.iloc[1:].notna().all().all() and (out["close"] == df["close"]).all()


def test_load_prices_name_equals_path(tmp_path, monkeypatch):
    path = tmp_path / "1b3bfb4f-kospi_data.xlsx"
    _write_dataguide(path, [[pd.Timestamp("1996-07-08"), 1020.0, 1011.0, 1022.0, 1010.0]])
    name, df = load_prices(f"KOSPI={path}", data_dir=str(tmp_path / "d"))
    assert name == "KOSPI" and len(df) == 1
    name, _ = load_prices(str(path), data_dir=str(tmp_path / "d"))
    assert name == "1b3bfb4f-kospi_data"
    # '=' 뒤가 파일이 아니면 티커(GC=F 등)로 본다
    seen = []
    monkeypatch.setattr("long_bias.data.download_yf", lambda spec, **kw: seen.append(spec) or synthetic_ohlc("2020-01-01", "2020-03-01"))
    name, _ = load_prices("GC=F", data_dir=str(tmp_path / "d"))
    assert name == "GC=F" and seen == ["GC=F"]


def test_ti_features_missing_ohlc_rows_fall_back_per_row(prices):
    """고가 · 저가가 일부 행에서 비어도 전체를 종가 전용으로 바꾸지 않는다 — 그 행만 종가 전용 식."""
    p = prices.iloc[:400].copy()
    k = 300
    p.loc[p.index[k:k + 3], ["open", "high", "low"]] = np.nan
    out = ti_features(p, [5])
    full = ti_features(prices.iloc[:400], [5])
    close_only = ti_features(prices.iloc[:400], [5], close_only=True)
    pd.testing.assert_frame_equal(out.iloc[:k], full.iloc[:k])                       # 비기 전은 OHLC 원식 그대로
    assert not np.allclose(out["atr_5"].iloc[100:k], close_only["atr_5"].iloc[100:k])  # 종가 전용 식과는 다르다
    assert not np.allclose(out["atr_5"].iloc[k:k + 3], full["atr_5"].iloc[k:k + 3])  # 빈 행은 종가 전용 식
    # 하나도 없으면 전체가 종가 전용 식
    none = prices.iloc[:400].copy()
    none[["open", "high", "low"]] = np.nan
    pd.testing.assert_frame_equal(ti_features(none, [5]), close_only)


def test_resample_partial_ohlc_is_close_only(prices):
    p = prices.copy()
    p.loc[p.index[:30], ["open", "high", "low"]] = np.nan
    out = resample(p, "W")
    assert out["high"].iloc[:5].isna().all() and out["high"].iloc[10:].notna().all()


def test_csv_adj_close(tmp_path, prices):
    df = prices.iloc[:50].copy()
    df["adj close"] = df["close"] * 0.5
    path = tmp_path / "x.csv"
    df.reset_index().to_csv(path, index=False)
    out = load_csv(str(path))
    np.testing.assert_allclose(out["close"], df["close"] * 0.5)
    np.testing.assert_allclose(out["high"], df["high"] * 0.5)


# ---------------------------------------------------------------------------
# rolling window 분할
# ---------------------------------------------------------------------------

def test_split_masks(prices):
    ds, _ = make_dataset(prices, "paper")
    first_2011 = ds.index[ds.index.year == 2011][0]
    for boundary in ("paper", "full"):
        tr, te = split_masks(ds, 2011, 14, boundary)
        assert not (tr & te).any()
        assert ds.index[tr].max() < pd.Timestamp(2011, 1, 1)
        assert ds.index[tr].year.min() == 1997
        assert (ds.index[te].year == 2011).all()
        assert (first_2011 in ds.index[te]) == (boundary == "full")
    tr, te = split_masks(ds, 2011, 14, "paper")
    assert (pd.DatetimeIndex(ds.loc[tr, "feat_date"]).year >= 1997).all()


def test_test_years(prices):
    ds, _ = make_dataset(prices, "paper")
    cfg = WindowConfig(train_years=14, test_start=2005, test_end=2014)
    assert evaluation_years(ds, pd.Timestamp("2000-10-16"), cfg) == []
    assert evaluation_years(ds, pd.Timestamp("1996-12-11"), cfg) == [2011, 2012, 2013, 2014]
    assert evaluation_years(ds, pd.Timestamp("1995-01-02"), cfg)[0] == 2009


# ---------------------------------------------------------------------------
# 전략 · 성과
# ---------------------------------------------------------------------------

def _pset(n_years=4, n_seeds=3, per_year=50, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2011-01-03", periods=n_years * 260)
    dates = dates[pd.Series(dates.year).groupby(dates.year).cumcount().to_numpy() < per_year]
    T = len(dates)
    ret = 0.0005 + 0.01 * rng.standard_normal(T)
    prob = np.clip(0.5 + 0.1 * rng.standard_normal((n_seeds, T)), 0.01, 0.99)
    return PredictionSet("X", "D", "paper", pd.DatetimeIndex(dates), dates.year.to_numpy(), ret,
                         (ret > 0).astype(int), prob, {}, "full")


def test_theta_grid():
    g = theta_grid()
    assert len(g) == 51 and g[0] == 0 and g[-1] == 0.5 and g[34] == 0.34


def test_yearly_stats_matches_pandas():
    ps = _pset()
    starts = year_starts(ps.year)
    ys = yearly_stats(ps.ret, starts, 252)
    s = pd.Series(ps.ret, index=ps.dates)
    g = s.groupby(s.index.year)
    np.testing.assert_allclose(ys["factor"], g.apply(lambda x: (1 + x).prod()).to_numpy())
    np.testing.assert_allclose(ys["sharpe"], g.apply(lambda x: x.mean() / x.std(ddof=1) * np.sqrt(252)).to_numpy())


def test_execution_delay_and_cost():
    ret = np.array([0.01, -0.02, 0.03, 0.01])
    r, held, turn = apply_execution(np.ones(4), ret, cost_bps=10, delay=0)
    np.testing.assert_allclose(turn, [1, 0, 0, 0])
    np.testing.assert_allclose(r, ret - np.array([1e-3, 0, 0, 0]))
    r, held, _ = apply_execution(np.array([1.0, 0, 1, 1]), ret, delay=1)
    np.testing.assert_allclose(held, [0, 1, 0, 1])
    np.testing.assert_allclose(r, [0, -0.02, 0, 0.01])


def test_evaluate_bh_and_symmetric():
    ps = _pset()
    ev = evaluate(ps, theta_grid(), 252)
    s = ev.summary.set_index("strategy")
    c = ev.curve.set_index("theta")
    bh = yearly_stats(ps.ret, year_starts(ps.year), 252)
    assert s.loc["B&H", "avg_return"] == pytest.approx(bh["factor"].mean())
    assert s.loc["B&H", "avg_sharpe"] == pytest.approx(bh["sharpe"].mean())
    assert c.loc[0.0, "avg_sharpe"] == pytest.approx(s.loc["B&H", "avg_sharpe"])   # θ = 0 → B&H
    assert c.loc[0.5, "avg_sharpe"] == pytest.approx(s.loc["50%", "avg_sharpe"])
    assert s.loc["Best", "avg_sharpe"] == pytest.approx(c["avg_sharpe"].max())
    assert s.loc["B&H", "frac_long"] == 1.0
    # θ 가 모든 확률보다 크면 내내 현금: 수익 0, Sharpe 0
    ev2 = evaluate(ps, np.array([0.995]), 252)
    assert ev2.curve["avg_return"].iloc[0] == pytest.approx(1.0) and ev2.curve["avg_sharpe"].iloc[0] == 0


def test_curve_ret_down_pools_seeds():
    """하락 신호가 없는 시드가 섞여도 예측 하락일 평균 수익률은 신호가 있는 표본만으로 낸다."""
    ps = _pset(n_seeds=2)
    ps.prob[0] = 0.9            # 시드 0: 하락 신호 없음
    ps.prob[1, :10] = 0.1       # 시드 1: 처음 10개만 하락 신호
    ps.prob[1, 10:] = 0.9
    c = evaluate(ps, np.array([0.0, 0.5]), 252).curve.set_index("theta")
    assert np.isnan(c.loc[0.0, "ret_down"])
    assert c.loc[0.5, "ret_down"] == pytest.approx(ps.ret[:10].mean())
    assert c.loc[0.5, "ret_up"] == pytest.approx((ps.ret.sum() + ps.ret[10:].sum()) / (2 * len(ps.ret) - 10))


def test_update_thresholds_use_only_past():
    rng = np.random.default_rng(0)
    S, K, Y = 2, 51, 5
    theta = theta_grid()
    ys = {"sharpe": rng.standard_normal((S, K, Y)), "s1": rng.random((S, K, Y)), "s2": rng.random((S, K, Y)) + 1,
          "n": np.full((S, K, Y), 250.0)}
    sel = select_update_thresholds(ys, theta, 252, first=0.5)
    assert (sel[:, 0] == 0.5).all()
    np.testing.assert_allclose(sel[:, 1], theta[np.argmax(ys["sharpe"][:, :, 0], axis=1)])
    np.testing.assert_allclose(sel[:, 3], theta[np.argmax(ys["sharpe"][:, :, :3].mean(-1), axis=1)])
    # 미래 연도 성과를 바꿔도 그 전 연도의 θ 는 그대로
    ys2 = {k: v.copy() for k, v in ys.items()}
    ys2["sharpe"][:, :, 3:] += 10 * rng.standard_normal((S, K, 2))
    sel2 = select_update_thresholds(ys2, theta, 252)
    np.testing.assert_allclose(sel[:, :4], sel2[:, :4])
    # 최근 1년만
    sel3 = select_update_thresholds(ys, theta, 252, lookback=1)
    np.testing.assert_allclose(sel3[:, 3], theta[np.argmax(ys["sharpe"][:, :, 2], axis=1)])
    # pooled 도 과거만 쓴다
    sel4 = select_update_thresholds(ys, theta, 252, metric="pooled")
    sel5 = select_update_thresholds(ys2, theta, 252, metric="pooled")
    np.testing.assert_allclose(sel4, sel5)  # s1 · s2 는 안 바꿨다


def test_update_tie_picks_lowest_theta():
    theta = theta_grid()
    ys = {"sharpe": np.zeros((1, 51, 3)), "s1": np.zeros((1, 51, 3)), "s2": np.ones((1, 51, 3)),
          "n": np.full((1, 51, 3), 10.0)}
    ys["sharpe"][0, :20, :] = 1.0   # θ 0 ~ 19% 가 같은 최고값
    sel = select_update_thresholds(ys, theta, 252)
    assert sel[0, 1] == 0.0 and sel[0, 2] == 0.0


def test_evaluate_update_matches_selected_theta():
    ps = _pset(n_years=5)
    theta = theta_grid()
    ev = evaluate(ps, theta, 252)
    yr = ev.yearly.pivot(index="year", columns="strategy", values="sharpe")
    years = sorted(set(ps.year))
    # 첫 해는 50% 와 같다
    assert yr.loc[years[0], "Update"] == pytest.approx(yr.loc[years[0], "50%"])
    assert (ev.update_theta[years[0]] == 0.5).all()


# ---------------------------------------------------------------------------
# 전체 실행
# ---------------------------------------------------------------------------

def test_end_to_end(tmp_path, prices):
    from run_long_bias import main

    path = tmp_path / "SYN.csv"
    prices.reset_index().to_csv(path, index=False)
    out = tmp_path / "out"
    rc = main(["--tickers", str(path), "--freqs", "D,W,M", "--seeds", "2", "--n-estimators", "20",
               "--train-years", "10", "--test-start", "2010", "--test-end", "2013", "--out", str(out),
               "--n-jobs", "1", "-q"])
    assert rc == 0
    s = pd.read_csv(out / "summary.csv")
    assert set(s["freq"]) == {"D", "W", "M"} and set(s["feature_set"]) == {"paper", "ti"}
    assert set(s["strategy"]) == {"B&H", "50%", "Update", "Best"}
    assert (s["first_year"] == 2010).all() and (s["last_year"] == 2013).all()
    assert set(s.loc[s["freq"] == "D", "boundary"]) == {"paper"} and set(s.loc[s["freq"] == "M", "boundary"]) == {"full"}
    # B&H 는 특징 묶음과 무관
    bh = s[s["strategy"] == "B&H"].pivot_table(index="freq", columns="feature_set", values="avg_sharpe")
    np.testing.assert_allclose(bh["paper"], bh["ti"])
    for f in ("summary.md", "threshold_curve.csv", "update_thresholds.csv", "yearly.csv", "improvement.csv",
              "predictions.csv.gz", "sharpe_by_threshold_D_paper.png", "equity_M_ti.png", "strategy_sharpe_W.png"):
        assert (out / f).exists(), f
    # 캐시로 다시 돌리면 같은 결과
    rc = main(["--tickers", str(path), "--freqs", "M", "--seeds", "2", "--n-estimators", "20", "--train-years", "10",
               "--test-start", "2010", "--test-end", "2013", "--out", str(out), "--n-jobs", "1", "-q", "--no-plots"])
    s2 = pd.read_csv(out / "summary.csv")
    m1 = s[s["freq"] == "M"].sort_values(["feature_set", "strategy"])["avg_sharpe"].to_numpy()
    m2 = s2.sort_values(["feature_set", "strategy"])["avg_sharpe"].to_numpy()
    np.testing.assert_allclose(m1, m2)
