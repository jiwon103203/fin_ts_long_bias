"""UPGRADE P1-5 평가: DSR · 정상 블록 부트스트랩 · 시행 기록 · 시나리오 실행."""

import json

import numpy as np
import pandas as pd
import pytest

from long_bias.stats import (append_trials, deflated_sharpe, expected_max_sharpe, n_trials, read_trials,
                             stationary_bootstrap_diff, stationary_indices)


def test_dsr_matches_formula():
    rng = np.random.default_rng(0)
    r = 0.0005 + 0.01 * rng.standard_normal(2500)
    d = deflated_sharpe(r, n_trials=50, sr_var=0.0004)
    from scipy.stats import norm, skew, kurtosis
    sr = r.mean() / r.std(ddof=1)
    g = 0.5772156649015329
    sr0 = np.sqrt(0.0004) * ((1 - g) * norm.ppf(1 - 1 / 50) + g * norm.ppf(1 - 1 / (50 * np.e)))
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    dsr = norm.cdf((sr - sr0) * np.sqrt(len(r) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    assert d["sr0"] == pytest.approx(sr0) and d["dsr"] == pytest.approx(dsr, rel=1e-9)


def test_dsr_one_trial_is_psr_and_more_trials_lower():
    rng = np.random.default_rng(1)
    r = 0.0008 + 0.01 * rng.standard_normal(2000)
    one = deflated_sharpe(r, 1, 0.001)
    many = deflated_sharpe(r, 500, 0.001)
    assert one["sr0"] == 0 and many["dsr"] < one["dsr"]
    assert expected_max_sharpe(100, 0.0) == 0


def test_stationary_indices_blocks():
    rng = np.random.default_rng(0)
    idx = stationary_indices(1000, 20, 50, rng)
    assert idx.shape == (50, 1000) and idx.min() >= 0 and idx.max() < 1000
    steps = np.diff(idx, axis=1)
    cont = (steps == 1) | (steps == -999)
    assert 0.9 < cont.mean() < 0.99     # 평균 블록 길이 20 → 이어지는 비율 약 0.95


def test_bootstrap_identical_series_zero_and_shift_detected():
    rng = np.random.default_rng(2)
    a = 0.01 * rng.standard_normal(1500)
    out = stationary_bootstrap_diff(a, a, 20, 200)
    assert out["diff"] == 0 and out["lo"] == 0 and out["hi"] == 0
    b = a + 0.003
    out = stationary_bootstrap_diff(b, a, 20, 400)
    assert out["lo"] > 0 and out["p"] < 0.05


def test_bootstrap_multi_asset_mean_and_nan():
    rng = np.random.default_rng(3)
    a = 0.01 * rng.standard_normal((3, 800)) + 0.001
    b = 0.01 * rng.standard_normal((3, 800))
    a[2, :100] = np.nan
    b[2, :100] = np.nan
    out = stationary_bootstrap_diff(a, b, 20, 300)
    assert out["diff"].shape == (3,) and np.isfinite(out["mean_lo"])
    assert out["mean_diff"] == pytest.approx(out["diff"].mean())


def test_trials_roundtrip_and_count(tmp_path):
    p = str(tmp_path / "trials.jsonl")
    base = {"freq": "D", "feature_set": "paper", "variant": "rr_y", "calib": "none", "decision_on": "seed",
            "delay": 0, "exec": "close", "cost_bps": 5}
    rows = [{**base, "ticker": t, "strategy": s, "n_configs": n, "sharpe_full": 0.5}
            for t in ("A", "B") for s, n in (("Update", 51), ("hedge", 9), ("B&H", 1))]
    append_trials(p, rows)
    append_trials(p, rows)                      # 같은 조합을 다시 써도 한 번만 센다
    tri = read_trials(p)
    assert len(tri) == 6
    assert n_trials(tri, "D", "paper") == 61
    assert n_trials(tri, "W", "paper") == 1


def test_run_with_rules_end_to_end(tmp_path):
    from run_long_bias import main
    from tests.test_long_bias import synthetic_ohlc

    paths = []
    for name, seed in (("SA", 0), ("SB", 5)):
        pth = tmp_path / f"{name}.csv"
        synthetic_ohlc("1995-01-02", "2014-12-31", seed=seed).reset_index().to_csv(pth, index=False)
        paths.append(str(pth))
    out = tmp_path / "out"
    args = ["--tickers", ",".join(paths), "--freqs", "D,M", "--feature-sets", "paper", "--seeds", "2",
            "--n-estimators", "20", "--train-years", "10", "--test-start", "2010", "--test-end", "2014",
            "--out", str(out), "--n-jobs", "1", "-q", "--decision-rules", "plateau,hysteresis,ev_band,ramp,hedge,aci",
            "--scenarios", "0:close,5:next_close,5:next_open", "--n-boot", "100"]
    assert main(args) == 0
    dec = pd.read_csv(out / "decision_summary.csv")
    assert set(dec["scenario"]) == {"0bp/close", "5bp/next_close", "5bp/next_open"}
    assert {"dsr", "bh_lo", "upd_hi", "n_trials"} <= set(dec.columns)
    rules = dec[dec["strategy"].isin(["hysteresis", "hedge"])]
    assert rules["dsr"].between(0, 1).all()
    v = pd.read_csv(out / "p1_verdict.csv")
    assert set(v["strategy"]) >= {"hysteresis", "hedge", "aci", "50%", "B&H"}
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "실행 시나리오별 전략 표" in md and "판정" in md
    assert (out / "theta_path_D_paper.png").exists()
    tri = read_trials(str(out / "trials.jsonl"))
    assert len(tri) == 2 * 2 * 3 * 10     # 자산 × 주기 × 시나리오 × (네 전략 + 규칙 6)
    # 주 결과(summary.csv)는 --cost-bps/--exec 시나리오(0bp/close)의 행과 같다
    s = pd.read_csv(out / "summary.csv")
    d0 = dec[dec["scenario"] == "0bp/close"]
    m = s.merge(d0, on=["freq", "feature_set", "ticker", "strategy"], suffixes=("", "_d"))
    np.testing.assert_allclose(m["avg_sharpe"], m["avg_sharpe_d"])
    json.load(open(out / "rule_info.json", encoding="utf-8"))


def test_trial_variance_ignores_rows_without_performance():
    """시행 수만 더하는 행(성과 NaN)이 있어도 SR0 가 0 으로 무너지지 않는다."""
    from long_bias.scenarios import trial_sharpe_var
    tr = pd.DataFrame({"sharpe_full": [0.2, 0.5, 0.35, np.nan]})
    v = trial_sharpe_var(tr, 252)
    assert np.isfinite(v) and v > 0
    np.testing.assert_allclose(v, np.var(np.array([0.2, 0.5, 0.35]) / np.sqrt(252), ddof=1))
    assert trial_sharpe_var(pd.DataFrame({"sharpe_full": [np.nan]}), 252) == 0.0
