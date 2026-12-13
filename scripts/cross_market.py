"""해외 시장의 Update 결과(예측 · 신호 · 특징)를 합쳐 KOSPI(^KS11) 일간 예측이 좋아지는지 본다.

시차 규칙 (미래 정보 차단)
    KOSPI 표본은 목표 날짜 d 로 색인되고, 결정은 직전 KOSPI 거래일 t (= feat_date) 15:30 KST 종가에 한다.
    미국 · 유럽 장(미국 상장 ETF 포함)의 날짜 D 세션은 KST 로 D+1 새벽에 끝나고, 닛케이는 KOSPI 와 같은 시각에 끝난다.
    그래서 모든 해외 시장에서 '날짜 D < t' 인 가장 최근 값만 쓴다(``merge_asof(..., allow_exact_matches=False)``).
    해외 예측 p̂_f 는 해외 종가 D_f 에 낸 값이므로 같은 조건(D_f < t)으로 붙인다. D_f = t-1 이면 p̂_f 는 미국 t 일
    세션의 방향 예측이고, 그 세션은 KOSPI 의 다음 수익 R_d (종가 t → 종가 d) 에 반영된다.
    ``lookahead`` 변형만 D ≤ t 를 허용한다(같은 날짜의 미국 종가 = KOSPI 종가 뒤의 정보). 실제로는 쓸 수 없고, 시차를
    잘못 맞추면 성과가 얼마나 부풀려지는지 보이기 위한 대조군이다.

변형 (KOSPI 확률 p̂ 를 무엇으로 쓰는가; 매매는 모두 같은 Update 규칙)
    kr          KOSPI 단독 (기준)
    feat_us     KOSPI 특징 4 + 미국 지수 4개(^GSPC ^IXIC ^NDX ^SOX)의 논문 특징 16 → LightGBM 재학습
    feat_all    KOSPI 특징 4 + 해외 12개 시장 특징 48 → 재학습
    fav         해외 12개 시장 Update 모델 p̂ 의 평균만
    mix         (KOSPI p̂ + 해외 평균 p̂) / 2
    stack       로지스틱 스태킹: y_KR ~ logit(KOSPI p̂) + logit(해외 p̂ 12개). 이전 평가 연도(표본 밖)만으로 학습, 2011 은 kr
    vote        KOSPI Update 신호 AND 해외 Update 신호 과반이 매수 (θ 는 각 시장 자기 과거로 고름)
    kr_shrink   (KOSPI p̂ + 0.5) / 2 — 해외 정보 없이 확률만 0.5 쪽으로 줄인 대조군 (평균 결합의 Brier 개선이 보정 효과인지 확인)
    lookahead   feat_us 와 같지만 같은 날짜 미국 종가를 허용 (대조군, 매매 불가)

평가: 시드별 Update 전략 → 시드 평균. 비용 0 · 종가 체결(논문)과 비용 5bp · 다음 종가 체결. 정확도 · AUC · Brier 와
Sharpe 차이(변형 − kr)는 정상 블록 부트스트랩(평균 블록 20일, 같은 인덱스로 두 경로를 함께 뽑음)으로 95% 구간을 낸다.

    python scripts/cross_market.py --seeds 20 --n-jobs 4 --out results/cross_market
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from long_bias.data import PERIODS_PER_YEAR, load_prices  # noqa: E402
from long_bias.features import PAPER_FEATURES, make_dataset, paper_features  # noqa: E402
from long_bias.predict import PredictionSet, WindowConfig, run_rolling  # noqa: E402
from long_bias.stats import MEAN_BLOCK, stationary_indices  # noqa: E402
from long_bias.strategy import apply_execution, evaluate, theta_grid, year_starts  # noqa: E402

logger = logging.getLogger("cross_market")

KR = "^KS11"
US4 = ["^GSPC", "^IXIC", "^NDX", "^SOX"]
G7 = ["SPY", "EWJ", "EWU", "EWG", "EWQ", "EWC", "EWI"]
FOREIGN = US4 + G7 + ["^N225"]
SCENARIOS = {"0bp/close": (0.0, 0), "5bp/next_close": (5.0, 1)}
MAX_STALE_DAYS = 7


# ---------------------------------------------------------------------------
# 정렬
# ---------------------------------------------------------------------------

def asof(left_dates: pd.DatetimeIndex, right: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """left 의 각 날짜 t 에 대해 right 색인 D < t (strict) 또는 D ≤ t 인 마지막 행. 오래된(> 7일) 값은 NaN."""
    l = pd.DataFrame({"t": pd.DatetimeIndex(left_dates)}).reset_index()
    r = right.copy()
    r["D"] = r.index
    r = r.sort_values("D").reset_index(drop=True)
    m = pd.merge_asof(l.sort_values("t"), r, left_on="t", right_on="D", direction="backward",
                      allow_exact_matches=not strict).sort_values("index")
    stale = (m["t"] - m["D"]).dt.days > MAX_STALE_DAYS
    cols = [c for c in right.columns]
    m.loc[stale | m["D"].isna(), cols] = np.nan
    out = m[cols].reset_index(drop=True)
    out.index = pd.DatetimeIndex(left_dates)
    return out


def add_foreign_features(ds: pd.DataFrame, cols: list, prices: dict, tickers: list, strict: bool = True):
    ds = ds.copy()
    new_cols = list(cols)
    for f in tickers:
        feats = paper_features(prices[f]["close"])
        feats.columns = [f"{f}:{c}" for c in feats.columns]
        a = asof(pd.DatetimeIndex(ds["feat_date"]), feats, strict)
        a.index = ds.index
        ds[a.columns] = a
        new_cols += list(a.columns)
    return ds, new_cols


def align_probs(kr: PredictionSet, ps: PredictionSet, strict: bool = True) -> np.ndarray:
    """해외 예측 (S, T_f) → KOSPI 행 (S, T). 없는 곳은 NaN."""
    right = pd.DataFrame(ps.prob.T, index=ps.feat_dates)
    right = right[~right.index.duplicated(keep="last")]
    return asof(kr.feat_dates, right, strict).to_numpy().T


def update_signal(ps: PredictionSet, theta: np.ndarray, periods: int, cost_bps: float = 0.0, delay: int = 0
                  ) -> np.ndarray:
    """시드별 Update 포지션 (S, T). θ 는 같은 비용 · 체결 조건의 과거 성과로 고른다."""
    ev = evaluate(ps, theta, periods, cost_bps, delay)
    sel = ev.update_theta.to_numpy()
    years = ev.update_theta.columns.to_numpy()
    return ps.prob >= sel[:, np.searchsorted(years, ps.year)]


# ---------------------------------------------------------------------------
# 결합
# ---------------------------------------------------------------------------

def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def stack_probs(kr: PredictionSet, fprobs: np.ndarray) -> np.ndarray:
    """시드별로, 이전 평가 연도의 표본 밖 예측만으로 로지스틱 회귀를 맞춰 다음 해를 예측한다."""
    from sklearn.linear_model import LogisticRegression

    S, T = kr.prob.shape
    out = kr.prob.copy()
    years = np.unique(kr.year)
    for s in range(S):
        f = np.where(np.isfinite(fprobs[s]), fprobs[s], 0.5)            # 해외 값이 없으면 중립
        X = np.column_stack([_logit(kr.prob[s]), _logit(f.T)])
        for y in years[1:]:
            tr = kr.year < y
            te = kr.year == y
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            lr = LogisticRegression(max_iter=1000).fit((X[tr] - mu) / sd, kr.y[tr])
            out[s, te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
    return out


def with_prob(kr: PredictionSet, prob: np.ndarray, name: str) -> PredictionSet:
    return PredictionSet(ticker=name, freq=kr.freq, feature_set=kr.feature_set, dates=kr.dates, year=kr.year,
                         ret=kr.ret, y=kr.y, prob=prob, n_train=kr.n_train, boundary=kr.boundary,
                         feat_dates=kr.feat_dates)


# ---------------------------------------------------------------------------
# 평가
# ---------------------------------------------------------------------------

def update_returns(ps: PredictionSet, theta, periods, cost_bps, delay, pos=None):
    """시드별 Update 포지션 → 시드 평균 일별 수익 경로 (T,), 평균 회전율."""
    if pos is None:
        pos = update_signal(ps, theta, periods, cost_bps, delay)
    r, held, turn = apply_execution(pos, ps.ret, cost_bps, delay)
    return r.mean(0), turn.sum(-1).mean() / len(np.unique(ps.year)), held.mean()


def path_stats(r: np.ndarray, year: np.ndarray, periods: int) -> dict:
    starts = year_starts(year)
    n = np.diff(np.r_[starts, len(r)])
    ys = []
    for s, k in zip(starts, n):
        x = r[s:s + k]
        sd = x.std(ddof=1)
        ys.append(x.mean() / sd * np.sqrt(periods) if sd > 1e-12 else 0.0)
    eq = np.cumprod(1 + r)
    return {"avg_sharpe": float(np.mean(ys)), "sharpe_full": float(r.mean() / r.std(ddof=1) * np.sqrt(periods)),
            "cagr": float(eq[-1] ** (1 / len(starts)) - 1), "mdd": float((eq / np.maximum.accumulate(
                np.maximum(eq, 1)) - 1).min())}


def _auc_rows(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """p, y (B, T) → 행별 AUC (동점 무시: 연속 확률)."""
    order = np.argsort(p, axis=1)
    ranks = np.empty_like(order, dtype=float)
    np.put_along_axis(ranks, order, np.arange(1, p.shape[1] + 1)[None, :].astype(float), axis=1)
    n1 = y.sum(1)
    n0 = y.shape[1] - n1
    return (np.where(y == 1, ranks, 0).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def quality(prob: np.ndarray, y: np.ndarray) -> dict:
    pm = prob.mean(0)
    return {"acc50": float(((prob >= 0.5) == (y == 1)).mean()), "auc": float(_auc_rows(pm[None], y[None])[0]),
            "brier": float(((pm - y) ** 2).mean()), "base_rate": float(y.mean())}


def boot_diffs(a: dict, b: dict, y: np.ndarray, periods: int, n_boot: int, seed: int = 0) -> dict:
    """a, b: {'p': 시드 평균 p̂ (T,), 'acc': 시드 평균 적중 (T,), 'r': {scen: (T,)}} → 차이 a − b 의 95% 구간."""
    T = len(y)
    rng = np.random.default_rng(seed)
    acc_d, auc_d, br_d, au_d = [], [], [], []
    sh_d = {k: [] for k in a["r"]}
    for start in range(0, n_boot, 250):
        nb = min(250, n_boot - start)
        idx = stationary_indices(T, MEAN_BLOCK["D"], nb, rng)
        yy = y[idx]
        acc_d.append(a["acc"][idx].mean(1) - b["acc"][idx].mean(1))
        au_d.append(a["acc_upd"][idx].mean(1) - b["acc_upd"][idx].mean(1))
        auc_d.append(_auc_rows(a["p"][idx], yy) - _auc_rows(b["p"][idx], yy))
        br_d.append(((a["p"][idx] - yy) ** 2).mean(1) - ((b["p"][idx] - yy) ** 2).mean(1))
        for k in sh_d:
            ra, rb = a["r"][k][idx], b["r"][k][idx]
            sa = ra.mean(1) / ra.std(1, ddof=1) * np.sqrt(periods)
            sb = rb.mean(1) / rb.std(1, ddof=1) * np.sqrt(periods)
            sh_d[k].append(sa - sb)
    out = {}
    for name, d in [("acc", acc_d), ("acc_upd", au_d), ("auc", auc_d), ("brier", br_d)] + [(f"sharpe[{k}]", v) for k, v in sh_d.items()]:
        d = np.concatenate(d)
        out[f"{name}_lo"], out[f"{name}_hi"] = np.percentile(d, [2.5, 97.5])
        out[f"{name}_p"] = float((d <= 0).mean())
    return out


def lead_lag(prices: dict, years=(2011, 2025)) -> pd.DataFrame:
    """미국 S&P500 세션 수익과 KOSPI 수익(야간 갭 · 장중 · 종가→종가)의 상관. 정보가 어디에 반영되는지 본다."""
    k = prices[KR]
    us = prices["^GSPC"]["close"].pct_change().to_frame("us")
    df = pd.DataFrame({"R": k["close"].pct_change(), "gap": k["open"] / k["close"].shift(1) - 1,
                       "intra": k["close"] / k["open"] - 1})
    df["R_next"] = df["R"].shift(-1)
    df["intra_next"] = df["intra"].shift(-1)
    df = df[(df.index.year >= years[0]) & (df.index.year <= years[1])]
    # 날짜 d 의 KOSPI 장 시작 전에 끝난 마지막 미국 세션 (D < d)
    df["us_before_open"] = asof(df.index, us, strict=True)["us"].to_numpy()
    rows = []
    for x, yv, desc in [("us_before_open", "gap", "미국 D(<d) → KOSPI d 야간 갭 (시가 전에 이미 앎)"),
                        ("us_before_open", "intra", "미국 D(<d) → KOSPI d 장중 (시가 체결 시 쓸 수 있음)"),
                        ("us_before_open", "R", "미국 D(<d) → KOSPI d 종가→종가 (갭 포함)"),
                        ("us_before_open", "R_next", "미국 D(<d) → KOSPI d+1 종가→종가 (d 종가 결정 시 쓸 수 있는 정보)")]:
        sub = df[[x, yv]].dropna()
        c = sub[x].corr(sub[yv])
        rows.append({"pair": desc, "corr": c, "n": len(sub),
                     "t": c * np.sqrt((len(sub) - 2) / max(1e-12, 1 - c * c))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/cross_market")
    ap.add_argument("--cache-dir", default="out/cross_market/cache")
    ap.add_argument("--data-dir", default="data")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    cfg = WindowConfig(n_seeds=a.seeds)
    periods = PERIODS_PER_YEAR["D"]
    theta = theta_grid()
    end = pd.Timestamp(cfg.test_end, 12, 31)
    prices = {}
    for t in [KR] + FOREIGN:
        _, df = load_prices(t, a.data_dir)
        prices[t] = df[df.index <= end]

    # 1) 학습: KOSPI 단독 · 해외 각 시장 · 특징 확장 3종
    jobs = []
    kr_ds, kr_cols = make_dataset(prices[KR], "paper")
    jobs.append({"ticker": "kr", "freq": "D", "feature_set": "paper", "ds": kr_ds, "cols": kr_cols,
                 "data_start": prices[KR].index[0]})
    for f in FOREIGN:
        ds, cols = make_dataset(prices[f], "paper")
        jobs.append({"ticker": f, "freq": "D", "feature_set": "paper", "ds": ds, "cols": cols,
                     "data_start": prices[f].index[0]})
    for name, tick, strict in [("feat_us", US4, True), ("feat_all", FOREIGN, True), ("lookahead", US4, False)]:
        ds, cols = add_foreign_features(kr_ds, kr_cols, prices, tick, strict)
        jobs.append({"ticker": name, "freq": "D", "feature_set": "paper", "ds": ds, "cols": cols,
                     "data_start": prices[KR].index[0]})
        logger.info("%s: %d features, NaN share %.3f", name, len(cols), float(ds[cols].isna().mean().mean()))
    preds = {p.ticker: p for p in run_rolling(jobs, cfg, n_jobs=a.n_jobs, cache_dir=a.cache_dir)}
    t_fit = time.time() - t0
    kr = preds["kr"]
    for name in ("feat_us", "feat_all", "lookahead"):
        assert (preds[name].dates == kr.dates).all()

    # 2) 해외 예측 · 신호를 KOSPI 행에 정렬
    fprob = np.stack([align_probs(kr, preds[f]) for f in FOREIGN], axis=-1)              # (S, T, F)
    coverage = float(np.isfinite(fprob).mean())
    fav = np.nanmean(np.where(np.isfinite(fprob), fprob, np.nan), axis=-1)
    fav = np.where(np.isfinite(fav), fav, kr.prob)
    vote_pos = {}
    for scen, (c, d) in SCENARIOS.items():
        fsig = np.stack([align_probs(kr, with_prob(preds[f], update_signal(preds[f], theta, periods, c, d)
                                                   .astype(float), f)) for f in FOREIGN], axis=-1)
        share = np.nanmean(fsig, axis=-1)
        vote_pos[scen] = update_signal(kr, theta, periods, c, d) & ~(share < 0.5)   # 해외 정보가 없으면 KOSPI 신호 그대로

    variants = {
        "kr": kr, "feat_us": with_prob(kr, preds["feat_us"].prob, "feat_us"),
        "feat_all": with_prob(kr, preds["feat_all"].prob, "feat_all"),
        "fav": with_prob(kr, fav, "fav"), "mix": with_prob(kr, 0.5 * (kr.prob + fav), "mix"),
        "stack": with_prob(kr, stack_probs(kr, np.transpose(fprob, (0, 2, 1))), "stack"),
        "vote": kr, "kr_shrink": with_prob(kr, 0.5 * (kr.prob + 0.5), "kr_shrink"), "lookahead": with_prob(kr, preds["lookahead"].prob, "lookahead"),
    }

    # 3) 지표
    rows, paths = [], {}
    bh = {k: path_stats(apply_execution(np.ones((1, len(kr.ret))), kr.ret, c, d)[0][0], kr.year, periods)
          for k, (c, d) in SCENARIOS.items()}
    for name, ps in variants.items():
        q = quality(ps.prob, ps.y) if name != "vote" else {"acc50": np.nan, "auc": np.nan, "brier": np.nan,
                                                            "base_rate": float(kr.y.mean())}
        paths[name] = {"p": ps.prob.mean(0), "acc": ((ps.prob >= 0.5) == (ps.y == 1)).mean(0).astype(float), "r": {}}
        for scen, (c, d) in SCENARIOS.items():
            pos = vote_pos[scen] if name == "vote" else update_signal(ps, theta, periods, c, d)
            if scen == "0bp/close":
                q["acc_update"] = float((pos == (kr.y == 1)).mean())
                paths[name]["acc_upd"] = (pos == (kr.y == 1)).mean(0).astype(float)
            r, tpy, fl = update_returns(ps, theta, periods, c, d, pos)
            paths[name]["r"][scen] = r
            st = path_stats(r, kr.year, periods)
            rows.append({"variant": name, "scenario": scen, **q, **st, "trades_per_year": tpy, "frac_long": fl,
                         "bh_avg_sharpe": bh[scen]["avg_sharpe"], "bh_sharpe_full": bh[scen]["sharpe_full"]})
    summary = pd.DataFrame(rows)
    boots = []
    for name in variants:
        if name == "kr":
            continue
        b = boot_diffs(paths[name], paths["kr"], kr.y, periods, a.n_boot)
        b = {k: float(v) for k, v in b.items()}
        if name == "vote":   # vote 는 확률이 없다
            b.update({k: np.nan for k in b if k.split("_")[0] in ("acc", "auc", "brier") and not k.startswith("acc_upd")})
        base = summary[summary.variant == "kr"].set_index("scenario")
        me = summary[summary.variant == name].set_index("scenario")
        boots.append({"variant": name,
                      "d_acc50": me["acc50"].iloc[0] - base["acc50"].iloc[0],
                      "d_auc": me["auc"].iloc[0] - base["auc"].iloc[0],
                      "d_brier": me["brier"].iloc[0] - base["brier"].iloc[0],
                      "d_acc_update": me["acc_update"].iloc[0] - base["acc_update"].iloc[0],
                      **{f"d_sharpe[{s}]": me.loc[s, "sharpe_full"] - base.loc[s, "sharpe_full"] for s in SCENARIOS},
                      **b})
    boots = pd.DataFrame(boots)

    # 해외 시장 자체 예측 품질 (자기 목표)
    own = pd.DataFrame([{"ticker": f, **quality(preds[f].prob, preds[f].y)} for f in FOREIGN])
    # 해외 p̂ 하나하나가 KOSPI 다음 수익을 얼마나 설명하는가 (AUC, 시드 평균)
    cross = []
    for i, f in enumerate(FOREIGN):
        p = np.nanmean(fprob[:, :, i], axis=0)
        ok = np.isfinite(p)
        cross.append({"ticker": f, "auc_on_kospi": float(_auc_rows(p[ok][None], kr.y[ok][None])[0]),
                      "corr_with_kr_prob": float(np.corrcoef(p[ok], kr.prob.mean(0)[ok])[0, 1])})
    cross = pd.DataFrame(cross)
    ll = lead_lag(prices)

    summary.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    boots.to_csv(os.path.join(a.out, "bootstrap.csv"), index=False)
    own.merge(cross, on="ticker").to_csv(os.path.join(a.out, "foreign_quality.csv"), index=False)
    ll.to_csv(os.path.join(a.out, "lead_lag.csv"), index=False)
    pd.DataFrame({"date": kr.dates, **{n: paths[n]["r"]["5bp/next_close"] for n in paths}}).to_csv(
        os.path.join(a.out, "update_returns_5bp_next_close.csv.gz"), index=False)
    with open(os.path.join(a.out, "run_config.json"), "w") as fh:
        json.dump({"kr": KR, "foreign": FOREIGN, "us4": US4, "seeds": a.seeds, "n_boot": a.n_boot,
                   "mean_block": MEAN_BLOCK["D"], "test": f"{cfg.test_start}-{cfg.test_end}", "feature_set": "paper",
                   "scenarios": SCENARIOS, "foreign_prob_coverage": coverage, "fit_seconds": round(t_fit),
                   "total_seconds": round(time.time() - t0)}, fh, indent=2)
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string())
    print(boots.round(4).to_string())
    print(own.merge(cross, on="ticker").round(4).to_string())
    print(ll.round(4).to_string())
    print("coverage", coverage, "time", round(time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
