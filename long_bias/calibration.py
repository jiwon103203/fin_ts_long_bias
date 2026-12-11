"""확률 보정 (UPGRADE P1-2).

평가 연도 Y 의 보정기는 Y 이전 평가 연도의 표본 밖 (p̂, 결과)로만 학습한다. 첫 평가 연도는 항등 변환이다.
보정은 시드마다 따로 하고(``on="seed"``), ``on="seedmean"`` 이면 시드 평균 p̂ 하나를 보정해 (1, T) 를 돌려준다.

method
    none          항등
    platt         logit(p̂) 하나로 로지스틱 회귀
    beta          (log p̂, −log(1 − p̂)) 로지스틱 회귀 (Kull et al. 2017)
    isotonic      단조 증가 isotonic 회귀 (out_of_bounds = clip). 과거 표본이 ``min_obs`` 미만이면 platt
    venn_abers    IVAP: 과거 표본에 (p̂, 0), (p̂, 1) 을 각각 더한 isotonic 의 p0, p1 → p = p1 / (1 − p0 + p1)
    rolling_rank  p̂_t 를 직전 ``rank_window`` 개 예측 중 백분위로 바꾼다(연도 경계를 넘어 이전 모델 예측도 포함, 인과적).
                  직전 예측이 ``rank_window`` 개 미만인 행은 항등
    return_map    target = R: 기대수익 m(p̂). R 을 p̂ 에 단조 증가 isotonic 회귀 (과거 표본이 ``min_obs`` 미만이면 선형,
                  기울기가 음수면 과거 평균수익 상수)

주간 · 월간은 표본이 적어 platt · beta 만 쓴다(그 밖은 경고 후 platt). return_map 은 대상이 달라 주기와 무관하게 허용한다.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .predict import PredictionSet

logger = logging.getLogger(__name__)

CALIB_METHODS = ("none", "platt", "beta", "isotonic", "venn_abers", "rolling_rank", "return_map")
_LOWFREQ_OK = ("none", "platt", "beta", "return_map")
_EPS = 1e-6


def _logit(p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _logistic_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-8, iters: int = 50):
    """절편이 있는 무벌점 로지스틱 회귀 (IRLS). 특징이 1~2개라 직접 푼다(sklearn 판 차이를 피함)."""
    if len(np.unique(y)) < 2:
        c = float(np.mean(y))
        return lambda Z: np.full(len(Z), c)
    A = np.c_[np.ones(len(X)), X]
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        z = np.clip(A @ w, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-z))
        W = np.clip(mu * (1 - mu), 1e-10, None)
        H = A.T @ (A * W[:, None]) + ridge * np.eye(A.shape[1])
        step = np.linalg.solve(H, A.T @ (y - mu) - ridge * w)
        w = w + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return lambda Z: 1.0 / (1.0 + np.exp(-np.clip(np.c_[np.ones(len(Z)), Z] @ w, -30, 30)))


def _platt(p_tr, y_tr):
    f = _logistic_fit(_logit(p_tr)[:, None], y_tr)
    return lambda p: f(_logit(p)[:, None])


def _beta_feats(p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.c_[np.log(p), -np.log(1 - p)]


def _beta(p_tr, y_tr):
    f = _logistic_fit(_beta_feats(p_tr), y_tr)
    return lambda p: f(_beta_feats(p))


def _isotonic(p_tr, t_tr, y_min=0.0, y_max=1.0):
    from sklearn.isotonic import IsotonicRegression

    m = IsotonicRegression(out_of_bounds="clip", y_min=y_min, y_max=y_max, increasing=True)
    m.fit(p_tr, t_tr)
    return m.predict


def venn_abers(p_tr: np.ndarray, y_tr: np.ndarray, p_te: np.ndarray, decimals: int = 3
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IVAP (Vovk & Petej 2014). 시험 점수를 ``decimals`` 자리로 묶어 고유값마다 isotonic 을 두 번 푼다."""
    from sklearn.isotonic import IsotonicRegression

    q = np.round(p_te, decimals)
    uniq, inv = np.unique(q, return_inverse=True)
    p0 = np.empty(len(uniq))
    p1 = np.empty(len(uniq))
    xs = np.r_[p_tr, 0.0]
    for i, s in enumerate(uniq):
        xs[-1] = s
        for lab, out in ((0.0, p0), (1.0, p1)):
            m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            m.fit(xs, np.r_[y_tr, lab])
            out[i] = m.predict([s])[0]
    p0, p1 = p0[inv], p1[inv]
    p = p1 / (1.0 - p0 + p1)
    return p0, p1, p


def _return_map(p_tr, r_tr, min_obs):
    if len(p_tr) >= min_obs:
        return _isotonic(p_tr, r_tr, y_min=None, y_max=None)
    if len(p_tr) >= 3 and np.std(p_tr) > 0:
        b, a = np.polyfit(p_tr, r_tr, 1)
        if b > 0:
            return lambda p: a + b * np.asarray(p)
    c = float(np.mean(r_tr)) if len(r_tr) else 0.0
    return lambda p: np.full(len(p), c)


def rolling_rank(p: np.ndarray, window: int) -> np.ndarray:
    """p (T,) → 직전 ``window`` 개 중 백분위 (동점은 절반). 직전 값이 ``window`` 개 미만이면 원래 값."""
    T = len(p)
    out = p.astype(float).copy()
    if T <= window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view

    hist = sliding_window_view(p[:-1], window)          # 행 i = p[i : i + window] → 대상 t = i + window
    cur = p[window:][:, None]
    out[window:] = ((hist < cur).sum(1) + 0.5 * (hist == cur).sum(1)) / window
    return out


def resolve_method(method: str, freq: str) -> str:
    if method not in CALIB_METHODS:
        raise ValueError(f"calibration method must be one of {CALIB_METHODS}, got {method!r}")
    if freq in ("W", "M") and method not in _LOWFREQ_OK:
        logger.warning("%s: '%s' 보정은 일간만 씁니다 → platt", freq, method)
        return "platt"
    return method


def calibrate(ps: PredictionSet, method: str, target: str = "y", min_obs: int = 750, rank_window: int = 250,
              on: str = "seed", return_interval: bool = False):
    """보정된 p̂ (S, T) (``on="seedmean"`` 이면 (1, T)). ``return_map`` 은 기대수익 m(p̂) 을 돌려준다.

    ``return_interval`` 이고 venn_abers 면 (p, p0, p1) 을 돌려준다."""
    method = resolve_method(method, ps.freq)
    if on not in ("seed", "seedmean"):
        raise ValueError("on must be 'seed' or 'seedmean'")
    prob = ps.prob.mean(0, keepdims=True) if on == "seedmean" else ps.prob
    if method == "return_map":
        target = "ret"
    tgt = ps.ret if target == "ret" else ps.y.astype(float)
    out = prob.astype(float).copy()
    lo = prob.astype(float).copy()
    hi = prob.astype(float).copy()
    if method == "none":
        return (out, lo, hi) if return_interval else out
    if method == "rolling_rank":
        out = np.stack([rolling_rank(row, rank_window) for row in prob])
        return (out, out, out) if return_interval else out

    years = np.unique(ps.year)
    for k, Y in enumerate(years):
        cur = ps.year == Y
        past = ps.year < Y
        if k == 0:
            if method == "return_map":       # 과거가 없으면 0 (기대수익 모름 → ev_band 는 현금 유지)
                out[:, cur] = 0.0
            continue
        for s in range(prob.shape[0]):
            p_tr, t_tr, p_te = prob[s, past], tgt[past], prob[s, cur]
            if method == "platt":
                out[s, cur] = _platt(p_tr, t_tr)(p_te)
            elif method == "beta":
                out[s, cur] = _beta(p_tr, t_tr)(p_te)
            elif method == "isotonic":
                f = _isotonic(p_tr, t_tr) if len(p_tr) >= min_obs else _platt(p_tr, t_tr)
                out[s, cur] = f(p_te)
            elif method == "venn_abers":
                if len(p_tr) >= min_obs:
                    p0, p1, p = venn_abers(p_tr, t_tr, p_te)
                    out[s, cur], lo[s, cur], hi[s, cur] = p, p0, p1
                else:
                    out[s, cur] = lo[s, cur] = hi[s, cur] = _platt(p_tr, t_tr)(p_te)
            elif method == "return_map":
                out[s, cur] = _return_map(p_tr, t_tr, min_obs)(p_te)
    return (out, lo, hi) if return_interval else out


# ---------------------------------------------------------------------------
# 보정 품질
# ---------------------------------------------------------------------------

def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def _quality(p, y) -> Dict[str, float]:
    pc = np.clip(p, _EPS, 1 - _EPS)
    return {"ece": ece(p, y), "logloss": float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()),
            "brier": float(((p - y) ** 2).mean())}


def calibration_report(ps: PredictionSet, cal: np.ndarray, method: str) -> pd.DataFrame:
    """연도별 ECE · 로그손실 · Brier (보정 전 · 후, 시드 평균). return_map · rolling_rank 는 확률이 아니라 빈 표."""
    if method in ("none", "return_map", "rolling_rank"):
        return pd.DataFrame()
    raw = ps.prob if cal.shape[0] == ps.prob.shape[0] else ps.prob.mean(0, keepdims=True)
    rows = []
    y = ps.y.astype(float)
    for Y in np.unique(ps.year):
        m = ps.year == Y
        before = [_quality(raw[s, m], y[m]) for s in range(raw.shape[0])]
        after = [_quality(cal[s, m], y[m]) for s in range(cal.shape[0])]
        row = {"ticker": ps.ticker, "freq": ps.freq, "feature_set": ps.feature_set, "method": method, "year": int(Y)}
        for k in ("ece", "logloss", "brier"):
            row[f"{k}_before"] = float(np.mean([d[k] for d in before]))
            row[f"{k}_after"] = float(np.mean([d[k] for d in after]))
        rows.append(row)
    return pd.DataFrame(rows)


def with_prob(ps: PredictionSet, prob: np.ndarray) -> PredictionSet:
    """``prob`` 만 바꾼 PredictionSet 복사본."""
    from dataclasses import replace

    return replace(ps, prob=prob)
