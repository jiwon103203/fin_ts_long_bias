"""평가 통계 (UPGRADE P1-5): Deflated Sharpe, 정상 블록 부트스트랩, 시행 기록.

deflated_sharpe (Bailey & López de Prado, 2014)
    기간 단위 Sharpe SR, 관측 수 T, 왜도 γ3, 첨도 γ4 (정규 = 3), 시행 수 N, 시행 간 기간 Sharpe 분산 V 로
        SR0 = √V · [(1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))],  γ = 0.5772 (오일러-마스케로니)
        DSR = Φ((SR − SR0)·√(T − 1) / √(1 − γ3·SR + (γ4 − 1)/4 · SR²))
    N = 1 이면 SR0 = 0 (= Probabilistic Sharpe Ratio).

stationary_bootstrap_diff (Politis & Romano, 1994)
    평균 블록 길이 L 의 정상 블록 부트스트랩으로 Sharpe(a) − Sharpe(b) 의 95% 구간과 단측 p (= P*(차이 ≤ 0)) 를 낸다.
    여러 자산 (A, T) 를 함께 주면 같은 블록 인덱스로 재표본해 자산 간 상관을 보존하고, 자산 평균 차이도 낸다.
    날짜를 합집합으로 맞춘 표에서 자산마다 없는 날은 NaN 으로 두면 그 자산의 Sharpe 는 있는 값만으로 낸다.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

EULER_GAMMA = 0.5772156649015329
MEAN_BLOCK = {"D": 20, "W": 8, "M": 3}


def _norm_ppf(q: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(q))


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def expected_max_sharpe(n_trials: int, sr_var: float) -> float:
    """시행 N 개 중 최대 Sharpe 의 기대값 SR0 (기간 단위)."""
    if n_trials <= 1 or not np.isfinite(sr_var) or sr_var <= 0:
        return 0.0
    g = EULER_GAMMA
    return math.sqrt(sr_var) * ((1 - g) * _norm_ppf(1 - 1.0 / n_trials) + g * _norm_ppf(1 - 1.0 / (n_trials * math.e)))


def deflated_sharpe(r: np.ndarray, n_trials: int, sr_var: float) -> Dict[str, float]:
    """``r`` (T,) 기간 (초과)수익. 돌려주는 값: sr (기간 단위), sr0, dsr, skew, kurt, T."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 3 or r.std(ddof=1) == 0:
        return {"sr": 0.0, "sr0": np.nan, "dsr": np.nan, "skew": np.nan, "kurt": np.nan, "T": T}
    sd = r.std(ddof=1)
    sr = r.mean() / sd
    z = (r - r.mean()) / r.std(ddof=0)
    skew = float((z ** 3).mean())
    kurt = float((z ** 4).mean())
    sr0 = expected_max_sharpe(int(n_trials), sr_var)
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    dsr = _norm_cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(den)) if den > 0 else np.nan
    return {"sr": float(sr), "sr0": float(sr0), "dsr": float(dsr), "skew": skew, "kurt": kurt, "T": T}


def stationary_indices(T: int, mean_block: float, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """정상 블록 부트스트랩 인덱스 (n_boot, T). 매 칸 1/L 확률로 새 블록을 시작하고, 끝을 넘으면 처음으로 돈다."""
    p = 1.0 / max(mean_block, 1.0)
    new = rng.random((n_boot, T)) < p
    new[:, 0] = True
    starts = rng.integers(0, T, size=(n_boot, T))
    # 블록 시작 위치와 그 뒤 경과 칸 수
    pos = np.arange(T)[None, :].repeat(n_boot, 0)
    last_new = np.where(new, pos, 0)
    last_new = np.maximum.accumulate(last_new, axis=1)
    offset = pos - last_new
    start_at = np.take_along_axis(starts, last_new, axis=1)
    return (start_at + offset) % T


def _sharpe_cols(x: np.ndarray, periods: int) -> np.ndarray:
    """x (..., T) NaN 무시 → 연율화 Sharpe (...)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(x, axis=-1)
            sd = np.nanstd(x, axis=-1, ddof=1)
            out = m / sd * np.sqrt(periods)
    return np.where(np.isfinite(out), out, 0.0)


def stationary_bootstrap_diff(r_a: np.ndarray, r_b: np.ndarray, mean_block: float, n_boot: int = 2000,
                              seed: int = 0, periods: int = 252, chunk: int = 250) -> Dict:
    """Sharpe(a) − Sharpe(b) 의 정상 블록 부트스트랩.

    ``r_a``, ``r_b``: (T,) 또는 (A, T), 같은 날짜 축. 돌려주는 값 (자산 하나면 스칼라, 여러 개면 자산별 배열 + mean_*):
    diff, lo, hi (95%), p (단측, P*(차이 ≤ 0))."""
    a = np.atleast_2d(np.asarray(r_a, dtype=float))
    b = np.atleast_2d(np.asarray(r_b, dtype=float))
    A, T = a.shape
    rng = np.random.default_rng(seed)
    point = _sharpe_cols(a, periods) - _sharpe_cols(b, periods)
    boots = []
    for start in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - start)
        idx = stationary_indices(T, mean_block, nb, rng)                     # (nb, T) 모든 자산 공통
        da = _sharpe_cols(a[:, idx], periods)                                # (A, nb)
        db = _sharpe_cols(b[:, idx], periods)
        boots.append(da - db)
    d = np.concatenate(boots, axis=1)                                        # (A, n_boot)
    lo, hi = np.percentile(d, [2.5, 97.5], axis=1)
    p = (d <= 0).mean(axis=1)
    out = {"diff": point, "lo": lo, "hi": hi, "p": p}
    if A == 1:
        out = {k: float(v[0]) for k, v in out.items()}
    else:
        md = d.mean(axis=0)
        out.update({"mean_diff": float(point.mean()), "mean_lo": float(np.percentile(md, 2.5)),
                    "mean_hi": float(np.percentile(md, 97.5)), "mean_p": float((md <= 0).mean())})
    out["n_boot"] = n_boot
    out["mean_block"] = mean_block
    return out


# ---------------------------------------------------------------------------
# 시행 기록
# ---------------------------------------------------------------------------

TRIAL_KEYS = ("ticker", "freq", "feature_set", "variant", "strategy", "calib", "decision_on", "cost_bps", "delay",
              "exec")


def append_trials(path: str, rows: Iterable[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")


def read_trials(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(rows)
    keys = [k for k in TRIAL_KEYS if k in df.columns]
    return df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)


def n_trials(trials: pd.DataFrame, freq: str, feature_set: str) -> int:
    """같은 주기 · 특징 묶음의 고유 설정 수 = Σ n_configs (자산 하나 기준; 같은 설정을 모든 자산에 쓰므로)."""
    if trials.empty:
        return 1
    sub = trials[(trials["freq"] == freq) & (trials["feature_set"] == feature_set)]
    if sub.empty:
        return 1
    keys = [k for k in TRIAL_KEYS if k in sub.columns and k != "ticker"]
    uniq = sub.drop_duplicates(subset=keys)
    return int(max(1, uniq["n_configs"].fillna(1).sum()))
