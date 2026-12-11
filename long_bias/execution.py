"""실행 계층 (UPGRADE P1-1): 연속 비중 · 무위험금리 · 체결 시점.

포지션 ``pos`` (..., T) 의 t 번째 값은 목표 날짜 d_t 의 수익률 R_t (종가 d_{t-1} → 종가 d_t) 를 받을 비중이고, d_{t-1} 종가에
p̂_t 로 정한다. 비중은 [0, 1] 실수다(기존 0/1 신호도 그대로 받는다). 평가 시작 전에는 현금(비중 0)이다.

체결 (``exec_mode``)
    close        d_{t-1} 종가에 체결 (논문 기본). ``delay`` = k 면 k 기간 늦게 잡힌다.
    next_close   다음 종가에 체결 = ``delay`` 를 최소 1 로 둔다(기존 ``--delay 1`` 과 같다).
    next_open    d_{t-1} 종가에 정하고 d_t 시가에 체결한다. 이전 비중은 야간 수익 ``ret_on`` (종가 d_{t-1} → 시가 d_t),
                 새 비중은 장중 수익 ``ret_id`` (시가 d_t → 종가 d_t) 를 받는다:
                     1 + r_t = (1 + w_{t-1} · on_t + (1 − w_{t-1}) · rf_t) · (1 + w_t · id_t)
                 시가가 없는 행(``ret_on`` 이 NaN)은 그날 종가에 체결한 것으로 보고(next_close) 그날은 이전 비중만 받는다.

수익 = held · R + (1 − held) · rf − cost · |Δheld|. ``rf`` 가 None 이면 rf = 0 이고, 계산은 기존 ``apply_execution`` 과
비트 단위로 같다.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EXEC_MODES = ("close", "next_close", "next_open")
KR_SUFFIXES = (".KS", ".KQ")
KR_NAMES = ("^KS11", "^KQ11", "KOSPI", "KOSDAQ")


def effective_delay(delay: int, exec_mode: str) -> int:
    if exec_mode not in EXEC_MODES:
        raise ValueError(f"exec_mode must be one of {EXEC_MODES}, got {exec_mode!r}")
    return max(int(delay), 1) if exec_mode == "next_close" else int(delay)


def _shift(held: np.ndarray, delay: int) -> np.ndarray:
    if delay <= 0:
        return held
    shifted = np.zeros_like(held)
    shifted[..., delay:] = held[..., :-delay]
    return shifted


def apply_execution(pos: np.ndarray, ret: np.ndarray, cost_bps: float = 0.0, delay: int = 0,
                    rf: Optional[np.ndarray] = None, exec_mode: str = "close", ret_on: Optional[np.ndarray] = None,
                    ret_id: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """신호 ``pos`` (..., T) → (전략 수익률, 실제 보유 비중, 회전율)."""
    held = _shift(np.asarray(pos).astype(float), effective_delay(delay, exec_mode))
    turnover = np.abs(np.diff(held, axis=-1, prepend=0.0))
    cost = cost_bps * 1e-4 * turnover
    if exec_mode != "next_open":
        if rf is None:
            return held * ret - cost, held, turnover
        return held * ret + (1.0 - held) * rf - cost, held, turnover

    if ret_on is None or ret_id is None:
        raise ValueError("exec_mode='next_open' needs ret_on and ret_id")
    rf_ = np.zeros_like(ret, dtype=float) if rf is None else rf
    prev = np.concatenate([np.zeros(held.shape[:-1] + (1,)), held[..., :-1]], axis=-1)
    has_open = np.isfinite(ret_on) & np.isfinite(ret_id)
    on = np.where(has_open, ret_on, 0.0)
    idr = np.where(has_open, ret_id, 0.0)
    r_open = (1.0 + prev * on + (1.0 - prev) * rf_) * (1.0 + held * idr) - 1.0
    r_close = prev * ret + (1.0 - prev) * rf_       # 시가가 없는 날: 그날 종가 체결 → 이전 비중만
    r = np.where(has_open, r_open, r_close) - cost
    # 보유 비중: 시가 체결일은 장중 비중, 시가가 없는 날은 이전 비중
    eff = np.where(has_open, held, prev)
    return r, eff, turnover


def count_open_fallback(ret_on: Optional[np.ndarray], ret_id: Optional[np.ndarray]) -> int:
    if ret_on is None or ret_id is None:
        return 0
    return int((~(np.isfinite(ret_on) & np.isfinite(ret_id))).sum())


# ---------------------------------------------------------------------------
# 무위험금리
# ---------------------------------------------------------------------------

def rf_region(ticker: str, overrides: Optional[Dict[str, str]] = None) -> str:
    if overrides and ticker in overrides:
        return overrides[ticker]
    t = ticker.upper()
    if ticker in KR_NAMES or t in KR_NAMES or t.endswith(KR_SUFFIXES):
        return "kr"
    return "us"


def parse_rf_spec(spec: Optional[str]) -> Dict[str, str]:
    """``none`` → {}, ``"us=path,kr=path"`` → {us: path, kr: path}."""
    if spec is None or spec.strip().lower() in ("", "none"):
        return {}
    out = {}
    for part in spec.split(","):
        k, _, v = part.partition("=")
        if not v:
            raise ValueError(f"--rf 형식은 us=path,kr=path: {spec!r}")
        out[k.strip()] = v.strip()
    return out


def parse_rf_map(spec: Optional[str]) -> Dict[str, str]:
    """``"EWJ=us,KOSPI=kr"`` → {EWJ: us, KOSPI: kr}."""
    if not spec:
        return {}
    return {k.strip(): v.strip() for k, _, v in (p.partition("=") for p in spec.split(",")) if v}


def load_rf_csv(path: str) -> pd.Series:
    """``date, rate_pct`` (연율 %) csv → 날짜 색인 Series (rate_pct). 값이 없는 행('.')은 버린다."""
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    dcol = "date" if "date" in raw.columns else raw.columns[0]
    vcol = "rate_pct" if "rate_pct" in raw.columns else [c for c in raw.columns if c != dcol][0]
    s = pd.Series(pd.to_numeric(raw[vcol], errors="coerce").to_numpy(), index=pd.to_datetime(raw[dcol]))
    return s.dropna().sort_index()


def period_rf(rate_pct: pd.Series, feat_dates, target_dates) -> np.ndarray:
    """기간 feat_date(t) → target_date(t+1) 의 무위험 수익 = t 시점 금리(ffill) / 100 × 달력일수 / 365."""
    feat = pd.DatetimeIndex(feat_dates)
    target = pd.DatetimeIndex(target_dates)
    rate = rate_pct.reindex(rate_pct.index.union(feat)).ffill().reindex(feat).to_numpy(dtype=float)
    days = (target - feat).days.to_numpy(dtype=float)
    out = np.nan_to_num(rate, nan=0.0) / 100.0 * days / 365.0
    return out


def attach_rf(preds, spec: Optional[str], rf_map: Optional[str] = None) -> None:
    """``PredictionSet`` 목록에 ``rf`` (기간 수익)를 붙인다. ``spec`` 이 none 이면 아무것도 하지 않는다."""
    paths = parse_rf_spec(spec)
    if not paths:
        return
    overrides = parse_rf_map(rf_map)
    series = {k: load_rf_csv(p) for k, p in paths.items() if os.path.exists(p)}
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"무위험금리 파일이 없습니다: {[paths[k] for k in missing]}")
    for ps in preds:
        region = rf_region(ps.ticker, overrides)
        if region not in series:
            raise ValueError(f"{ps.ticker}: '{region}' 무위험금리가 --rf 에 없습니다")
        ps.rf = period_rf(series[region], ps.feat_dates, ps.dates)
