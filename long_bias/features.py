"""특징과 학습 표본.

``paper`` (논문 Sec. 4.2, 식 2–4) — 모든 창은 '기간' 단위(일간 = 거래일, 주간 = 주, 월간 = 월)
    ret     R_t = P_t / P_{t-1} - 1
    ma5     MA_{t,5}  = 최근 5기간 R 평균
    ma20    MA_{t,20} = 최근 20기간 R 평균
    vol10   σ_{t,10}  = 최근 10기간 R 표본표준편차 (ddof = 1)

``ti`` — ``paper`` 4개 + kosdaq_ti 의 10개 기술지표를 입력 창 n 마다(기본 n = 5, 20) 계산해 ``{지표}_{n}`` 으로 붙인다.
    고가 · 저가가 있는 행은 OHLC 원식, 없는 행은 그 행만 종가 전용 식(고가 = 저가 = 종가)을 쓴다.

학습 표본은 '목표 날짜' d 로 색인한다: X_d = 직전 기간 t = d-1 의 특징, ``target_ret`` = R_d, ``y`` = 1[R_d > 0]
(논문 식 5, R = 0 은 하락). 그래서 X 는 d-1 까지의 가격만 쓴다. 논문 특징이 계산되지 않는 앞쪽 행은 버리고,
기술지표의 앞쪽 NaN(긴 창의 warmup)은 LightGBM 의 결측 처리에 맡긴다 — 그래서 ``paper`` 와 ``ti`` 의 표본(행)이 같다.
"""

from __future__ import annotations

import logging
from typing import List, Sequence, Tuple

import pandas as pd

from .indicators import compute_indicators

logger = logging.getLogger(__name__)

PAPER_FEATURES = ("ret", "ma5", "ma20", "vol10")
FEATURE_SETS = ("paper", "ti")


def paper_features(close: pd.Series) -> pd.DataFrame:
    r = close.pct_change()
    return pd.DataFrame({"ret": r, "ma5": r.rolling(5).mean(), "ma20": r.rolling(20).mean(),
                         "vol10": r.rolling(10).std(ddof=1)}, index=close.index)


def ti_features(df: pd.DataFrame, windows: Sequence[int], close_only: bool = False) -> pd.DataFrame:
    """고가 · 저가가 없는 행은 그 행만 고가 = 저가 = 종가로 둔다 (한두 행이 비었다고 전체를 종가 전용으로 바꾸지 않는다).

    고가 · 저가가 하나도 없으면 전체가 종가 전용 식이 된다. ``close_only=True`` 면 모든 행에 종가 전용 식을 쓴다.
    """
    miss = int((~df[["high", "low"]].notna().all(axis=1)).sum())
    if miss and not close_only:
        logger.info("%d / %d rows without high/low → close-only formula on those rows", miss, len(df))
        df = df.assign(high=df["high"].fillna(df["close"]), low=df["low"].fillna(df["close"]))
    return pd.concat([compute_indicators(df, n, close_only=close_only).add_suffix(f"_{n}") for n in windows], axis=1)


def build_features(df: pd.DataFrame, feature_set: str, ti_windows: Sequence[int] = (5, 20)) -> pd.DataFrame:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")
    feats = paper_features(df["close"])
    if feature_set == "ti":
        feats = pd.concat([feats, ti_features(df, ti_windows)], axis=1)
    return feats


def make_dataset(df: pd.DataFrame, feature_set: str, ti_windows: Sequence[int] = (5, 20)
                 ) -> Tuple[pd.DataFrame, List[str]]:
    """행 = 목표 날짜 d. 열 = 특징(d-1 시점) + ``feat_date`` (= d-1) + ``target_ret`` (= R_d) + ``y``.

    시가가 있으면 ``ret_on`` (종가 d-1 → 시가 d), ``ret_id`` (시가 d → 종가 d) 도 붙인다(시가가 없는 행은 NaN)."""
    feats = build_features(df, feature_set, ti_windows)
    cols = list(feats.columns)
    ds = feats.shift(1)
    ds["feat_date"] = pd.Series(df.index, index=df.index).shift(1)
    ds["target_ret"] = df["close"].pct_change()
    ds = ds.dropna(subset=list(PAPER_FEATURES) + ["target_ret"])
    ds["y"] = (ds["target_ret"] > 0).astype(int)
    if "open" in df.columns and df["open"].notna().any():
        # 체결 시나리오(next_open)용 야간 · 장중 수익. 특징에는 넣지 않는다. (1 + R_d) = (1 + ret_on)(1 + ret_id)
        ds["ret_on"] = (df["open"] / df["close"].shift(1) - 1.0).reindex(ds.index)
        ds["ret_id"] = (df["close"] / df["open"] - 1.0).reindex(ds.index)
    return ds, cols
