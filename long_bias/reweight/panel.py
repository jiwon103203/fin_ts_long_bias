"""패널 (UPGRADE P3-2): 자산 × 날짜 긴 표.

행 = (자산, 목표 날짜 d). 열
    X_*          특징 (d−1 시점, ``make_dataset`` 의 특징 그대로)
    target_ret   R_d
    z            R_d / σ60, σ60 = feat_date(d−1) 까지 직전 60 기간 R 의 표본표준편차 (미래 정보 없음)
    seg_id       달력 조각 (월 = M, 분기 = Q) 번호. 블록도 같은 달력을 쓰므로 block_id = seg_id
    asset_id, ticker, is_meta_only
특징은 자산별로 표준화하지 않는다. 프록시를 학습할 때 조각 내부에서만 표준화한다.
``meta_only`` 자산은 패널에만 넣고(메타 학습용), 평가와 다운스트림 학습에는 넣지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import pandas as pd

SEG_FREQS = ("M", "Q")


def seg_index(dates, seg_freq: str) -> np.ndarray:
    """날짜 → 달력 조각 정수 (월: 연·12 + 월 − 1, 분기: 연·4 + 분기 − 1)."""
    d = pd.DatetimeIndex(dates)
    if seg_freq == "M":
        return (d.year * 12 + d.month - 1).to_numpy()
    if seg_freq == "Q":
        return (d.year * 4 + (d.month - 1) // 3).to_numpy()
    raise ValueError(f"seg_freq must be one of {SEG_FREQS}, got {seg_freq!r}")


def seg_bounds(seg: int, seg_freq: str):
    """조각 번호 → [시작, 끝) 달력 날짜."""
    if seg_freq == "M":
        y, m = divmod(int(seg), 12)
        start = pd.Timestamp(y, m + 1, 1)
        return start, start + pd.DateOffset(months=1)
    y, q = divmod(int(seg), 4)
    start = pd.Timestamp(y, 3 * q + 1, 1)
    return start, start + pd.DateOffset(months=3)


@dataclass
class Panel:
    df: pd.DataFrame                 # 긴 표 (seg_id 는 0 부터 이어진 번호)
    feature_cols: list
    seg_freq: str
    seg_offset: int                  # seg_id + seg_offset = seg_index 값
    tickers: list

    @property
    def n_segments(self) -> int:
        return int(self.df["seg_id"].max()) + 1

    def seg_of_dates(self, dates) -> np.ndarray:
        return seg_index(dates, self.seg_freq) - self.seg_offset

    def seg_start(self, seg_id: int) -> pd.Timestamp:
        return seg_bounds(seg_id + self.seg_offset, self.seg_freq)[0]

    def seg_end(self, seg_id: int) -> pd.Timestamp:
        """조각의 마지막 날짜 다음 날 (달력 경계)."""
        return seg_bounds(seg_id + self.seg_offset, self.seg_freq)[1]


def build_panel(datasets: Dict[str, pd.DataFrame], feature_cols: Sequence[str], seg_freq: str = "M",
                meta_only: Sequence[str] = (), vol_window: int = 60) -> Panel:
    """``datasets`` = {ticker: make_dataset 결과 ds}. 모든 자산이 같은 특징 열을 가져야 한다."""
    if seg_freq not in SEG_FREQS:
        raise ValueError(f"seg_freq must be one of {SEG_FREQS}")
    parts = []
    tickers = list(datasets)
    for a, (tk, ds) in enumerate(datasets.items()):
        r = ds["target_ret"].astype(float)
        sigma = r.shift(1).rolling(vol_window, min_periods=vol_window).std(ddof=1)   # feat_date 까지
        df = pd.DataFrame({f"X_{c}": ds[c].to_numpy(dtype=float) for c in feature_cols}, index=ds.index)
        df["target_ret"] = r.to_numpy()
        df["z"] = (r / sigma).to_numpy()
        df["asset_id"] = a
        df["ticker"] = tk
        df["is_meta_only"] = tk in set(meta_only)
        df = df[np.isfinite(df["z"])]
        parts.append(df.reset_index(names="date"))
    long = pd.concat(parts, ignore_index=True).sort_values(["date", "asset_id"], kind="stable").reset_index(drop=True)
    seg = seg_index(long["date"], seg_freq)
    off = int(seg.min())
    long["seg_id"] = seg - off
    long["block_id"] = long["seg_id"]
    return Panel(long, list(feature_cols), seg_freq, off, tickers)


def segment_feature_matrix(panel: Panel) -> np.ndarray:
    return panel.df[[f"X_{c}" for c in panel.feature_cols]].to_numpy(dtype=float)
