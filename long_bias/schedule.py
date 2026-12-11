"""재학습 일정과 학습 샘플 가중치 공급자 (UPGRADE P3-1).

재학습 주기 ``retrain_freq``
    Y   매년 1월 1일 (기존 run_rolling 과 같다)
    Q   매 분기 첫날
    M   매월 첫날
기간 p 의 학습 행은 목표 날짜가 [p 시작 − ``train_years`` 년, p 시작) 인 행이다(``boundary="paper"`` 면 특징 날짜도 그
안). 평가 행은 기존 연도 test 마스크(``split_masks``)와 기간 p 의 교집합이라, 기간을 모두 합치면 기존 평가 행과 같다.

가중치 공급자 (``weights_for(asset, train_dates, period_start) → ndarray`` 또는 None)
    Uniform        None (가중치 없음 → LightGBM 에 sample_weight 를 넘기지 않는다)
    GFExp(H)       w = 0.5 ** (나이 / H), 나이 = (period_start − 목표 날짜) 년
    DDGDAProvider  ``long_bias.reweight.ddgda``
가중치는 ``predict.run_rolling`` 이 학습창 안에서 평균 1 로 정규화한다.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

RETRAIN_FREQS = ("Y", "Q", "M")


def period_starts(year: int, retrain_freq: str) -> List[pd.Timestamp]:
    if retrain_freq == "Y":
        return [pd.Timestamp(year, 1, 1)]
    if retrain_freq == "Q":
        return [pd.Timestamp(year, m, 1) for m in (1, 4, 7, 10)]
    if retrain_freq == "M":
        return [pd.Timestamp(year, m, 1) for m in range(1, 13)]
    raise ValueError(f"retrain_freq must be one of {RETRAIN_FREQS}, got {retrain_freq!r}")


def train_mask(ds: pd.DataFrame, period_start: pd.Timestamp, train_years: int, boundary: str) -> np.ndarray:
    """목표 날짜가 [period_start − train_years 년, period_start) 인 행 (paper 면 특징 날짜도 그 안)."""
    lo = period_start - pd.DateOffset(years=train_years)
    d = ds.index
    m = (d >= lo) & (d < period_start)
    if boundary == "paper":
        m &= pd.DatetimeIndex(ds["feat_date"]) >= lo
    elif boundary != "full":
        raise ValueError(f"boundary must be 'paper' or 'full' here, got {boundary!r}")
    return np.asarray(m)


def periods(ds: pd.DataFrame, year: int, retrain_freq: str, test_mask: np.ndarray
            ) -> List[Tuple[pd.Timestamp, np.ndarray]]:
    """평가 연도 ``year`` 의 기간들 [(period_start, 그 기간의 평가 마스크)]. 평가 행이 없는 기간은 뺀다."""
    starts = period_starts(year, retrain_freq)
    ends = starts[1:] + [pd.Timestamp(year + 1, 1, 1)]
    out = []
    for s, e in zip(starts, ends):
        m = test_mask & np.asarray((ds.index >= s) & (ds.index < e))
        if m.any():
            out.append((s, m))
    return out


# ---------------------------------------------------------------------------
# 가중치 공급자
# ---------------------------------------------------------------------------

class Uniform:
    name = "uniform"

    def weights_for(self, asset: str, train_dates: pd.DatetimeIndex, period_start: pd.Timestamp) -> Optional[np.ndarray]:
        return None


class GFExp:
    """지수 망각 (gradual forgetting): 반감기 ``half_life_years`` 년."""

    def __init__(self, half_life_years: float):
        self.half_life = float(half_life_years)
        self.name = f"gfexp:{self.half_life:g}"

    def weights_for(self, asset: str, train_dates: pd.DatetimeIndex, period_start: pd.Timestamp) -> np.ndarray:
        age = (period_start - pd.DatetimeIndex(train_dates)).days.to_numpy(dtype=float) / 365.25
        return 0.5 ** (age / self.half_life)


def parse_reweight(spec: Optional[str]):
    """``none`` → Uniform, ``gfexp:H`` → GFExp(H)."""
    if spec is None or spec in ("", "none", "uniform"):
        return Uniform()
    kind, _, arg = spec.partition(":")
    if kind == "gfexp":
        return GFExp(float(arg or 4))
    raise ValueError(f"--reweight 는 none 또는 gfexp:H (DDG-DA 는 run_reweight.py): {spec!r}")


def normalize_weights(w: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if w is None:
        return None
    w = np.asarray(w, dtype=float)
    m = w.mean()
    if not np.isfinite(m) or m <= 0:
        raise ValueError("sample weights must have a positive finite mean")
    return w / m


def weight_hash(w: Optional[np.ndarray]) -> Optional[str]:
    if w is None:
        return None
    return hashlib.sha1(np.ascontiguousarray(w, dtype=np.float64).tobytes()).hexdigest()
