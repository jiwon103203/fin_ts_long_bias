"""대조군 (UPGRADE P3-4): GF-Exp 반감기 중첩 선택.

``gfexp_m`` 은 반감기 H ∈ {2, 4, 7} 년의 월간 재학습 예측을 모두 만든 뒤, 평가 연도 Y 마다 Y 이전 평가 연도에서 같은 실행
설정의 Update 전략 연도별 Sharpe 평균이 가장 높은 H 의 예측을 쓴다(첫해는 ``first``). 자산 · 특징 묶음마다 따로 고른다.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..predict import PredictionSet
from ..strategy import evaluate


def select_half_life(sets: Dict[float, PredictionSet], theta: np.ndarray, periods: int, cost_bps: float = 5.0,
                     delay: int = 0, exec_mode: str = "next_close", first: float = 4.0, lookback: int = 0
                     ) -> Tuple[PredictionSet, pd.DataFrame]:
    hs = list(sets)
    base = sets[hs[0]]
    for h in hs[1:]:
        if not np.array_equal(sets[h].dates, base.dates):
            raise ValueError("반감기별 예측의 평가 행이 다릅니다")
    years = np.unique(base.year)
    scores = np.empty((len(hs), len(years)))
    for i, h in enumerate(hs):
        ev = evaluate(sets[h], theta, periods, cost_bps=cost_bps, delay=delay, exec_mode=exec_mode)
        y = ev.yearly[ev.yearly["strategy"] == "Update"].set_index("year")["sharpe"]
        scores[i] = y.reindex(years).to_numpy()
    chosen = []
    prob = np.empty_like(base.prob)
    for k, Y in enumerate(years):
        if k == 0:
            h = first if first in sets else hs[len(hs) // 2]
        else:
            past = slice(max(0, k - lookback) if lookback else 0, k)
            h = hs[int(np.argmax(scores[:, past].mean(axis=1)))]
        m = base.year == Y
        prob[:, m] = sets[h].prob[:, m]
        chosen.append({"year": int(Y), "half_life": h})
    return replace(base, prob=prob), pd.DataFrame(chosen)
