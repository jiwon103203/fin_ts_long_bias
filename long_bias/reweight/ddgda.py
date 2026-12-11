"""DDG-DA 가중치 공급자 (UPGRADE P3-4).

``DDGDAProvider(config, datasets, feature_cols, eval_years)`` 는 ``schedule`` 의 가중치 공급자 인터페이스
(``name``, ``weights_for(asset, train_dates, period_start)``)를 구현한다. 기간 p 에서 14년 학습창의 각 조각에 그해
메타모델(테스트 기간이 그해 이전에 끝난 태스크로 학습)로 가중치를 매기고 행 단위로 펼친다. 가중치는 달력 조각 기준이라
모든 자산이 같은 날짜에 같은 가중치를 받는다. 프록시가 없는 조각(행 부족 · 패널 밖) 행은 직전 조각 가중치를 받는다
(마지막 조각보다 최근인 행은 마지막 조각의 가중치).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .meta import MetaFit, apply_meta, block_last_dates, fit_dynamic, history_blocks, make_meta_tasks
from .panel import Panel, build_panel
from .proxy import demean_fill, fit_segment_proxies, get_device, perf_matrix, segment_stats, torch_env

logger = logging.getLogger(__name__)


@dataclass
class DDGDAConfig:
    name: str = "ddgda_qlib"
    seg: str = "M"                 # 조각 · 블록 달력
    H: int = 30                    # hist_step_n
    loss: str = "ic"               # ic | mse
    retrain: str = "M"
    proxy: str = "ridge"           # ridge | lgbm
    alpha: float = 0.01
    clip_weight: float = 2.0
    clip: str = "tanh"
    mix_lambda: float = 0.0
    meta_train_years: int = 5
    embargo_days: int = 2
    n_meta_seeds: int = 5
    epochs: int = 30
    lr: float = 1e-3
    val_frac: float = 0.2
    meta_only: Tuple[str, ...] = ()
    device: str = "auto"
    n_jobs: int = 1                # CPU 에서 (연도, 메타 시드) 학습을 나눠 돌릴 프로세스 수

    @classmethod
    def from_json(cls, path: str) -> "DDGDAConfig":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if "meta_only" in d:
            d["meta_only"] = tuple(d["meta_only"])
        return cls(**d)

    def key(self) -> str:
        d = asdict(self)
        d.pop("device", None)
        d.pop("n_jobs", None)
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


class DDGDAProvider:
    def __init__(self, config: DDGDAConfig, datasets: Dict[str, pd.DataFrame], feature_cols: Sequence[str],
                 eval_years: Sequence[int], cache_dir: Optional[str] = None, tag: str = ""):
        import torch

        self.config = config
        self.name = f"{config.name}:{config.key()}{(':' + tag) if tag else ''}"
        self.timings: Dict[str, float] = {}
        t0 = time.time()
        self.env = torch_env()
        dev = get_device(config.device)
        logger.info("DDG-DA %s: torch env %s → device %s", config.name, self.env, dev)
        torch.manual_seed(43)
        self.panel: Panel = build_panel(datasets, feature_cols, config.seg, config.meta_only)
        self.stats = segment_stats(self.panel)
        self.timings["panel"] = time.time() - t0
        t1 = time.time()
        cache = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            h = hashlib.sha1()
            h.update(config.key().encode())
            h.update(pd.util.hash_pandas_object(self.panel.df, index=False).to_numpy().tobytes())
            cache = os.path.join(cache_dir, f"{h.hexdigest()[:20]}.npz")
        if cache and os.path.exists(cache):
            self.perf = np.load(cache)["perf"]
            self.proxy_valid = np.load(cache)["valid"]
        else:
            prox = fit_segment_proxies(self.panel, config.alpha, config.proxy, dev, self.stats)
            self.perf = perf_matrix(self.panel, prox, demean=False, device=dev)
            self.proxy_valid = prox.valid
            if cache:
                np.savez_compressed(cache, perf=self.perf, valid=self.proxy_valid)
        self.timings["proxy_perf"] = time.time() - t1
        t2 = time.time()
        last_test = pd.Timestamp(max(eval_years), 12, 31)
        self.tasks = make_meta_tasks(self.panel, self.perf, config.H, config.meta_train_years, config.embargo_days,
                                     last_test=last_test)
        self.fit: MetaFit = fit_dynamic(self.tasks, eval_years, self.stats, config.H, config.loss, config.alpha,
                                        config.n_meta_seeds, epochs=config.epochs, lr=config.lr,
                                        val_frac=config.val_frac, clip_weight=config.clip_weight, clip=config.clip,
                                        mix_lambda=config.mix_lambda, device=dev, n_jobs=config.n_jobs)
        self.timings["meta"] = time.time() - t2
        if dev.type == "cuda":
            self.timings["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        self._cal = pd.DatetimeIndex(np.sort(self.panel.df["date"].unique()))
        self._last = block_last_dates(self.panel)
        self._cache: Dict[pd.Timestamp, Dict[int, float]] = {}
        self.diag: Dict[pd.Timestamp, Tuple[np.ndarray, np.ndarray]] = {}
        logger.info("DDG-DA %s: %d segments, %d meta tasks, timings %s", config.name, self.panel.n_segments,
                    len(self.tasks), {k: round(v, 1) for k, v in self.timings.items()})

    def _state(self, year: int) -> Dict:
        ys = sorted(y for y in self.fit.states if y <= year)
        return self.fit.states[ys[-1]] if ys else {"w": np.zeros(self.config.H), "b": 0.0, "k": 0.0}

    def segment_weights(self, period_start: pd.Timestamp, segs: np.ndarray) -> Dict[int, float]:
        """기간 시작 ``period_start`` 의 조각 가중치 {seg: q}. 메타 입력이 없으면 균등."""
        key = (period_start, tuple(segs))
        if key in self._cache:
            return self._cache[key]
        hist = history_blocks(self._last, period_start, self.config.H, self.config.embargo_days, self._cal)
        if hist is None or len(segs) == 0:
            q = np.ones(len(segs))
        else:
            tp = demean_fill(self.perf[np.ix_(hist, segs)])
            q = apply_meta(self._state(period_start.year), tp, self.config.clip_weight, self.config.clip,
                           self.config.mix_lambda)
        out = dict(zip(segs.tolist(), q.tolist()))
        self._cache[key] = out
        self.diag[period_start] = (segs, q)
        return out

    def weights_for(self, asset: str, train_dates, period_start: pd.Timestamp) -> np.ndarray:
        d = pd.DatetimeIndex(train_dates)
        seg = self.panel.seg_of_dates(d)
        J = self.panel.n_segments
        usable = (seg >= 0) & (seg < J)
        usable[usable] &= self.proxy_valid[seg[usable]]
        # 기간 시작 전에 끝난 조각만 (학습 행은 모두 기간 시작 전이므로 사실상 전부)
        segs = np.unique(seg[usable])
        segs = segs[[self.panel.seg_end(int(j)) <= period_start for j in segs]] if len(segs) else segs
        q = self.segment_weights(pd.Timestamp(period_start), segs)
        w = pd.Series([q.get(int(j), np.nan) for j in seg], dtype=float).ffill().bfill().fillna(1.0)
        return w.to_numpy()

    # -- 진단 -----------------------------------------------------------------
    def weight_table(self) -> pd.DataFrame:
        """기간 × 조각 가중치 (히트맵용 긴 표)."""
        rows = []
        for ps, (segs, q) in sorted(self.diag.items()):
            for j, v in zip(segs, q):
                rows.append({"period_start": ps, "segment": self.panel.seg_start(int(j)), "weight": float(v)})
        return pd.DataFrame(rows)

    def weight_std(self) -> pd.DataFrame:
        return pd.DataFrame([{"period_start": ps, "weight_sd": float(np.std(q)), "weight_min": float(np.min(q)),
                              "weight_max": float(np.max(q)), "n_segments": len(q)}
                             for ps, (segs, q) in sorted(self.diag.items())])

    def meta_diagnostics(self) -> Dict:
        return {"config": asdict(self.config), "torch_env": self.env, "timings": self.timings,
                "n_tasks_by_year": self.fit.n_tasks,
                "states": {int(y): {"w": np.asarray(s["w"]).tolist(), "b": s["b"], "k": s["k"]}
                           for y, s in self.fit.states.items()},
                "curves": {int(y): c for y, c in self.fit.curves.items()}}
