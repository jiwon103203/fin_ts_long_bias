"""Rolling window 학습 · 예측 (논문 Sec. 4.2–4.3).

매 평가 연도 Y 마다 직전 ``train_years``(14)년, 즉 Y-14 ~ Y-1 년을 목표 날짜로 갖는 표본으로 LightGBM 을 학습해
Y 년 표본의 상승 확률 p̂ 를 예측한다. 창을 1년씩 밀어 ``test_start`` ~ ``test_end`` (2011 ~ 2025) 를 표본 밖으로
평가한다. 시드를 바꿔 ``n_seeds``(20)번 학습하고, 시드별 예측을 모두 저장한다(평균은 성과를 낸 뒤 낸다).

연도 경계 (``boundary``)
    full    목표 날짜가 Y 년인 표본을 모두 평가한다.
    paper   특징 날짜(d-1)와 목표 날짜(d)가 모두 Y 년인 표본만 평가한다 → 매년 첫 거래일 수익률이 빠진다.
            논문 Table 3 의 B&H 값(모델과 무관)이 이 방식과 맞는다(SPY 1.1463 / 1.1875 vs 논문 1.1469 / 1.1903).
    auto    일간은 paper, 주간 · 월간은 full (월간에서 매년 1월을 버리지 않도록).
학습 표본은 목표 날짜가 Y-14 ~ Y-1 년인 것이다(paper 면 특징 날짜도 그 안). 그래서 평가 표본의 목표가 학습에 들어가지 않는다.

평가 연도는 원자료 첫 날짜가 학습 창 첫날(Y-14 년 1월 1일) + ``start_tolerance_days`` 이전인 해만 쓴다
(KOSDAQ ^KQ11 은 2000-10 부터라 2015 년부터 평가).

LightGBM 하이퍼파라미터는 논문 Table 2 다. 논문의 ``subsample=0.8`` 은 ``subsample_freq`` 가 0(기본값)이면 동작하지
않아 시드를 바꿔도 결과가 같으므로 기본 ``subsample_freq=1`` 로 배깅을 켠다(0 으로 두면 논문 코드의 기본 동작).

학습 결과는 (학습 X · y, 평가 X, 파라미터, 시드)의 해시로 ``cache_dir`` 에 저장해 다시 쓴다.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)

PAPER_LGBM = {"learning_rate": 0.02, "n_estimators": 1000, "max_depth": 4, "num_leaves": 15,
              "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 1.0}
BOUNDARIES = ("auto", "paper", "full")


@dataclass(frozen=True)
class WindowConfig:
    train_years: int = 14
    test_start: int = 2011
    test_end: int = 2025
    n_seeds: int = 20
    seed0: int = 0
    subsample_freq: int = 1
    boundary: str = "auto"
    start_tolerance_days: int = 15
    lgbm: Dict = field(default_factory=lambda: dict(PAPER_LGBM))

    @property
    def seeds(self) -> List[int]:
        return list(range(self.seed0, self.seed0 + self.n_seeds))

    def model_params(self) -> Dict:
        return {**self.lgbm, "subsample_freq": self.subsample_freq}


def resolve_boundary(boundary: str, freq: str) -> str:
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}, got {boundary!r}")
    if boundary == "auto":
        return "paper" if freq == "D" else "full"
    return boundary


def evaluation_years(ds: pd.DataFrame, data_start: pd.Timestamp, cfg: WindowConfig) -> List[int]:
    """학습 창 전체를 원자료가 덮고, 평가 표본이 있는 해."""
    years = []
    present = set(ds.index.year)
    for y in range(cfg.test_start, cfg.test_end + 1):
        window_start = pd.Timestamp(y - cfg.train_years, 1, 1) + pd.Timedelta(days=cfg.start_tolerance_days)
        if data_start <= window_start and y in present:
            years.append(y)
    return years


def split_masks(ds: pd.DataFrame, year: int, train_years: int, boundary: str) -> Tuple[np.ndarray, np.ndarray]:
    ty = ds.index.year.to_numpy()
    fy = pd.DatetimeIndex(ds["feat_date"]).year.to_numpy()
    train = (ty >= year - train_years) & (ty <= year - 1)
    test = ty == year
    if boundary == "paper":
        train &= fy >= year - train_years
        test &= fy == year
    elif boundary != "full":
        raise ValueError(f"boundary must be 'paper' or 'full' here, got {boundary!r}")
    return train, test


def _task_key(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, params: Dict, seeds: Sequence[int],
              schedule: Optional[Dict] = None) -> str:
    """학습 X · y, 평가 X, 파라미터, 시드의 해시. ``schedule`` (재학습 주기 · 가중치 공급자 이름 · sample_weight sha1)은
    기본(연 1회 · 가중치 없음)이 아닐 때만 넣는다 → 기존 캐시 키는 그대로다."""
    h = hashlib.sha1()
    for a in (X_tr, y_tr, X_te):
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    h.update(json.dumps({"params": params, "seeds": list(seeds)}, sort_keys=True).encode())
    if schedule:
        h.update(json.dumps(schedule, sort_keys=True).encode())
    return h.hexdigest()[:20]


def fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, params: Dict, seeds: Sequence[int],
                sample_weight: Optional[np.ndarray] = None) -> np.ndarray:
    """시드마다 LightGBM 을 학습해 평가 표본의 상승 확률을 낸다. 모양 (시드 수, 평가 표본 수).

    ``sample_weight`` 는 학습창 안에서 평균 1 로 정규화해서 넘긴다 (min_child_samples · 헤시안 하한이 크기에 반응)."""
    from lightgbm import LGBMClassifier

    out = np.empty((len(seeds), len(X_te)))
    for i, s in enumerate(seeds):
        model = LGBMClassifier(objective="binary", random_state=s, n_jobs=1, verbose=-1, **params)
        if sample_weight is None:
            model.fit(X_tr, y_tr)
        else:
            model.fit(X_tr, y_tr, sample_weight=sample_weight)
        out[i] = model.predict_proba(X_te)[:, 1]
    return out


def _run_task(X_tr, y_tr, X_te, params, seeds, cache_path, sample_weight=None):
    if cache_path and os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:  # 깨진 캐시는 다시 계산
            pass
    probs = fit_predict(X_tr, y_tr, X_te, params, seeds, sample_weight)
    if cache_path:
        tmp = f"{cache_path}.{os.getpid()}.tmp.npy"
        np.save(tmp, probs)
        os.replace(tmp, cache_path)
    return probs


@dataclass
class PredictionSet:
    """한 (자산, 주기, 특징 묶음)의 표본 밖 예측. ``prob`` 모양은 (시드 수, 평가 표본 수)."""
    ticker: str
    freq: str
    feature_set: str
    dates: pd.DatetimeIndex
    year: np.ndarray
    ret: np.ndarray
    y: np.ndarray
    prob: np.ndarray
    n_train: Dict[int, int]
    boundary: str
    # UPGRADE P1-1: 체결 · 무위험금리용 (없으면 None)
    feat_dates: Optional[pd.DatetimeIndex] = None
    ret_on: Optional[np.ndarray] = None
    ret_id: Optional[np.ndarray] = None
    rf: Optional[np.ndarray] = None


def run_rolling(jobs: Sequence[Dict], cfg: WindowConfig, n_jobs: int = 1, cache_dir: str | None = None,
                retrain_freq: str = "Y", weight_provider=None) -> List[PredictionSet]:
    """``jobs`` = [{ticker, freq, feature_set, ds, cols, data_start}, ...]. 모든 (job, 평가 기간) 을 병렬로 학습한다.

    ``retrain_freq`` ∈ {Y, Q, M} (UPGRADE P3-1): 평가 연도 안에서 기간마다 다시 학습한다. 평가 행 집합은 주기와 무관하게
    기존 연도 test 마스크와 같다. ``weight_provider`` (``schedule.Uniform`` · ``GFExp`` · ``DDGDAProvider``)가 주는 학습
    샘플 가중치는 학습창 안에서 평균 1 로 정규화한다. 연 1회 · 가중치 없음이면 기존 경로 · 캐시 키와 같다."""
    from .schedule import normalize_weights, periods, train_mask, weight_hash

    provider_name = getattr(weight_provider, "name", "uniform") if weight_provider is not None else "uniform"
    legacy = retrain_freq == "Y" and provider_name == "uniform"
    params = cfg.model_params()
    seeds = cfg.seeds
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    tasks, meta = [], []
    for j, job in enumerate(jobs):
        ds, cols = job["ds"], job["cols"]
        boundary = resolve_boundary(cfg.boundary, job["freq"])
        X = ds[cols].to_numpy(dtype=float)
        y = ds["y"].to_numpy(dtype=int)
        for year in evaluation_years(ds, job["data_start"], cfg):
            tr, te = split_masks(ds, year, cfg.train_years, boundary)
            if tr.sum() == 0 or te.sum() == 0:
                continue
            if legacy:
                key = _task_key(X[tr], y[tr], X[te], params, seeds)
                path = os.path.join(cache_dir, f"{key}.npy") if cache_dir else None
                tasks.append((X[tr], y[tr], X[te], params, seeds, path))
                meta.append((j, year, te, int(tr.sum()), boundary))
                continue
            for p_start, te_p in periods(ds, year, retrain_freq, te):
                tr_p = train_mask(ds, p_start, cfg.train_years, boundary)
                if tr_p.sum() == 0:
                    continue
                w = None
                if weight_provider is not None:
                    w = normalize_weights(weight_provider.weights_for(job["ticker"], ds.index[tr_p], p_start))
                sched = {"retrain": retrain_freq, "provider": provider_name, "weights": weight_hash(w)}
                key = _task_key(X[tr_p], y[tr_p], X[te_p], params, seeds, sched)
                path = os.path.join(cache_dir, f"{key}.npy") if cache_dir else None
                tasks.append((X[tr_p], y[tr_p], X[te_p], params, seeds, path, w))
                meta.append((j, year, te_p, int(tr_p.sum()), boundary))
    cached = sum(1 for t in tasks if t[5] and os.path.exists(t[5]))
    logger.info("rolling windows: %d tasks (%d cached) × %d seeds, n_jobs=%d, retrain=%s, weights=%s", len(tasks), cached,
                len(seeds), n_jobs, retrain_freq, provider_name)
    results = Parallel(n_jobs=n_jobs, verbose=5 if logger.isEnabledFor(logging.INFO) else 0)(
        delayed(_run_task)(*t) for t in tasks)

    out: List[PredictionSet] = []
    for j, job in enumerate(jobs):
        parts = [(year, te, n_tr, b, probs) for (jj, year, te, n_tr, b), probs in zip(meta, results) if jj == j]
        if not parts:
            logger.warning("%s %s %s: 평가 연도가 없습니다", job["ticker"], job["freq"], job["feature_set"])
            continue
        ds = job["ds"]
        idx = np.concatenate([np.flatnonzero(te) for _, te, _, _, _ in parts])
        out.append(PredictionSet(
            ticker=job["ticker"], freq=job["freq"], feature_set=job["feature_set"],
            dates=pd.DatetimeIndex(ds.index[idx]),
            year=ds.index.year.to_numpy()[idx],
            ret=ds["target_ret"].to_numpy(dtype=float)[idx],
            y=ds["y"].to_numpy(dtype=int)[idx],
            prob=np.concatenate([p for *_, p in parts], axis=1),
            n_train={year: max(n for yy, _, n, _, _ in parts if yy == year) for year, _, _, _, _ in parts},
            boundary=parts[0][3],
            feat_dates=pd.DatetimeIndex(ds["feat_date"].to_numpy()[idx]),
            ret_on=ds["ret_on"].to_numpy(dtype=float)[idx] if "ret_on" in ds else None,
            ret_id=ds["ret_id"].to_numpy(dtype=float)[idx] if "ret_id" in ds else None))
    return out
