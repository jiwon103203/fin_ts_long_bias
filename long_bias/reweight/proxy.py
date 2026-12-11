"""조각별 프록시와 성과 행렬 (UPGRADE P3-2).

프록시 j 는 조각 j 의 모든 자산 행으로 학습한 리지 회귀 z ~ X 다. 특징은 조각 j 안에서만 표준화하고(평균 0, 표준편차 1,
결측 = 0), 절편은 벌점에서 뺀다. 모든 조각을 torch 배치 해석해(float64, ``torch.linalg.solve``)로 한 번에 푼다.

성과 행렬 perf[b, j] = 블록 b 의 모든 행(자산 × 날짜)에서 프록시 j 의 예측과 z 의 Pearson 상관.
b == j (자기 조각)은 표본 내이므로 NaN. ``demean=True`` 면 행 평균을 빼고 NaN 을 0 으로 채운다(Qlib 의 max 채움 대신 중립값).
메타 태스크는 그 태스크가 쓸 수 있는 열(조각)만 골라 행 평균을 다시 빼므로, 저장하는 perf 는 원래 값(NaN 포함)이다
— 미래 조각의 프록시가 과거 블록의 행 평균에 섞이지 않게 하기 위해서다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .panel import Panel

logger = logging.getLogger(__name__)


def torch_env() -> Dict:
    """torch · CUDA 환경 (가이드 S7: Blackwell sm_120 은 cu128 이상 빌드가 필요)."""
    import torch

    info = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["capability"] = tuple(torch.cuda.get_device_capability(0))
        info["memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
        info["blackwell_ok"] = info["capability"] >= (12, 0) and _ver(torch.version.cuda) >= (12, 8)
    return info


def _ver(v: Optional[str]):
    try:
        return tuple(int(x) for x in (v or "0").split(".")[:2])
    except ValueError:
        return (0, 0)


def get_device(prefer: str = "auto"):
    import torch

    if prefer == "cpu" or (prefer == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    return torch.device("cuda")


@dataclass
class SegmentStats:
    """조각 내부 표준화 기준의 충분통계. 행렬은 모두 [1, Xs] (절편 포함, F+1) 기준."""
    mu: np.ndarray        # (J, F)
    sd: np.ndarray        # (J, F)
    gram: np.ndarray      # (J, F+1, F+1)
    xz: np.ndarray        # (J, F+1)
    zsum: np.ndarray      # (J,)
    z2sum: np.ndarray     # (J,)
    n: np.ndarray         # (J,)


def standardized_design(X: np.ndarray, seg: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """각 행을 자기 조각의 평균 · 표준편차로 표준화, 결측 = 0, 앞에 절편 1."""
    Xs = (X - mu[seg]) / sd[seg]
    Xs = np.where(np.isfinite(Xs), Xs, 0.0)
    return np.c_[np.ones(len(X)), Xs]


def segment_stats(panel: Panel) -> SegmentStats:
    df = panel.df
    X = df[[f"X_{c}" for c in panel.feature_cols]].to_numpy(dtype=float)
    z = df["z"].to_numpy(dtype=float)
    seg = df["seg_id"].to_numpy()
    J, F = panel.n_segments, X.shape[1]
    ok = np.isfinite(X)
    cnt = np.zeros((J, F))
    s1 = np.zeros((J, F))
    s2 = np.zeros((J, F))
    np.add.at(cnt, seg, ok)
    np.add.at(s1, seg, np.where(ok, X, 0.0))
    np.add.at(s2, seg, np.where(ok, X * X, 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(cnt > 0, s1 / np.maximum(cnt, 1), 0.0)
        var = np.where(cnt > 1, (s2 - cnt * mu ** 2) / np.maximum(cnt - 1, 1), 1.0)
    sd = np.sqrt(np.clip(var, 0.0, None))
    sd = np.where(sd > 1e-12, sd, 1.0)
    A = standardized_design(X, seg, mu, sd)
    gram = np.zeros((J, F + 1, F + 1))
    np.add.at(gram, seg, A[:, :, None] * A[:, None, :])
    xz = np.zeros((J, F + 1))
    np.add.at(xz, seg, A * z[:, None])
    n = np.bincount(seg, minlength=J).astype(float)
    zsum = np.bincount(seg, weights=z, minlength=J)
    z2sum = np.bincount(seg, weights=z * z, minlength=J)
    return SegmentStats(mu, sd, gram, xz, zsum, z2sum, n)


@dataclass
class Proxies:
    coef: np.ndarray      # (J, F+1) 표준화 공간 [절편, β]
    mu: np.ndarray        # (J, F)
    sd: np.ndarray        # (J, F)
    valid: np.ndarray     # (J,) 행이 충분한 조각
    kind: str = "ridge"
    models: Optional[list] = None   # kind = lgbm

    def raw(self):
        """원래 특징 공간 계수: pred = b + X @ C (결측 특징은 그 조각 평균 → 기여 0)."""
        C = self.coef[:, 1:] / self.sd
        b = self.coef[:, 0] - (C * self.mu).sum(1)
        return C, b


def fit_segment_proxies(panel: Panel, alpha: float = 0.01, kind: str = "ridge", device=None,
                        stats: Optional[SegmentStats] = None, min_rows: Optional[int] = None,
                        top_k: Optional[int] = None, n_jobs: int = 1) -> Proxies:
    """조각별 프록시. ridge: (AᵀA + αI')β = Aᵀz 를 모든 조각에 대해 한 번에 푼다 (I' 는 절편 칸이 0)."""
    stats = stats or segment_stats(panel)
    J, F1 = stats.xz.shape
    min_rows = min_rows if min_rows is not None else F1 + 1
    valid = stats.n >= min_rows
    if kind == "ridge":
        import torch

        dev = device or get_device()
        G = torch.as_tensor(stats.gram, dtype=torch.float64, device=dev)
        c = torch.as_tensor(stats.xz, dtype=torch.float64, device=dev)
        pen = torch.eye(F1, dtype=torch.float64, device=dev) * alpha
        pen[0, 0] = 1e-10
        coef = torch.linalg.solve(G + pen, c.unsqueeze(-1)).squeeze(-1).cpu().numpy()
        coef[~valid] = 0.0
        return Proxies(coef, stats.mu, stats.sd, valid, "ridge")
    if kind == "lgbm":
        return _fit_lgbm_proxies(panel, stats, valid, top_k, n_jobs)
    raise ValueError("kind must be 'ridge' or 'lgbm'")


def _fit_lgbm_proxies(panel, stats, valid, top_k, n_jobs):
    from joblib import Parallel, delayed

    df = panel.df
    X = df[[f"X_{c}" for c in panel.feature_cols]].to_numpy(dtype=float)
    z = df["z"].to_numpy(dtype=float)
    seg = df["seg_id"].to_numpy()

    def fit(j):
        from lightgbm import LGBMRegressor

        m = seg == j
        model = LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                              random_state=43, n_jobs=1, verbose=-1)
        model.fit(X[m], z[m])
        if top_k and top_k < X.shape[1]:
            keep = np.argsort(model.feature_importances_)[::-1][:top_k]
            model2 = LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                                   random_state=43, n_jobs=1, verbose=-1)
            model2.fit(X[m][:, keep], z[m])
            return keep, model2
        return np.arange(X.shape[1]), model

    J = len(valid)
    models = Parallel(n_jobs=n_jobs)(delayed(fit)(j) if valid[j] else delayed(lambda: None)() for j in range(J))
    return Proxies(np.zeros_like(stats.xz), stats.mu, stats.sd, valid, "lgbm", models)


def predict_all(panel: Panel, proxies: Proxies, device=None):
    """모든 패널 행 × 모든 프록시의 예측 (N, J) (torch float64)."""
    import torch

    X = panel.df[[f"X_{c}" for c in panel.feature_cols]].to_numpy(dtype=float)
    dev = device or get_device()
    if proxies.kind == "lgbm":
        P = np.zeros((len(X), len(proxies.valid)))
        for j, mk in enumerate(proxies.models):
            if mk is not None:
                keep, model = mk
                P[:, j] = model.predict(X[:, keep])
        return torch.as_tensor(P, dtype=torch.float64, device=dev)
    C, b = proxies.raw()
    miss = ~np.isfinite(X)
    X0 = torch.as_tensor(np.where(miss, 0.0, X), dtype=torch.float64, device=dev)
    Ct = torch.as_tensor(C, dtype=torch.float64, device=dev)
    P = X0 @ Ct.T + torch.as_tensor(b, dtype=torch.float64, device=dev)
    if miss.any():
        M = torch.as_tensor(miss.astype(float), dtype=torch.float64, device=dev)
        P = P + M @ torch.as_tensor(C * proxies.mu, dtype=torch.float64, device=dev).T
    return P


def perf_matrix(panel: Panel, proxies: Proxies, demean: bool = False, device=None, min_rows: int = 10) -> np.ndarray:
    """perf[b, j] = corr(프록시 j 예측, z) over 블록 b 의 행. 자기 조각 · 무효 프록시 · 행이 적은 블록은 NaN."""
    import torch

    dev = device or get_device()
    P = predict_all(panel, proxies, dev)                                       # (N, J)
    z = torch.as_tensor(np.array(panel.df["z"], dtype=float), dtype=torch.float64, device=dev)
    blk = torch.as_tensor(panel.df["block_id"].to_numpy(), dtype=torch.long, device=dev)
    B = J = P.shape[1]
    n = torch.zeros(B, dtype=torch.float64, device=dev).index_add_(0, blk, torch.ones_like(z))
    sz = torch.zeros(B, dtype=torch.float64, device=dev).index_add_(0, blk, z)
    szz = torch.zeros(B, dtype=torch.float64, device=dev).index_add_(0, blk, z * z)
    sp = torch.zeros((B, J), dtype=torch.float64, device=dev).index_add_(0, blk, P)
    spp = torch.zeros((B, J), dtype=torch.float64, device=dev).index_add_(0, blk, P * P)
    spz = torch.zeros((B, J), dtype=torch.float64, device=dev).index_add_(0, blk, P * z[:, None])
    nn = n[:, None]
    cov = spz - sp * sz[:, None] / nn
    vp = spp - sp * sp / nn
    vz = (szz - sz * sz / n)[:, None]
    corr = (cov / torch.sqrt(vp * vz)).cpu().numpy()
    corr[(n.cpu().numpy() < min_rows)] = np.nan
    corr[:, ~proxies.valid] = np.nan
    corr[~np.isfinite(corr)] = np.nan
    np.fill_diagonal(corr, np.nan)
    return demean_fill(corr) if demean else corr


def demean_fill(perf: np.ndarray) -> np.ndarray:
    """행마다 (있는 값의) 평균을 빼고 NaN 을 0 으로."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(perf, axis=1, keepdims=True)
    out = perf - np.where(np.isfinite(m), m, 0.0)
    return np.where(np.isfinite(out), out, 0.0)
