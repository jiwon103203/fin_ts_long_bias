"""메타 태스크와 메타모델 (UPGRADE P3-3). Qlib ``TimeWeightMeta`` · ``PredNet`` 이식.

메타 태스크 (테스트 기간 p = 조각 하나)
    time_perf (H, J_p)  테스트 시작 − ``embargo_days`` 거래일보다 먼저 끝난 최근 H 블록 × 학습창 조각의 perf
                        (행마다 이 J_p 개 열의 평균을 빼고 NaN = 0)
    학습 조각 J_p       [p 시작 − ``meta_train_years`` 년, p 시작) 에 완전히 들어가는 조각 (다운스트림 14년보다 짧아도 된다:
                        메타모델은 조각마다 같은 선형층으로 독립 점수를 내므로)
    테스트              조각 p 의 패널 행
TimeWeightMeta
    점수_j = Linear(H → 1)(time_perf[:, j]) → 조각 간 평균 제거 → × k (학습, 초기 8) →
    q_j = exp(tanh(·) · log(clip_weight)) → (1 − λ)·q + λ
    선형층 가중치 초기값 1/H + 0.01·N(0, 1), bias 0.
손실 (PredNet)
    조각 가중치 q 로 가중 리지 β = (XᵀWX + αI)⁻¹XᵀWz (α = 0.01, float64, 조각 내부 표준화 특징 + 절편) 를 풀고
    테스트 행 예측의 풀링 Pearson 상관의 음수 (``loss="ic"``) 또는 MSE (``loss="mse"``).
    조각 충분통계(Gram)로 풀어 태스크 하나가 (F+1)×(F+1) 연립방정식 하나다.
동적 학습 ``fit_dynamic``
    평가 연도 Y 의 메타모델은 테스트 기간이 Y 이전에 끝난 태스크로만 학습한다. 시간순 앞 80% 로 Adam (lr 1e-3) 을 태스크마다
    한 걸음씩 최대 30 에폭 돌리고, 뒤 20% 의 손실이 가장 낮은 에폭의 파라미터를 쓴다. 메타 시드 여러 개의 파라미터를 평균한다.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .panel import Panel
from .proxy import SegmentStats, demean_fill

logger = logging.getLogger(__name__)


@dataclass
class MetaTask:
    test_seg: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp          # 테스트 기간 다음 날 (달력 경계)
    hist_blocks: np.ndarray         # (H,) 오래된 것 → 최근
    train_segs: np.ndarray          # (J_p,)
    time_perf: np.ndarray           # (H, J_p)


def block_last_dates(panel: Panel) -> pd.Series:
    return panel.df.groupby("block_id")["date"].max()


def history_blocks(last_date: pd.Series, period_start: pd.Timestamp, H: int, embargo_days: int,
                   calendar: pd.DatetimeIndex) -> Optional[np.ndarray]:
    """``period_start`` 보다 ``embargo_days`` 거래일 앞선 날짜 이전에 끝난 최근 H 블록 (없으면 None).

    ``last_date`` = 블록별 마지막 행 날짜 (``block_last_dates``), ``calendar`` = 패널 날짜 합집합."""
    before = calendar[calendar < period_start]
    if len(before) < embargo_days:
        return None
    cutoff = before[-embargo_days] if embargo_days > 0 else period_start   # 이 날짜 이전(<)에 끝난 블록만
    ok = last_date[last_date < cutoff].index.to_numpy()
    if len(ok) < H:
        return None
    return np.sort(ok)[-H:]


def make_meta_tasks(panel: Panel, perf: np.ndarray, H: int, meta_train_years: int = 5, embargo_days: int = 2,
                    first_test: Optional[pd.Timestamp] = None, last_test: Optional[pd.Timestamp] = None
                    ) -> List[MetaTask]:
    """조각마다 하나의 메타 태스크. ``first_test`` · ``last_test`` 로 테스트 기간 범위를 줄일 수 있다."""
    cal = pd.DatetimeIndex(np.sort(panel.df["date"].unique()))
    last = block_last_dates(panel)
    tasks = []
    J = panel.n_segments
    for p in range(J):
        start, end = panel.seg_start(p), panel.seg_end(p)
        if first_test is not None and start < first_test:
            continue
        if last_test is not None and start > last_test:
            continue
        hist = history_blocks(last, start, H, embargo_days, cal)
        if hist is None:
            continue
        lo = start - pd.DateOffset(years=meta_train_years)
        segs = np.array([j for j in range(p) if panel.seg_start(j) >= lo])
        if len(segs) < 2:
            continue
        tp = demean_fill(perf[np.ix_(hist, segs)])
        tasks.append(MetaTask(p, start, end, hist, segs, tp))
    return tasks


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------

def _torch():
    import torch

    return torch


class TimeWeightMeta:
    """Qlib TimeWeightMeta (torch 모듈을 지연 생성)."""

    def __init__(self, H: int, clip_weight: float = 2.0, clip: str = "tanh", mix_lambda: float = 0.0, seed: int = 43,
                 device=None):
        torch = _torch()
        self.H, self.clip_weight, self.clip, self.mix_lambda = H, float(clip_weight), clip, float(mix_lambda)
        g = torch.Generator().manual_seed(seed)
        self.device = device or torch.device("cpu")
        w = torch.full((H,), 1.0 / H, dtype=torch.float64) + 0.01 * torch.randn(H, generator=g, dtype=torch.float64)
        self.w = w.to(self.device).requires_grad_(True)
        self.b = torch.zeros((), dtype=torch.float64, device=self.device, requires_grad=True)
        self.k = torch.tensor(8.0, dtype=torch.float64, device=self.device, requires_grad=True)

    def parameters(self):
        return [self.w, self.b, self.k]

    def state(self) -> Dict[str, np.ndarray]:
        return {"w": self.w.detach().cpu().numpy().copy(), "b": float(self.b.detach()), "k": float(self.k.detach())}

    def load(self, st: Dict):
        torch = _torch()
        with torch.no_grad():
            self.w.copy_(torch.as_tensor(st["w"], dtype=torch.float64))
            self.b.fill_(st["b"])
            self.k.fill_(st["k"])

    def weights(self, time_perf):
        """time_perf (H, J) torch → 조각 가중치 (J,)."""
        torch = _torch()
        score = time_perf.T @ self.w + self.b
        score = (score - score.mean()) * self.k
        return weights_from_score(score, self.clip_weight, self.clip, self.mix_lambda)


def weights_from_score(score, clip_weight: float, clip: str = "tanh", mix_lambda: float = 0.0):
    torch = _torch()
    if clip_weight <= 1.0:
        q = torch.ones_like(score)
    elif clip == "tanh":
        q = torch.exp(torch.tanh(score) * math.log(clip_weight))
    else:   # clamp
        q = torch.exp(score).clamp(1.0 / clip_weight, clip_weight)
    return (1.0 - mix_lambda) * q + mix_lambda


def apply_meta(state: Dict, time_perf: np.ndarray, clip_weight: float = 2.0, clip: str = "tanh",
               mix_lambda: float = 0.0) -> np.ndarray:
    """학습한 파라미터로 조각 가중치를 낸다 (numpy)."""
    torch = _torch()
    tp = torch.as_tensor(time_perf, dtype=torch.float64)
    score = tp.T @ torch.as_tensor(state["w"], dtype=torch.float64) + state["b"]
    score = (score - score.mean()) * state["k"]
    return weights_from_score(score, clip_weight, clip, mix_lambda).numpy()


# ---------------------------------------------------------------------------
# 손실
# ---------------------------------------------------------------------------

class TaskLoss:
    """조각 충분통계로 가중 리지를 풀고 테스트 손실을 낸다."""

    def __init__(self, stats: SegmentStats, alpha: float = 0.01, loss: str = "ic", device=None):
        torch = _torch()
        self.device = device or torch.device("cpu")
        self.G = torch.as_tensor(stats.gram, dtype=torch.float64, device=self.device)
        self.c = torch.as_tensor(stats.xz, dtype=torch.float64, device=self.device)
        self.zsum = torch.as_tensor(stats.zsum, dtype=torch.float64, device=self.device)
        self.z2sum = torch.as_tensor(stats.z2sum, dtype=torch.float64, device=self.device)
        self.n = torch.as_tensor(stats.n, dtype=torch.float64, device=self.device)
        F1 = self.G.shape[-1]
        self.pen = torch.eye(F1, dtype=torch.float64, device=self.device) * alpha
        self.pen[0, 0] = 1e-10
        if loss not in ("ic", "mse"):
            raise ValueError("loss must be 'ic' or 'mse'")
        self.loss = loss

    def __call__(self, q, train_segs, test_seg: int):
        torch = _torch()
        idx = torch.as_tensor(train_segs, dtype=torch.long, device=self.device)
        A = (q[:, None, None] * self.G[idx]).sum(0) + self.pen
        bvec = (q[:, None] * self.c[idx]).sum(0)
        beta = torch.linalg.solve(A, bvec)
        Gp, cp, n = self.G[test_seg], self.c[test_seg], self.n[test_seg]
        sp = beta @ Gp[0]                 # Σ pred (첫 행 = Σ[1, x])
        spp = beta @ Gp @ beta            # Σ pred²
        spz = beta @ cp                   # Σ pred · z
        sz, szz = self.zsum[test_seg], self.z2sum[test_seg]
        if self.loss == "mse":
            return (szz - 2 * spz + spp) / n
        cov = spz - sp * sz / n
        vp = torch.clamp(spp - sp * sp / n, min=1e-18)
        vz = torch.clamp(szz - sz * sz / n, min=1e-18)
        return -cov / torch.sqrt(vp * vz)


# ---------------------------------------------------------------------------
# 동적 학습
# ---------------------------------------------------------------------------

@dataclass
class MetaFit:
    states: Dict[int, Dict]                     # 평가 연도 → 평균 파라미터 {w, b, k}
    curves: Dict[int, List[Dict]] = field(default_factory=dict)   # 연도 → 시드별 {train, val, best_epoch}
    n_tasks: Dict[int, int] = field(default_factory=dict)


def _train_one(tasks: Sequence[MetaTask], loss_fn: TaskLoss, H: int, seed: int, clip_weight: float, clip: str,
               mix_lambda: float, epochs: int, lr: float, val_frac: float, device):
    torch = _torch()
    torch.manual_seed(seed)
    model = TimeWeightMeta(H, clip_weight, clip, mix_lambda, seed=seed, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_val = max(1, int(round(len(tasks) * val_frac))) if len(tasks) >= 5 else 0
    tr, va = list(tasks[:len(tasks) - n_val]), list(tasks[len(tasks) - n_val:])
    tps = {id(t): torch.as_tensor(t.time_perf, dtype=torch.float64, device=device) for t in tasks}
    rng = np.random.default_rng(seed)

    def eval_loss(ts):
        if not ts:
            return float("nan")
        with torch.no_grad():
            return float(np.mean([float(loss_fn(model.weights(tps[id(t)]), t.train_segs, t.test_seg)) for t in ts]))

    best = (eval_loss(va) if va else eval_loss(tr), 0, model.state())
    hist_tr, hist_va = [eval_loss(tr)], [best[0] if va else float("nan")]
    for ep in range(1, epochs + 1):
        for i in rng.permutation(len(tr)):
            t = tr[i]
            opt.zero_grad()
            loss = loss_fn(model.weights(tps[id(t)]), t.train_segs, t.test_seg)
            if torch.isfinite(loss):
                loss.backward()
                opt.step()
        ltr = eval_loss(tr)
        lva = eval_loss(va) if va else ltr
        hist_tr.append(ltr)
        hist_va.append(lva if va else float("nan"))
        if lva < best[0]:
            best = (lva, ep, model.state())
    return best[2], {"seed": seed, "train": hist_tr, "val": hist_va, "best_epoch": best[1]}


def fit_dynamic(tasks: Sequence[MetaTask], eval_years: Sequence[int], stats: SegmentStats, H: int,
                loss: str = "ic", alpha: float = 0.01, n_meta_seeds: int = 5, seed0: int = 43, epochs: int = 30,
                lr: float = 1e-3, val_frac: float = 0.2, clip_weight: float = 2.0, clip: str = "tanh",
                mix_lambda: float = 0.0, device=None, deterministic: bool = True) -> MetaFit:
    """평가 연도마다 메타모델을 확장창으로 다시 학습한다 (테스트 기간이 Y 이전에 끝난 태스크만)."""
    torch = _torch()
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    device = device or torch.device("cpu")
    loss_fn = TaskLoss(stats, alpha, loss, device)
    tasks = sorted(tasks, key=lambda t: t.test_start)
    out = MetaFit({})
    for Y in eval_years:
        avail = [t for t in tasks if t.test_end <= pd.Timestamp(Y, 1, 1)]
        out.n_tasks[Y] = len(avail)
        if len(avail) < 2:
            logger.warning("meta year %d: 태스크가 %d 개라 균등 가중치를 씁니다", Y, len(avail))
            out.states[Y] = {"w": np.zeros(H), "b": 0.0, "k": 0.0}
            continue
        states, curves = [], []
        for s in range(n_meta_seeds):
            st, cv = _train_one(avail, loss_fn, H, seed0 + s, clip_weight, clip, mix_lambda, epochs, lr, val_frac,
                                device)
            states.append(st)
            curves.append(cv)
        out.states[Y] = {"w": np.mean([s["w"] for s in states], axis=0), "b": float(np.mean([s["b"] for s in states])),
                         "k": float(np.mean([s["k"] for s in states]))}
        out.curves[Y] = curves
    return out
