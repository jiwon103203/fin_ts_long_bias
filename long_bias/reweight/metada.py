"""MetaDA (Huang, Liu, Deng, Li, arXiv 2401.03865): 과거 조각 선택 + 증분 적응.

논문은 신경망 예측기(LSTM · GRU · Transformer)를 MAML 식으로 학습하고, 적응 주기마다 최신 데이터 D_tr 과 과제 추론
모듈이 고른 과거 조각 D_h* 로 한 걸음 미세조정한다. 이 저장소의 예측기는 논문(Masutani 등)대로 LightGBM 이라 다음처럼 옮긴다.

과제 (task)
    달력 월 조각 하나 = 적응 주기 하나 (논문 T_ada = 15 거래일 → 여기서는 월). 패널(``reweight.panel``)의 모든 평가 자산
    (+ ``meta_only``) 의 (자산, 날짜) 행이 그 달의 표본이다. 조각 선택은 달력 기준이라 모든 자산이 같은 h* 를 쓴다.

과제 추론 모듈 (논문 4.1, ``TaskInference``)
    표본 임베딩 s     특징 X (d−1 시점) 를 자산별로 표준화한 벡터. 평가 연도 Y 모듈은 Y 이전 행의 평균 · 표준편차만 쓴다.
                      논문은 학습된 예측기의 인코더를 쓰지만 LightGBM 에는 은닉층이 없어 고정 항등 인코더로 둔다.
    과제 임베딩 E     식 4–5 의 주의 집계: α = softmax(tanh(s V2) v3), E = Σ α (s V1 + ε). 표본 수와 무관하다.
    추론 네트워크     단층 GRU(입력 = 최근 L 개월 E) → 선형층 → 다음 달 임베딩 E_p (식 8).
    학습              triplet 손실(식 18, 마진 γ): 기준 E_p^i, 양성 E^{i+1}, 음성 = i · i+1 이 아닌 모든 학습 조각.
                      평가 연도 Y 마다 Y 이전에 끝난 조각으로만 학습하고, 시간순 뒤 ``val_frac`` 의 triplet 손실이 가장
                      낮은 에폭을 쓴다 (논문은 검증 구간 예측 성과로 멈추나, 여기서는 비용 때문에 triplet 손실로 대신한다).
    선택 (식 9)       기간 시작 P 에서 E_p 와 가장 가까운 기억 조각 h* (기억 = 학습창 안, 최신 조각 제외).
    신뢰도 (κ)        논문 "유사도가 κ 분위 안일 때만 h* 를 넣는다" 의 해석: 학습 조각에서 잰 최근접 거리 분포의
                      κ 분위수 τ 를 구하고, P 의 최근접 거리 ≤ τ 일 때만 D_h* 를 넣는다 (κ = 100 이면 항상).

증분 적응 (논문 4.2 · 4.3, ``run_metada``)
    기본 모델 B_Y      평가 연도 Y 의 14년 창으로 학습한 LightGBM (rr_y 와 같은 파라미터 · 시드).
    지속 갱신          월 m 의 최신 조각 D_tr^m (기간 시작 직전 ``latest_months`` 개월) 이 아직 학습에 없던 행이면 체인에
                      ``ogd_trees`` 개 나무를 덧붙인다 (식 15 의 온라인 한 걸음).
    적응               체인 + ``adapt_trees`` 개 나무를 D_ada = D_tr^m ∪ D_h* 로 학습해 그달을 예측하고 버린다 (식 13).
                      metail 은 D_ada = D_tr^m (논문 Table 2 의 MetaIL, 과제 추론 모듈 없음).
    덧붙이는 나무는 이전 체인의 원점수(raw score)를 init_score 로 받아 학습한다 (LightGBM init_model 과 같은 계산).
    체인은 평가 연도마다 B_Y 에서 다시 시작한다 (기본 모델이 연 1회 재학습되므로).
    논문의 데이터 · 라벨 어댑터(식 10–12)와 MAML 메타 학습은 미분 가능한 예측기가 필요해 옮기지 않았다.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .panel import Panel, build_panel
from .proxy import get_device

logger = logging.getLogger(__name__)


@dataclass
class MetaDAConfig:
    name: str = "metada_m"
    use_history: bool = True       # False = MetaIL (최신 조각만)
    lookback: int = 12             # L: 임베딩 시퀀스 길이 (개월)
    att_dim: int = 16              # p: 주의 집계 은닉 차원
    gru_hidden: int = 32
    margin: float = 1.0            # γ
    kappa: float = 80.0            # 신뢰도 분위 (100 = 항상 넣음)
    meta_train_years: int = 14     # 과제 추론 모듈 학습 · 기억 창 (년)
    epochs: int = 100
    patience: int = 15
    batch_size: int = 16
    lr: float = 1e-3               # η_t
    val_frac: float = 0.2
    meta_seed: int = 0
    latest_months: int = 1         # D_tr 길이 (개월)
    adapt_trees: int = 10          # 적응 한 걸음의 나무 수
    ogd_trees: int = 10            # 지속 갱신 한 걸음의 나무 수
    adapt_lr: float = 0.02
    adapt_num_leaves: int = 4
    adapt_max_depth: int = 2
    adapt_min_child: int = 5
    meta_only: Tuple[str, ...] = ()
    device: str = "auto"

    @classmethod
    def from_json(cls, path: str) -> "MetaDAConfig":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if "meta_only" in d:
            d["meta_only"] = tuple(d["meta_only"])
        return cls(**d)

    def key(self) -> str:
        d = asdict(self)
        d.pop("device", None)
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]

    def adapt_params(self) -> Dict:
        return {"learning_rate": self.adapt_lr, "num_leaves": self.adapt_num_leaves,
                "max_depth": self.adapt_max_depth, "min_child_samples": self.adapt_min_child,
                "latest_months": self.latest_months, "adapt_trees": self.adapt_trees, "ogd_trees": self.ogd_trees}


# ---------------------------------------------------------------------------
# 과제 추론 모듈
# ---------------------------------------------------------------------------

def _modules():
    import torch
    from torch import nn

    class TaskEmbedder(nn.Module):
        """식 4–5: E = Σ α (s V1 + ε), α = softmax(tanh(s V2) v3) (조각 안 표본에 대해)."""

        def __init__(self, q: int, p: int):
            super().__init__()
            self.V1 = nn.Linear(q, q)            # bias = ε
            self.V2 = nn.Linear(q, p, bias=False)
            self.v3 = nn.Linear(p, 1, bias=False)

        def forward(self, S, mask):              # S (J, n, q), mask (J, n) bool
            a = self.v3(torch.tanh(self.V2(S))).squeeze(-1)
            a = a.masked_fill(~mask, float("-inf"))
            a = torch.softmax(a, dim=1)
            return (a.unsqueeze(-1) * self.V1(S)).sum(1)

    class TaskInferenceNet(nn.Module):
        """식 8: 단층 GRU → 선형층."""

        def __init__(self, q: int, hidden: int):
            super().__init__()
            self.gru = nn.GRU(q, hidden, batch_first=True)
            self.out = nn.Linear(hidden, q)

        def forward(self, seq):                  # (B, L, q)
            h, _ = self.gru(seq)
            return self.out(h[:, -1])

    return TaskEmbedder, TaskInferenceNet


@dataclass
class YearModel:
    year: int
    segs: np.ndarray                 # 이 연도 모듈이 임베딩한 조각 번호 (오름차순)
    emb: np.ndarray                  # (len(segs), q) 학습 후 임베딩
    tau: float                       # 신뢰도 문턱 (최근접 거리의 κ 분위)
    best_epoch: int
    curve: List[Tuple[float, float]]  # 에폭별 (학습, 검증) triplet 손실
    val_hit: float                   # 검증 기준: d(E_p, 양성) < 음성 거리 중앙값 인 비율
    state: Dict                      # 추론 네트워크 파라미터 (numpy)


class TaskInference:
    """평가 연도마다 과제 추론 모듈을 학습하고, 기간 시작마다 과거 조각 h* 를 고른다."""

    def __init__(self, config: MetaDAConfig, datasets: Dict[str, pd.DataFrame], feature_cols: Sequence[str],
                 eval_years: Sequence[int], cache_dir: Optional[str] = None, tag: str = ""):
        self.config = config
        self.name = f"{config.name}:{config.key()}{(':' + tag) if tag else ''}"
        self.timings: Dict[str, float] = {}
        t0 = time.time()
        self.panel: Panel = build_panel(datasets, feature_cols, "M", config.meta_only)
        self.feature_cols = list(feature_cols)
        self.models: Dict[int, YearModel] = {}
        self.selections: List[Dict] = []
        self._sel_cache: Dict[pd.Timestamp, Optional[int]] = {}
        self.timings["panel"] = time.time() - t0
        t1 = time.time()
        cache = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            h = hashlib.sha1()
            h.update(config.key().encode())
            h.update(json.dumps(sorted(int(y) for y in eval_years)).encode())
            h.update(pd.util.hash_pandas_object(self.panel.df, index=False).to_numpy().tobytes())
            cache = os.path.join(cache_dir, f"metada_{h.hexdigest()[:20]}.npz")
        if cache and os.path.exists(cache):
            self._load(cache)
        else:
            for y in sorted(set(int(v) for v in eval_years)):
                m = self.fit_year(y)
                if m is not None:
                    self.models[y] = m
            if cache:
                self._save(cache)
        self.timings["meta"] = time.time() - t1
        logger.info("MetaDA %s: %d year models, timings %s", config.name, len(self.models),
                    {k: round(v, 1) for k, v in self.timings.items()})

    # -- 데이터 --------------------------------------------------------------
    def _seg_tensors(self, year: int, segs: np.ndarray):
        """조각별 표본 행렬 (J, n_max, q) · 마스크. 자산별 표준화는 ``year`` 이전 행의 통계만 쓴다."""
        df = self.panel.df
        xc = [f"X_{c}" for c in self.feature_cols]
        cut = pd.Timestamp(year, 1, 1)
        past = df[df["date"] < cut]
        mu = past.groupby("asset_id")[xc].mean()
        sd = past.groupby("asset_id")[xc].std(ddof=0).replace(0.0, np.nan)
        sub = df[df["seg_id"].isin(segs)]
        X = sub[xc].to_numpy(float)
        a = sub["asset_id"].to_numpy()
        Z = (X - mu.reindex(a).to_numpy()) / sd.reindex(a).to_numpy()
        Z = np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -5, 5)
        pos = {int(s): i for i, s in enumerate(segs)}
        sid = sub["seg_id"].map(pos).to_numpy()
        counts = np.bincount(sid, minlength=len(segs))
        n_max = int(counts.max()) if len(counts) else 0
        S = np.zeros((len(segs), n_max, Z.shape[1]))
        M = np.zeros((len(segs), n_max), dtype=bool)
        fill = np.zeros(len(segs), dtype=int)
        order = np.argsort(sid, kind="stable")
        for r in order:
            j = sid[r]
            S[j, fill[j]] = Z[r]
            M[j, fill[j]] = True
            fill[j] += 1
        return S, M

    def _year_segs(self, year: int) -> np.ndarray:
        """평가 연도 ``year`` 모듈이 다루는 조각: [year − meta_train_years − L 개월, year 말]."""
        p = self.panel
        lo = p.seg_of_dates([pd.Timestamp(year - self.config.meta_train_years, 1, 1)])[0] - self.config.lookback
        hi = p.seg_of_dates([pd.Timestamp(year, 12, 1)])[0]
        present = np.unique(p.df["seg_id"].to_numpy())
        return present[(present >= max(lo, 0)) & (present <= hi)]

    # -- 학습 ----------------------------------------------------------------
    def fit_year(self, year: int) -> Optional[YearModel]:
        import torch

        c = self.config
        segs = self._year_segs(year)
        cut_seg = self.panel.seg_of_dates([pd.Timestamp(year, 1, 1)])[0]     # 이 조각부터는 학습에 쓰지 않음
        train_pos = np.flatnonzero(segs < cut_seg)
        L = c.lookback
        # 기준 i: 시퀀스 segs[i-L+1..i] 가 모두 연속이고 i+1 도 학습 조각
        tset = set(train_pos.tolist())
        anchors = [i for i in train_pos if i >= L - 1 and i + 1 in tset
                   and segs[i] - segs[i - L + 1] == L - 1 and segs[i + 1] == segs[i] + 1]
        if len(anchors) < 10:
            logger.warning("MetaDA %d: 기준 과제가 %d 개뿐이라 모듈을 학습하지 않습니다", year, len(anchors))
            return None
        S, M = self._seg_tensors(year, segs)
        dev = get_device(c.device)
        St = torch.tensor(S, dtype=torch.float32, device=dev)
        Mt = torch.tensor(M, device=dev)
        TE, TI = _modules()
        torch.manual_seed(c.meta_seed)
        emb = TE(S.shape[2], c.att_dim).to(dev)
        tin = TI(S.shape[2], c.gru_hidden).to(dev)
        params = list(emb.parameters()) + list(tin.parameters())
        opt = torch.optim.Adam(params, lr=c.lr)
        n_val = max(1, int(round(len(anchors) * c.val_frac)))
        tr_a, va_a = np.array(anchors[:-n_val]), np.array(anchors[-n_val:])
        tp = torch.tensor(train_pos, device=dev)

        def loss_for(E, idx):
            idx_t = torch.tensor(idx, device=dev)
            seq = torch.stack([E[idx_t - (L - 1 - k)] for k in range(L)], dim=1)       # (B, L, q)
            Ep = tin(seq)
            dpos = torch.linalg.vector_norm(Ep - E[idx_t + 1], dim=1)                  # (B,)
            dneg = torch.cdist(Ep, E[tp])                                              # (B, n_train)
            excl = (tp.unsqueeze(0) == idx_t.unsqueeze(1)) | (tp.unsqueeze(0) == (idx_t + 1).unsqueeze(1))
            tl = torch.relu(dpos.unsqueeze(1) - dneg + c.margin).masked_fill(excl, 0.0)
            per = tl.sum(1) / (~excl).sum(1).clamp(min=1)
            return per.mean(), dpos, dneg.masked_fill(excl, float("nan"))

        def evaluate():
            with torch.no_grad():
                E = emb(St, Mt)
                tl, _, _ = loss_for(E, tr_a)
                vl, dpos, dneg = loss_for(E, va_a)
                med = torch.nanmedian(dneg, dim=1).values
                hit = float((dpos < med).float().mean())
            return float(tl), float(vl), hit

        rng = np.random.default_rng(c.meta_seed)
        best = (evaluate(), 0, [p.detach().clone() for p in params])
        curve = [best[0][:2]]
        bad = 0
        for ep in range(1, c.epochs + 1):
            order = rng.permutation(tr_a)
            for b in range(0, len(order), c.batch_size):
                opt.zero_grad()
                E = emb(St, Mt)
                loss, _, _ = loss_for(E, order[b:b + c.batch_size])
                loss.backward()
                opt.step()
            ev = evaluate()
            curve.append(ev[:2])
            if ev[1] < best[0][1] - 1e-6:
                best = (ev, ep, [p.detach().clone() for p in params])
                bad = 0
            else:
                bad += 1
                if bad >= c.patience:
                    break
        with torch.no_grad():
            for p, v in zip(params, best[2]):
                p.copy_(v)
            E = emb(St, Mt).cpu().numpy().astype(np.float64)
        state = {k: v.detach().cpu().numpy() for k, v in tin.state_dict().items()}
        ym = YearModel(year, segs, E, np.inf, best[1], curve, best[0][2], state)
        # 신뢰도 문턱: 학습 기준 과제의 최근접 기억 거리 분포의 κ 분위
        dists = []
        for i in anchors:
            ep_i = self._predict(ym, tin, i)
            mem = self._memory_pos(ym, i)
            if len(mem):
                dists.append(float(np.min(np.linalg.norm(E[mem] - ep_i, axis=1))))
        ym.tau = float(np.percentile(dists, c.kappa)) if dists and c.kappa < 100 else np.inf
        self._tin = getattr(self, "_tin", {})
        self._tin[year] = tin
        return ym

    def _predict(self, ym: YearModel, tin, i: int) -> np.ndarray:
        import torch

        L = self.config.lookback
        seq = torch.tensor(ym.emb[i - L + 1:i + 1][None], dtype=torch.float32,
                           device=next(tin.parameters()).device)
        with torch.no_grad():
            return tin(seq).cpu().numpy()[0].astype(np.float64)

    def _memory_pos(self, ym: YearModel, i: int) -> np.ndarray:
        """기준 i (최신 조각) 의 기억: 학습창(``meta_train_years``) 안에서 i 보다 앞선 조각 (최신 조각 제외)."""
        lo = ym.segs[i] - 12 * self.config.meta_train_years
        return np.flatnonzero((ym.segs >= lo) & (ym.segs < ym.segs[i]))

    def _tin_for(self, year: int):
        if year in getattr(self, "_tin", {}):
            return self._tin[year]
        import torch

        _, TI = _modules()
        ym = self.models[year]
        tin = TI(ym.emb.shape[1], self.config.gru_hidden)
        tin.load_state_dict({k: torch.tensor(v) for k, v in ym.state.items()})
        self._tin = getattr(self, "_tin", {})
        self._tin[year] = tin
        return tin

    # -- 선택 ----------------------------------------------------------------
    def select(self, period_start: pd.Timestamp) -> Optional[int]:
        """기간 시작 P 의 과거 조각 h* (패널 seg_id). 신뢰도 미달 · 모듈 없음이면 None."""
        P = pd.Timestamp(period_start)
        if P in self._sel_cache:
            return self._sel_cache[P]
        h = None
        ym = self.models.get(P.year)
        row = {"period_start": P, "h_star": pd.NaT, "dist": np.nan, "tau": np.nan, "included": False}
        if ym is not None:
            latest = self.panel.seg_of_dates([P])[0] - 1
            pos = np.flatnonzero(ym.segs == latest)
            L = self.config.lookback
            if len(pos) and pos[0] >= L - 1 and ym.segs[pos[0]] - ym.segs[pos[0] - L + 1] == L - 1:
                i = int(pos[0])
                ep = self._predict(ym, self._tin_for(P.year), i)
                mem = self._memory_pos(ym, i)
                if len(mem):
                    d = np.linalg.norm(ym.emb[mem] - ep, axis=1)
                    k = int(np.argmin(d))
                    cand = int(ym.segs[mem[k]])
                    row.update(h_star=self.panel.seg_start(cand), dist=float(d[k]), tau=ym.tau,
                               included=bool(d[k] <= ym.tau))
                    if d[k] <= ym.tau:
                        h = cand
        self._sel_cache[P] = h
        self.selections.append(row)
        return h

    def selection_table(self) -> pd.DataFrame:
        return pd.DataFrame(self.selections).sort_values("period_start").reset_index(drop=True) \
            if self.selections else pd.DataFrame()

    def diagnostics(self) -> Dict:
        return {"config": asdict(self.config), "timings": self.timings,
                "years": {int(y): {"best_epoch": m.best_epoch, "tau": m.tau, "val_hit": m.val_hit,
                                   "n_segments": int(len(m.segs)), "curve": m.curve}
                          for y, m in self.models.items()}}

    # -- 캐시 ----------------------------------------------------------------
    def _save(self, path: str) -> None:
        blob = {}
        for y, m in self.models.items():
            blob[f"{y}_segs"] = m.segs
            blob[f"{y}_emb"] = m.emb
            blob[f"{y}_meta"] = np.array([m.tau, m.best_epoch, m.val_hit])
            blob[f"{y}_curve"] = np.asarray(m.curve, dtype=float)
            for k, v in m.state.items():
                blob[f"{y}_state_{k}"] = v
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, **blob)
        os.replace(tmp, path)

    def _load(self, path: str) -> None:
        z = np.load(path)
        years = sorted({int(k.split("_")[0]) for k in z.files})
        for y in years:
            meta = z[f"{y}_meta"]
            state = {k[len(f"{y}_state_"):]: z[k] for k in z.files if k.startswith(f"{y}_state_")}
            self.models[y] = YearModel(y, z[f"{y}_segs"], z[f"{y}_emb"], float(meta[0]), int(meta[1]),
                                       [tuple(r) for r in z[f"{y}_curve"]], float(meta[2]), state)


# ---------------------------------------------------------------------------
# 증분 적응 (LightGBM)
# ---------------------------------------------------------------------------

def _boost(X, y, init, base_params: Dict, ap: Dict, n_trees: int, seed: int):
    import lightgbm as lgb

    params = {"objective": "binary", "learning_rate": ap["learning_rate"], "num_leaves": ap["num_leaves"],
              "max_depth": ap["max_depth"], "min_data_in_leaf": ap["min_child_samples"],
              "bagging_fraction": base_params.get("subsample", 1.0),
              "bagging_freq": base_params.get("subsample_freq", 0),
              "feature_fraction": base_params.get("colsample_bytree", 1.0),
              "seed": seed, "num_threads": 1, "verbose": -1, "min_data_in_bin": 1}
    ds = lgb.Dataset(X, label=y, init_score=init, params={"verbose": -1, "min_data_in_bin": 1})
    return lgb.train(params, ds, num_boost_round=n_trees)


def adapt_year(X: np.ndarray, y: np.ndarray, tr: np.ndarray, months: Sequence[Tuple], params: Dict,
               ap: Dict, seeds: Sequence[int]) -> np.ndarray:
    """평가 연도 하나. ``months`` = [(평가 마스크, 최신 조각 마스크, 과거 조각 마스크 또는 None), ...] (시간순).
    돌려주는 값: (시드 수, 그해 평가 행 수) 상승 확률 (월 순서대로 이어 붙임)."""
    from lightgbm import LGBMClassifier

    n_te = int(sum(m[0].sum() for m in months))
    out = np.empty((len(seeds), n_te))
    for si, s in enumerate(seeds):
        base = LGBMClassifier(objective="binary", random_state=s, n_jobs=1, verbose=-1, **params)
        base.fit(X[tr], y[tr])
        booster = base.booster_
        extras: List = []

        def raw(m):
            r = booster.predict(X[m], raw_score=True)
            for b in extras:
                r = r + b.predict(X[m], raw_score=True)
            return r

        col = 0
        for te_m, latest_m, hist_m in months:
            new = latest_m & ~tr
            if ap["ogd_trees"] > 0 and new.any():       # 지속 갱신: 아직 학습에 없던 최신 행
                extras.append(_boost(X[new], y[new], raw(new), params, ap, ap["ogd_trees"], s))
            ada = latest_m | hist_m if hist_m is not None else latest_m
            r = raw(te_m)
            if ap["adapt_trees"] > 0 and ada.any():     # 적응: 그달 예측에만 쓰고 버림
                b = _boost(X[ada], y[ada], raw(ada), params, ap, ap["adapt_trees"], s)
                r = r + b.predict(X[te_m], raw_score=True)
            k = int(te_m.sum())
            out[si, col:col + k] = 1.0 / (1.0 + np.exp(-r))
            col += k
    return out


def _run_year(X, y, tr, months, params, ap, seeds, cache_path):
    if cache_path and os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception:
            pass
    probs = adapt_year(X, y, tr, months, params, ap, seeds)
    if cache_path:
        tmp = f"{cache_path}.{os.getpid()}.tmp.npy"
        np.save(tmp, probs)
        os.replace(tmp, cache_path)
    return probs


def run_metada(jobs: Sequence[Dict], cfg, mcfg: MetaDAConfig, selector: Optional[TaskInference] = None,
               n_jobs: int = 1, cache_dir: Optional[str] = None):
    """``predict.run_rolling`` 과 같은 jobs · 같은 평가 행으로 MetaDA (selector 있음) · MetaIL (selector 없음) 예측."""
    from ..predict import PredictionSet, _task_key, evaluation_years, resolve_boundary, split_masks
    from ..schedule import periods

    if mcfg.use_history and selector is None:
        raise ValueError("MetaDA 는 TaskInference selector 가 필요합니다 (use_history=False 면 MetaIL)")
    params = cfg.model_params()
    seeds = cfg.seeds
    ap = mcfg.adapt_params()
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    tasks, meta = [], []
    for j, job in enumerate(jobs):
        ds, cols = job["ds"], job["cols"]
        boundary = resolve_boundary(cfg.boundary, job["freq"])
        X = ds[cols].to_numpy(dtype=float)
        y = ds["y"].to_numpy(dtype=int)
        d = ds.index
        for year in evaluation_years(ds, job["data_start"], cfg):
            tr, te = split_masks(ds, year, cfg.train_years, boundary)
            if tr.sum() == 0 or te.sum() == 0:
                continue
            months, sel = [], []
            for p_start, te_p in periods(ds, year, "M", te):
                latest = np.asarray((d >= p_start - pd.DateOffset(months=mcfg.latest_months)) & (d < p_start))
                hist = None
                if mcfg.use_history:
                    h = selector.select(p_start)
                    if h is not None:
                        hs, he = selector.panel.seg_start(h), selector.panel.seg_end(h)
                        hist = np.asarray((d >= hs) & (d < he))
                        sel.append(str(hs.date()))
                    else:
                        sel.append(None)
                months.append((te_p, latest, hist))
            sched = {"metada": mcfg.name, "adapt": ap, "use_history": mcfg.use_history, "selection": sel}
            key = _task_key(X[tr], y[tr], X[te], params, seeds, sched)
            path = os.path.join(cache_dir, f"{key}.npy") if cache_dir else None
            # 행 인덱스를 넘겨 작업자 메모리를 줄인다: 그해 학습 · 평가 · 적응에 쓰는 행만
            tasks.append((X, y, tr, months, params, ap, seeds, path))
            meta.append((j, year, te, int(tr.sum()), boundary, months))
    logger.info("MetaDA %s: %d year tasks × %d seeds, n_jobs=%d", mcfg.name, len(tasks), len(seeds), n_jobs)
    results = Parallel(n_jobs=n_jobs, verbose=5 if logger.isEnabledFor(logging.INFO) else 0)(
        delayed(_run_year)(*t) for t in tasks)

    out: List = []
    for j, job in enumerate(jobs):
        parts = [(m, probs) for m, probs in zip(meta, results) if m[0] == j]
        if not parts:
            continue
        ds = job["ds"]
        idx = np.concatenate([np.concatenate([np.flatnonzero(te_p) for te_p, _, _ in m[5]]) for m, _ in parts])
        out.append(PredictionSet(
            ticker=job["ticker"], freq=job["freq"], feature_set=job["feature_set"],
            dates=pd.DatetimeIndex(ds.index[idx]), year=ds.index.year.to_numpy()[idx],
            ret=ds["target_ret"].to_numpy(dtype=float)[idx], y=ds["y"].to_numpy(dtype=int)[idx],
            prob=np.concatenate([p for _, p in parts], axis=1),
            n_train={m[1]: m[3] for m, _ in parts}, boundary=parts[0][0][4],
            feat_dates=pd.DatetimeIndex(ds["feat_date"].to_numpy()[idx]),
            ret_on=ds["ret_on"].to_numpy(dtype=float)[idx] if "ret_on" in ds else None,
            ret_id=ds["ret_id"].to_numpy(dtype=float)[idx] if "ret_id" in ds else None))
    return out
