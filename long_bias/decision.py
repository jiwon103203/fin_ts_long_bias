"""의사결정 계층 (UPGRADE P1-3 · P1-4).

모든 규칙은 확률 ``p`` (..., T) (시드 · 설정 축은 앞쪽, 날짜 축은 마지막) 를 받아 같은 모양의 비중(실수 [0, 1])을 돌려준다.
날짜 축만 반복하고 앞쪽 축은 벡터로 처리한다. 평가 시작 전 상태는 현금이다. t 번째 비중은 t 번째 목표 날짜의 수익을 받으며,
그 결정에는 p̂ 의 t 번째 값까지와 (t − 1) 번째까지의 실현 수익만 쓴다.

P1-3 상태형 규칙
    ema(p, span)                       인과 EMA (span = 1 이면 원본)
    hysteresis(p, theta_out, band)     보유 중 p < θ_out → 청산, 현금 중 p ≥ θ_out + band → 진입
    ev_band(m, cost_bps, rf, kappa)    보유 중 m < rf − κc → 청산, 현금 중 m > rf + κc → 진입 (c = 편도 비용)
    ramp(p, theta_low, width)          clip((p − θ_low) / width, 0, 1), width = 0 이면 1[p ≥ θ_low]

P1-4 θ 선택 규칙 (점수 = 같은 비용 · 지연 · rf 를 반영한 과거 표본 밖 연도별 Sharpe 의 평균)
    select_params        select_update_thresholds 를 설정 격자 G 로 일반화 (동점이면 앞쪽 = 낮은 θ, 첫해 first_index)
    plateau              θ 축 ±w 칸 이동평균한 점수의 argmax
    hedge                θ 격자 전문가 51개, 할인 누적 로그 이득의 지수 가중 (평가 첫날 균등에서 시작해 연도를 넘어 이어간다)
    aci                  θ_{t+1} = clip(θ_t + γ(1[p_t ≥ θ_t] − ρ), 0, 0.5), 매년 첫날 θ = 그해 Update θ

하이퍼파라미터는 중첩 선택이 기본이다: 평가 연도 Y 의 설정은 Y 이전 평가 연도의 같은 실행 설정 Sharpe 가 가장 높은 조합이다.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .execution import apply_execution

DECISION_RULES = ("plateau", "hysteresis", "ev_band", "ramp", "hedge", "aci")


# ---------------------------------------------------------------------------
# P1-3 상태형 규칙
# ---------------------------------------------------------------------------

def ema(p: np.ndarray, span: int) -> np.ndarray:
    """인과 지수이동평균 (마지막 축). span = 1 이면 원본을 그대로 돌려준다."""
    if span <= 1:
        return p
    from scipy.signal import lfilter

    a = 2.0 / (span + 1.0)
    p = np.asarray(p, dtype=float)
    # y_t = a·x_t + (1 − a)·y_{t−1}, y_0 = x_0
    zi_shape = p.shape[:-1] + (1,)
    zi = (1 - a) * p[..., :1].reshape(zi_shape)
    y, _ = lfilter([a], [1.0, -(1 - a)], p, axis=-1, zi=zi)
    return y


def expand_yearly(arr, year_pos: np.ndarray) -> np.ndarray:
    """연도별 값 (..., Y) → 날짜별 (..., T). 스칼라는 그대로."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 0:
        return arr
    return arr[..., year_pos]


def _broadcast_param(x, shape) -> np.ndarray:
    return np.broadcast_to(np.asarray(x, dtype=float), shape)


def hysteresis(p: np.ndarray, theta_out, band) -> np.ndarray:
    """``theta_out`` · ``band`` 는 스칼라 또는 ``p`` 와 브로드캐스트되는 날짜별 배열 (연도별이면 ``expand_yearly``)."""
    p = np.asarray(p, dtype=float)
    shape = np.broadcast_shapes(p.shape, np.shape(theta_out), np.shape(band))
    p = np.broadcast_to(p, shape)
    th = _broadcast_param(theta_out, shape)
    bd = _broadcast_param(band, shape)
    out = np.zeros(p.shape)
    state = np.zeros(p.shape[:-1], dtype=bool)
    for t in range(p.shape[-1]):
        pt = p[..., t]
        state = np.where(state, pt >= th[..., t], pt >= th[..., t] + bd[..., t])
        out[..., t] = state
    return out


def ev_band(m: np.ndarray, cost_bps: float, rf=0.0, kappa=1.0) -> np.ndarray:
    """기대수익 ``m`` (..., T) 의 밴드 규칙. ``rf`` 는 스칼라 또는 (T,) 기간 무위험 수익."""
    m = np.asarray(m, dtype=float)
    c = cost_bps * 1e-4
    rf_ = _broadcast_param(rf, m.shape)
    k = _broadcast_param(kappa, m.shape)
    out = np.zeros(m.shape)
    state = np.zeros(m.shape[:-1], dtype=bool)
    for t in range(m.shape[-1]):
        mt, lo, hi = m[..., t], rf_[..., t] - k[..., t] * c, rf_[..., t] + k[..., t] * c
        state = np.where(state, mt >= lo, mt > hi)
        out[..., t] = state
    return out


def ramp(p: np.ndarray, theta_low, width) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    shape = np.broadcast_shapes(p.shape, np.shape(theta_low), np.shape(width))
    p = np.broadcast_to(p, shape)
    th = _broadcast_param(theta_low, shape)
    w = _broadcast_param(width, shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        cont = np.clip((p - th) / w, 0.0, 1.0)
    return np.where(w > 0, cont, (p >= th).astype(float))


# ---------------------------------------------------------------------------
# P1-4 θ 선택 규칙
# ---------------------------------------------------------------------------

def smooth_axis(score: np.ndarray, w: int, axis: int = -1) -> np.ndarray:
    """``axis`` 방향 ±w 칸 이동평균 (경계는 있는 칸만 평균)."""
    if not w:
        return score
    score = np.moveaxis(score, axis, -1)
    K = score.shape[-1]
    cs = np.concatenate([np.zeros(score.shape[:-1] + (1,)), np.cumsum(score, axis=-1)], axis=-1)
    lo = np.clip(np.arange(K) - w, 0, K)
    hi = np.clip(np.arange(K) + w + 1, 0, K)
    out = (cs[..., hi] - cs[..., lo]) / (hi - lo)
    return np.moveaxis(out, -1, axis)


def select_params(scores: np.ndarray, first_index: int, lookback: int = 0, smooth: Optional[int] = None,
                  score_fn: Optional[Callable[[slice], np.ndarray]] = None) -> np.ndarray:
    """설정 격자의 연도별 점수 ``scores`` (S, G, Y) → 평가 연도마다 고른 설정 색인 (S, Y).

    평가 연도 k 의 점수는 k 이전 연도(``lookback`` > 0 이면 최근 ``lookback`` 년) 점수의 평균이다. ``score_fn(past)`` 를
    주면 그 값을 (S, G) 점수로 쓴다(pooled Sharpe 등). ``smooth`` = w 면 G 축(θ 축) ±w 칸 이동평균 후 고른다.
    동점이면 가장 앞쪽 설정(θ 오름차순이면 가장 낮은 θ). 첫 평가 연도는 ``first_index``."""
    S, G, Y = scores.shape
    sel = np.empty((S, Y), dtype=int)
    for k in range(Y):
        if k == 0:
            sel[:, 0] = first_index
            continue
        past = slice(max(0, k - lookback) if lookback else 0, k)
        score = score_fn(past) if score_fn is not None else scores[:, :, past].mean(axis=-1)
        if smooth:
            score = smooth_axis(score, smooth, axis=1)
        sel[:, k] = np.argmax(score, axis=1)
    return sel


def assemble(pos_grid: np.ndarray, sel: np.ndarray, year_pos: np.ndarray) -> np.ndarray:
    """설정별 비중 (S, G, T) 와 연도별 선택 (S, Y) → (S, T)."""
    S = pos_grid.shape[0]
    idx = sel[:, year_pos]                                     # (S, T)
    return np.take_along_axis(pos_grid, idx[:, None, :], axis=1)[:, 0, :]


def hedge(prob: np.ndarray, ret: np.ndarray, theta_grid: np.ndarray, eta, beta, gain: str = "log",
          cost_bps: float = 0.0, delay: int = 0, mv_lambda: float = 1.0, exec_kw: Optional[Dict] = None,
          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """θ 격자 전문가의 Hedge. ``prob`` (S, T), ``eta`` · ``beta`` 는 스칼라 또는 같은 길이 C 의 배열(설정 축).

    전문가 k 의 순수익 r_k,t 는 ``apply_execution`` (같은 비용 · 지연 · rf · 체결)으로 낸다. 이득 g = log(1 + r)
    (``gain="mv"`` 면 r − λr²), L_t = β·L_{t−1} + g_t, 가중치 w_t ∝ exp(η·L_{t−1}) (L_{−1} = 0, 평가 첫날 균등).
    돌려주는 값: 비중 (S, C, T), 유효 θ = Σ w θ (S, C, T), 가중치 (S, C, K, T)."""
    from scipy.signal import lfilter

    exec_kw = exec_kw or {}
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    beta = np.atleast_1d(np.asarray(beta, dtype=float))
    eta, beta = np.broadcast_arrays(eta, beta)
    S, T = prob.shape
    K = len(theta_grid)
    ind = (prob[:, None, :] >= theta_grid[None, :, None]).astype(float)            # (S, K, T)
    r, _, _ = apply_execution(ind, ret, cost_bps, delay, **exec_kw)                 # (S, K, T)
    g = np.log1p(r) if gain == "log" else r - mv_lambda * r * r
    C = len(eta)
    pos = np.empty((S, C, T))
    th = np.empty((S, C, T))
    weights = np.empty((S, C, K, T))
    for c in range(C):
        L = lfilter([1.0], [1.0, -beta[c]], g, axis=-1)                            # L_t (S, K, T)
        Lprev = np.concatenate([np.zeros((S, K, 1)), L[..., :-1]], axis=-1)        # L_{t−1}
        z = eta[c] * Lprev
        z -= z.max(axis=1, keepdims=True)
        w = np.exp(z)
        w /= w.sum(axis=1, keepdims=True)
        weights[:, c] = w
        pos[:, c] = (w * ind).sum(axis=1)
        th[:, c] = (w * theta_grid[None, :, None]).sum(axis=1)
    return pos, th, weights


def aci(prob: np.ndarray, theta0: np.ndarray, rho, gamma, year_starts_idx: Optional[np.ndarray] = None,
        reset_yearly: bool = True, lo: float = 0.0, hi: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """ACI 식 θ 추적. ``prob`` (..., T), ``theta0`` (..., T) 날짜별 초기 θ (매년 첫날 값을 쓴다), ``rho`` · ``gamma`` 는
    스칼라 또는 ``prob`` 앞쪽 축과 브로드캐스트되는 배열. 돌려주는 값: (비중, θ 경로)."""
    prob = np.asarray(prob, dtype=float)
    shape = prob.shape
    th0 = _broadcast_param(theta0, shape)
    rho_ = np.broadcast_to(np.asarray(rho, dtype=float), shape[:-1]) if np.ndim(rho) else float(rho)
    gam = np.broadcast_to(np.asarray(gamma, dtype=float), shape[:-1]) if np.ndim(gamma) else float(gamma)
    resets = set(year_starts_idx.tolist()) if (reset_yearly and year_starts_idx is not None) else {0}
    pos = np.zeros(shape)
    path = np.zeros(shape)
    theta = th0[..., 0].copy()
    for t in range(shape[-1]):
        if t in resets:
            theta = th0[..., t].copy()
        path[..., t] = theta
        long = prob[..., t] >= theta
        pos[..., t] = long
        theta = np.clip(theta + gam * (long.astype(float) - rho_), lo, hi)
    return pos, path


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------

@dataclass
class DecisionConfig:
    """P1 결정 계층 설정 (run_config.json 에 그대로 기록)."""
    rules: Tuple[str, ...] = ()
    calib: str = "none"
    decision_on: str = "seed"
    nested: bool = True                       # False 면 아래 fixed 값 하나
    lookback: int = 0
    plateau_w: int = 2
    hyst_bands: Tuple[float, ...] = (0.0, 0.01, 0.02, 0.03)
    hyst_spans: Tuple[int, ...] = (1, 3, 5)
    ev_kappas: Tuple[float, ...] = (1.0, 2.0)
    ramp_widths: Tuple[float, ...] = (0.0, 0.02, 0.05, 0.10)
    hedge_etas: Tuple[float, ...] = (10.0, 30.0, 100.0)
    hedge_betas: Tuple[float, ...] = (0.99, 0.996, 0.999)
    hedge_gain: str = "log"
    hedge_mv_lambda: float = 1.0
    aci_rhos: Tuple = (0.80, 0.85, 0.90, 0.95, "auto")
    aci_gammas: Tuple[float, ...] = (0.002, 0.005, 0.01)
    aci_reset_yearly: bool = True
    fixed: Dict = field(default_factory=lambda: {
        "plateau": {"w": 2}, "hysteresis": {"band": 0.02, "span": 3}, "ev_band": {"kappa": 1.0},
        "ramp": {"width": 0.05}, "hedge": {"eta": 30.0, "beta": 0.996}, "aci": {"rho": 0.9, "gamma": 0.005}})

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class RuleResult:
    pos: np.ndarray                 # (S', T) 실수 비중
    theta_path: np.ndarray          # (S', T) 유효 θ (없으면 NaN)
    n_configs: int                  # 시행 수에 넣는 설정 수
    selected: List[Dict]            # 평가 연도별 고른 설정 (시드 0)
    extra: Dict = field(default_factory=dict)


@dataclass
class RuleContext:
    """규칙 계산에 필요한 공통 값."""
    prob: np.ndarray                # 결정에 쓰는 p̂ (보정 후) (S', T)
    m: Optional[np.ndarray]         # 기대수익 m(p̂) (S', T) (ev_band)
    ret: np.ndarray
    theta: np.ndarray               # θ 격자
    update_sel: np.ndarray          # Update θ (S', Y)
    year: np.ndarray
    starts: np.ndarray
    year_pos: np.ndarray
    periods: int
    cost_bps: float
    delay: int
    exec_kw: Dict
    score: Callable[[np.ndarray], np.ndarray]   # 비중 (..., T) → 연도별 점수 (..., Y)


def _grid_select(ctx: RuleContext, pos_grid: np.ndarray, first_index: int, smooth: Optional[int] = None,
                 lookback: int = 0) -> np.ndarray:
    scores = ctx.score(pos_grid)                                # (S, G, Y)
    return select_params(scores, first_index, lookback, smooth)


def _selected(configs: Sequence[Dict], sel: np.ndarray, years: np.ndarray) -> List[Dict]:
    return [{"year": int(y), **configs[int(sel[0, k])]} for k, y in enumerate(years)]


def run_rule(name: str, ctx: RuleContext, cfg: DecisionConfig) -> RuleResult:
    """규칙 하나를 (중첩 선택 포함) 계산한다."""
    S, T = ctx.prob.shape
    years = ctx.year[ctx.starts]
    theta = ctx.theta
    K = len(theta)
    first50 = int(np.argmin(np.abs(theta - 0.5)))
    fx = cfg.fixed.get(name, {})

    if name == "plateau":
        w = cfg.plateau_w if cfg.nested else int(fx.get("w", cfg.plateau_w))
        pos_grid = (ctx.prob[:, None, :] >= theta[None, :, None]).astype(float)
        sel = _grid_select(ctx, pos_grid, first50, smooth=w, lookback=cfg.lookback)
        th = theta[sel][:, ctx.year_pos]
        return RuleResult(assemble(pos_grid, sel, ctx.year_pos), th, K,
                          _selected([{"theta": float(t), "w": w} for t in theta], sel, years))

    if name == "hysteresis":
        bands = cfg.hyst_bands if cfg.nested else (fx.get("band", 0.02),)
        spans = cfg.hyst_spans if cfg.nested else (fx.get("span", 3),)
        configs, blocks = [], []
        th_b = np.tile(theta, len(bands))[None, :, None]
        bd_b = np.repeat(np.asarray(bands, dtype=float), K)[None, :, None]
        for span in spans:
            ps_ = ema(ctx.prob, span)
            # θ 를 가장 빠른 축으로 두어 동점이면 낮은 θ · 작은 band · 짧은 span 이 앞선다
            blocks.append(hysteresis(ps_[:, None, :], th_b, bd_b))
            configs += [{"theta": float(t), "band": float(band), "span": int(span)} for band in bands for t in theta]
        pos_grid = np.concatenate(blocks, axis=1)
        first = next(i for i, c in enumerate(configs) if c["theta"] == theta[first50]
                     and c["band"] == bands[0] and c["span"] == spans[0])
        sel = _grid_select(ctx, pos_grid, first, lookback=cfg.lookback)
        th = np.array([c["theta"] for c in configs])[sel][:, ctx.year_pos]
        return RuleResult(assemble(pos_grid, sel, ctx.year_pos), th, len(configs), _selected(configs, sel, years))

    if name == "ev_band":
        if ctx.m is None:
            raise ValueError("ev_band needs m (return_map)")
        kappas = cfg.ev_kappas if cfg.nested else (fx.get("kappa", 1.0),)
        rf = ctx.exec_kw.get("rf", 0.0)
        pos_grid = np.stack([ev_band(ctx.m, ctx.cost_bps, rf, k) for k in kappas], axis=1)
        sel = _grid_select(ctx, pos_grid, 0, lookback=cfg.lookback)
        configs = [{"kappa": float(k)} for k in kappas]
        return RuleResult(assemble(pos_grid, sel, ctx.year_pos), np.full((S, T), np.nan), len(configs),
                          _selected(configs, sel, years))

    if name == "ramp":
        widths = cfg.ramp_widths if cfg.nested else (fx.get("width", 0.05),)
        pos_grid = np.concatenate([ramp(ctx.prob[:, None, :], theta[None, :, None], w) for w in widths], axis=1)
        configs = [{"theta": float(t), "width": float(w)} for w in widths for t in theta]
        first = next(i for i, c in enumerate(configs) if c["theta"] == theta[first50] and c["width"] == widths[0])
        sel = _grid_select(ctx, pos_grid, first, lookback=cfg.lookback)
        th = np.array([c["theta"] for c in configs])[sel][:, ctx.year_pos]
        return RuleResult(assemble(pos_grid, sel, ctx.year_pos), th, len(configs), _selected(configs, sel, years))

    if name == "hedge":
        if cfg.nested:
            pairs = list(itertools.product(cfg.hedge_etas, cfg.hedge_betas))
        else:
            pairs = [(fx.get("eta", 30.0), fx.get("beta", 0.996))]
        etas = np.array([p[0] for p in pairs])
        betas = np.array([p[1] for p in pairs])
        pos_grid, th_grid, w = hedge(ctx.prob, ctx.ret, theta, etas, betas, cfg.hedge_gain, ctx.cost_bps,
                                     ctx.delay, cfg.hedge_mv_lambda, ctx.exec_kw)
        configs = [{"eta": float(e), "beta": float(b)} for e, b in pairs]
        mid = next((i for i, c in enumerate(configs) if c["eta"] == 30.0 and c["beta"] == 0.996), 0)
        sel = _grid_select(ctx, pos_grid, mid, lookback=cfg.lookback)
        # 연말 가중치 스냅샷 (시드 0, 고른 설정)
        ends = np.r_[ctx.starts[1:], T] - 1
        snap = {int(y): w[0, sel[0, k], :, ends[k]].tolist() for k, y in enumerate(years)}
        return RuleResult(assemble(pos_grid, sel, ctx.year_pos), assemble(th_grid, sel, ctx.year_pos),
                          len(configs), _selected(configs, sel, years), {"year_end_weights": snap})

    if name == "aci":
        rhos = cfg.aci_rhos if cfg.nested else (fx.get("rho", 0.9),)
        gammas = cfg.aci_gammas if cfg.nested else (fx.get("gamma", 0.005),)
        th0 = ctx.update_sel[:, ctx.year_pos]                                   # (S, T)
        auto = _auto_rho(ctx)                                                   # (S, T) 그해 목표 롱 비율
        configs, blocks, paths = [], [], []
        for rho in rhos:
            r_ = auto if rho == "auto" else np.full((S, T), float(rho))
            for g in gammas:
                pos, path = aci(ctx.prob, th0, 0.0, 0.0, ctx.starts, cfg.aci_reset_yearly) if g == 0 else \
                    _aci_varrho(ctx.prob, th0, r_, g, ctx.starts, cfg.aci_reset_yearly)
                blocks.append(pos[:, None, :])
                paths.append(path[:, None, :])
                configs.append({"rho": rho if rho == "auto" else float(rho), "gamma": float(g)})
        pos_grid = np.concatenate(blocks, axis=1)
        path_grid = np.concatenate(paths, axis=1)
        first = next((i for i, c in enumerate(configs) if c["rho"] == 0.9 and c["gamma"] == 0.005), 0)
        sel = _grid_select(ctx, pos_grid, first, lookback=cfg.lookback)
        return RuleResult(assemble(pos_grid, sel, ctx.year_pos), assemble(path_grid, sel, ctx.year_pos),
                          len(configs), _selected(configs, sel, years))

    raise ValueError(f"unknown decision rule {name!r}; choose from {DECISION_RULES}")


def _auto_rho(ctx: RuleContext) -> np.ndarray:
    """평가 연도 Y 의 목표 롱 비율 = Y 이전 평가 연도 예측에서 그해 Update θ 의 롱 비율 (첫해 0.9)."""
    S, T = ctx.prob.shape
    out = np.full((S, T), 0.9)
    years = ctx.year[ctx.starts]
    for k in range(1, len(years)):
        past = ctx.year < years[k]
        cur = ctx.year == years[k]
        frac = (ctx.prob[:, past] >= ctx.update_sel[:, k][:, None]).mean(axis=1)
        out[:, cur] = frac[:, None]
    return out


def _aci_varrho(prob, th0, rho_t, gamma, starts, reset_yearly, lo=0.0, hi=0.5):
    """날짜별 ρ 를 받는 aci (auto ρ 용)."""
    S, T = prob.shape
    resets = set(starts.tolist()) if reset_yearly else {0}
    pos = np.zeros((S, T))
    path = np.zeros((S, T))
    theta = th0[:, 0].copy()
    for t in range(T):
        if t in resets:
            theta = th0[:, t].copy()
        path[:, t] = theta
        long = prob[:, t] >= theta
        pos[:, t] = long
        theta = np.clip(theta + gamma * (long - rho_t[:, t]), lo, hi)
    return pos, path


def run_rule_by_seed(name: str, ctx: RuleContext, cfg: DecisionConfig) -> RuleResult:
    """시드마다 따로 계산해 메모리를 줄인다(설정 격자가 큰 hysteresis · ramp)."""
    from dataclasses import replace

    parts = []
    for s in range(ctx.prob.shape[0]):
        sub = replace(ctx, prob=ctx.prob[s:s + 1], m=None if ctx.m is None else ctx.m[s:s + 1],
                      update_sel=ctx.update_sel[s:s + 1])
        parts.append(run_rule(name, sub, cfg))
    extra = parts[0].extra
    return RuleResult(np.concatenate([p.pos for p in parts]), np.concatenate([p.theta_path for p in parts]),
                      parts[0].n_configs, parts[0].selected, extra)
