"""임계값 전략 · 업데이트 전략 · 성과 (논문 Sec. 3, 5).

포지션: 매 기간 p̂ ≥ θ 이면 자산 전부 보유, 아니면 전부 현금(수익률 0). θ = 50% 가 대칭 임계값 전략, θ = 0% 가
B&H, 0% < θ < 50% 가 롱 바이어스 전략이다. 기본 체결은 논문처럼 t 시점 종가에 p̂_{t+1} 로 정하고 t+1 수익률을 받는다
(``delay`` = 0, 비용 0). ``delay`` = k 면 포지션이 k 기간 늦게 잡히고, ``cost_bps`` 는 비중 변화 1당 비용이다.

성과 (논문 Table 3 방식)
    avg_return   평가 연도마다 최종 수익배수 Π(1+r) 를 구해 연도 · 시드 평균
    avg_sharpe   평가 연도마다 연율화 Sharpe = 평균 / 표준편차(ddof=1) · √(연 기간 수) 를 구해 연도 · 시드 평균
                 (무위험금리 0, 한 해 내내 현금이라 표준편차가 0 이면 0)
    cagr, vol, sharpe_full, mdd   평가 연도를 이어 붙인 전체 구간 값 (시드 평균)

업데이트 전략 (논문 Sec. 3.3): 평가 연도 Y 의 θ 는 그 전 평가 연도들(표본 밖 예측)에서 Sharpe 가 가장 높았던 θ 다.
    ``update_metric`` = mean   과거 연도별 Sharpe 의 평균 (avg_sharpe 와 같은 기준)
                      = pooled 과거 연도를 이어 붙인 수익률의 Sharpe
    ``update_lookback`` = 0 이면 모든 과거 평가 연도(누적), k 면 최근 k 년. 첫 평가 연도는 ``update_first`` (50%).
    동점이면 가장 낮은 θ (롱 바이어스가 가장 강한 쪽). 시드마다 따로 고른다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from . import execution as _execution
from .predict import PredictionSet

UPDATE_METRICS = ("mean", "pooled")


def theta_grid(lo: float = 0.0, hi: float = 0.5, step: float = 0.01) -> np.ndarray:
    """오름차순 θ 격자 (비율). 기본 0%, 1%, …, 50%."""
    n = int(round((hi - lo) / step))
    return np.round(lo + step * np.arange(n + 1), 10)


def year_starts(year: np.ndarray) -> np.ndarray:
    """정렬된 연도 배열에서 각 연도가 시작하는 위치."""
    return np.r_[0, np.flatnonzero(np.diff(year)) + 1]


def apply_execution(pos: np.ndarray, ret: np.ndarray, cost_bps: float = 0.0, delay: int = 0, **kw):
    """신호 ``pos`` (..., T) → (전략 수익률, 실제 보유 비중, 회전율). 평가 시작 전에는 현금.

    ``execution.apply_execution`` 의 얇은 래퍼 (rf · 체결 시점 옵션은 그대로 넘긴다)."""
    return _execution.apply_execution(pos, ret, cost_bps, delay, **kw)


def _sharpe(mean, sd, periods):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = mean / sd * np.sqrt(periods)
    return np.where(np.isfinite(out) & (sd > 1e-12), out, 0.0)


def yearly_stats(r: np.ndarray, starts: np.ndarray, periods: int) -> Dict[str, np.ndarray]:
    """r (..., T) → 연도별 (..., Y): factor, sharpe 와 pooled 계산용 합계 s1, s2, n."""
    n = np.diff(np.r_[starts, r.shape[-1]]).astype(float)
    s1 = np.add.reduceat(r, starts, axis=-1)
    s2 = np.add.reduceat(r * r, starts, axis=-1)
    factor = np.exp(np.add.reduceat(np.log1p(r), starts, axis=-1))
    mean = s1 / n
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(n > 1, (s2 - n * mean ** 2) / (n - 1), 0.0)
    sd = np.sqrt(np.clip(var, 0.0, None))
    return {"factor": factor, "sharpe": _sharpe(mean, sd, periods), "s1": s1, "s2": s2,
            "n": np.broadcast_to(n, s1.shape)}


def chained_stats(r: np.ndarray, periods: int, n_years: int) -> Dict[str, np.ndarray]:
    """평가 연도를 이어 붙인 전체 구간: final, cagr, vol, sharpe_full, mdd (마지막 축 T 를 줄인다)."""
    logc = np.cumsum(np.log1p(r), axis=-1)
    eq = np.exp(logc)
    peak = np.maximum(np.maximum.accumulate(eq, axis=-1), 1.0)
    sd = r.std(axis=-1, ddof=1) if r.shape[-1] > 1 else np.zeros(r.shape[:-1])
    final = eq[..., -1]
    return {"final": final, "cagr": final ** (1.0 / max(n_years, 1)) - 1.0, "vol": sd * np.sqrt(periods),
            "sharpe_full": _sharpe(r.mean(axis=-1), sd, periods), "mdd": (eq / peak - 1.0).min(axis=-1),
            "equity": eq}


def select_update_thresholds(ys: Dict[str, np.ndarray], theta: np.ndarray, periods: int, first: float = 0.5,
                             lookback: int = 0, metric: str = "mean") -> np.ndarray:
    """``ys`` 는 θ 격자 전략의 연도별 성과 (S, K, Y). 돌려주는 값은 시드 × 평가 연도의 θ (S, Y)."""
    if metric not in UPDATE_METRICS:
        raise ValueError(f"update metric must be one of {UPDATE_METRICS}, got {metric!r}")
    from .decision import select_params

    def pooled(past):
        s1, s2, n = (ys[c][:, :, past].sum(axis=-1) for c in ("s1", "s2", "n"))
        mean = s1 / n
        sd = np.sqrt(np.clip((s2 - n * mean ** 2) / np.maximum(n - 1, 1), 0.0, None))
        return _sharpe(mean, sd, periods)

    idx = select_params(ys["sharpe"], 0, lookback, score_fn=pooled if metric == "pooled" else None)
    sel = theta[idx].astype(float)  # θ 오름차순 → 동점이면 가장 낮은 θ
    sel[:, 0] = first
    return sel


def exec_kwargs(ps: PredictionSet, exec_mode: str = "close", use_rf: bool = False) -> Dict:
    """``apply_execution`` 에 넘길 rf · 체결 인자. 기본(close, rf 없음)이면 빈 dict → 기존 계산과 같다."""
    kw: Dict = {}
    if use_rf and ps.rf is not None:
        kw["rf"] = ps.rf
    if exec_mode != "close":
        kw["exec_mode"] = exec_mode
        if exec_mode == "next_open":
            if ps.ret_on is None:
                raise ValueError(f"{ps.ticker}: exec_mode=next_open 인데 시가 데이터가 없습니다")
            kw["ret_on"], kw["ret_id"] = ps.ret_on, ps.ret_id
    return kw


def _metrics(pos: np.ndarray, ps: PredictionSet, starts: np.ndarray, periods: int, cost_bps: float, delay: int,
             **kw) -> Dict[str, np.ndarray]:
    """신호 ``pos`` (..., T) 하나 묶음의 모든 지표. 앞쪽 축은 그대로 둔다.

    ``kw`` = ``exec_kwargs`` (rf, exec_mode, ret_on, ret_id). rf 가 있으면 Sharpe 는 초과수익(r − rf)으로 낸다.
    비중이 실수면 accuracy 는 비중 ≥ 0.5 를 상승 예측으로 본다(0/1 신호는 기존과 같다)."""
    r, held, turn = apply_execution(pos, ps.ret, cost_bps, delay, **kw)
    ys = yearly_stats(r, starts, periods)
    ch = chained_stats(r, periods, len(starts))
    rf = kw.get("rf")
    if rf is not None:
        ex = r - rf
        yx = yearly_stats(ex, starts, periods)
        ys.update({"sharpe": yx["sharpe"], "s1": yx["s1"], "s2": yx["s2"]})
        ch["sharpe_full"] = chained_stats(ex, periods, len(starts))["sharpe_full"]
    up = pos.astype(bool) if pos.dtype == bool else pos >= 0.5
    return {**{f"y_{k}": v for k, v in ys.items()}, **ch,
            "avg_return": ys["factor"].mean(-1), "avg_sharpe": ys["sharpe"].mean(-1),
            "accuracy": (up == (ps.y == 1)).mean(-1), "frac_long": held.mean(-1),
            "sum_up": (up * ps.ret).sum(-1), "sum_down": (~up * ps.ret).sum(-1),
            "n_up": up.sum(-1), "n_down": (~up).sum(-1),
            "trades_per_year": turn.sum(-1) / len(starts), "r": r,
            "y_turnover": np.add.reduceat(turn, starts, axis=-1)}


CURVE_COLS = ("avg_return", "avg_sharpe", "cagr", "vol", "sharpe_full", "mdd", "accuracy", "frac_long",
              "trades_per_year")


@dataclass
class Evaluation:
    curve: pd.DataFrame          # θ 마다 (시드 평균)
    summary: pd.DataFrame        # 50% · B&H · Update · Best θ (사후 최적)
    yearly: pd.DataFrame         # 평가 연도 × 전략 (시드 평균)
    update_theta: pd.DataFrame   # 시드 × 평가 연도
    equity: pd.DataFrame         # 날짜 × (theta=0.00 … theta=0.50, 50%, B&H, Update), 누적 수익배수 (시드 평균)
    # UPGRADE P1-3 · P1-4: strategies 를 줬을 때만
    returns: Optional[pd.DataFrame] = None       # 날짜 × 전략, 기간 수익 (시드 평균 포트폴리오)
    excess: Optional[pd.DataFrame] = None        # 같은 표의 초과수익 (rf 가 없으면 returns 와 같음)
    theta_yearly: Optional[pd.DataFrame] = None  # 전략 × 평가 연도: 평균 θ, 회전율
    rule_info: Optional[Dict] = None             # 전략 → {n_configs, selected, extra}
    calibration: Optional[pd.DataFrame] = None   # 보정 품질 (calibration_report)


def evaluate(ps: PredictionSet, theta: np.ndarray, periods: int, cost_bps: float = 0.0, delay: int = 0,
             update_first: float = 0.5, update_lookback: int = 0, update_metric: str = "mean",
             exec_mode: str = "close", use_rf: bool = False, strategies: Optional[Sequence[str]] = None,
             decision=None) -> Evaluation:
    """θ 격자 · 50% · B&H · Update · Best 를 평가한다. ``strategies`` (``decision.DECISION_RULES`` 중) 를 주면 P1 결정
    규칙을 summary · yearly · equity 에 행으로 붙이고, 수익 경로 · θ 경로 · 설정 수를 함께 돌려준다(``decision`` =
    ``DecisionConfig``). 주지 않으면 기존과 같다."""
    S, T = ps.prob.shape
    kw = exec_kwargs(ps, exec_mode, use_rf)
    starts = year_starts(ps.year)
    years = ps.year[starts]

    # θ 격자: 시드마다 (K, T) 로 계산해 메모리를 줄인다.
    per_seed = [_metrics(ps.prob[s][None, :] >= theta[:, None], ps, starts, periods, cost_bps, delay, **kw)
                for s in range(S)]
    grid = {k: np.stack([m[k] for m in per_seed]) for k in per_seed[0]}  # (S, K, ...)
    ys = {k[2:]: v for k, v in grid.items() if k.startswith("y_")}

    # 예측 상승 · 하락일의 평균 수익률은 시드를 합쳐(표본 가중) 낸다 (논문 slide 15 · 27). 하락 신호가 없으면 NaN.
    n_up, n_down = grid["n_up"].sum(0), grid["n_down"].sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        curve = pd.DataFrame({"theta": theta, **{c: grid[c].mean(0) for c in CURVE_COLS},
                              "ret_up": np.where(n_up > 0, grid["sum_up"].sum(0) / n_up, np.nan),
                              "ret_down": np.where(n_down > 0, grid["sum_down"].sum(0) / n_down, np.nan),
                              "down_per_year": grid["n_down"].mean(0) / len(starts)})
    best_k = int(np.argmax(curve["avg_sharpe"].to_numpy()))  # 동점이면 가장 낮은 θ

    sel = select_update_thresholds(ys, theta, periods, update_first, update_lookback, update_metric)
    year_pos = np.searchsorted(years, ps.year)
    named = {
        "50%": ps.prob >= 0.5,
        "B&H": np.ones((S, T), dtype=bool),
        "Update": ps.prob >= sel[:, year_pos],
    }
    m = {name: _metrics(pos, ps, starts, periods, cost_bps, delay, **kw) for name, pos in named.items()}
    m["Best"] = {k: v[:, best_k] for k, v in grid.items()}
    thetas = {"50%": 0.5, "B&H": 0.0, "Update": float(sel.mean()), "Best": float(theta[best_k])}

    rows, yearly = [], []
    for name, mm in m.items():
        row = {"strategy": name, "theta": thetas[name], **{c: float(mm[c].mean()) for c in CURVE_COLS}}
        rows.append(row)
        yearly.append(pd.DataFrame({"year": years, "strategy": name, "return": mm["y_factor"].mean(0),
                                    "sharpe": mm["y_sharpe"].mean(0),
                                    "theta": sel.mean(0) if name == "Update" else thetas[name]}))
    summary = pd.DataFrame(rows)
    summary["n_years"] = len(years)
    summary["first_year"], summary["last_year"] = int(years[0]), int(years[-1])

    eq = {f"theta={t:.2f}": grid["equity"][:, k].mean(0) for k, t in enumerate(theta)}
    eq.update({name: m[name]["equity"].mean(0) for name in ("50%", "B&H", "Update")})
    ev = Evaluation(
        curve=curve, summary=summary, yearly=pd.concat(yearly, ignore_index=True),
        update_theta=pd.DataFrame(sel, index=pd.Index(range(S), name="seed"), columns=years),
        equity=pd.DataFrame(eq, index=ps.dates))
    if strategies is None:
        return ev
    return _evaluate_rules(ev, ps, theta, periods, cost_bps, delay, kw, starts, years, year_pos, sel, m, named,
                           list(strategies), decision, update_lookback)


def _evaluate_rules(ev, ps, theta, periods, cost_bps, delay, kw, starts, years, year_pos, sel, m, named,
                    strategies, decision, update_lookback) -> Evaluation:
    from .calibration import calibrate, calibration_report
    from .decision import DecisionConfig, RuleContext, run_rule_by_seed, select_params

    dec = decision or DecisionConfig(rules=tuple(strategies), lookback=update_lookback)
    S, T = ps.prob.shape
    rf = kw.get("rf")

    def score(pos):
        r, _, _ = apply_execution(pos, ps.ret, cost_bps, delay, **kw)
        if rf is not None:
            r = r - rf
        return yearly_stats(r, starts, periods)["sharpe"]

    p_dec = calibrate(ps, dec.calib, on=dec.decision_on)
    m_ret = calibrate(ps, "return_map", on=dec.decision_on) if "ev_band" in strategies else None
    # 결정용 p̂ 에서 다시 고른 Update θ (ACI 초기값). 보정 · seedmean 이 없으면 기존 Update θ 와 같다.
    first50 = int(np.argmin(np.abs(theta - 0.5)))
    if dec.calib == "none" and dec.decision_on == "seed":
        upd = sel
    else:
        sc = np.stack([score((p_dec[s][None, :] >= theta[:, None]).astype(float)) for s in range(p_dec.shape[0])])
        upd = theta[select_params(sc, first50, dec.lookback)]
        upd[:, 0] = sel[0, 0]
    ctx = RuleContext(prob=p_dec, m=m_ret, ret=ps.ret, theta=theta, update_sel=upd, year=ps.year, starts=starts,
                      year_pos=year_pos, periods=periods, cost_bps=cost_bps, delay=delay, exec_kw=kw, score=score)

    info = {"50%": {"n_configs": 1}, "B&H": {"n_configs": 1},
            "Update": {"n_configs": len(theta), "selected": [{"year": int(y), "theta": float(sel[0, k])}
                                                            for k, y in enumerate(years)]}}
    paths = {"50%": np.full((S, T), 0.5), "B&H": np.zeros((S, T)), "Update": sel[:, year_pos]}
    rows, yearly, eq = [], [ev.yearly], dict()
    for name in strategies:
        res = run_rule_by_seed(name, ctx, dec)
        mm = _metrics(res.pos, ps, starts, periods, cost_bps, delay, **kw)
        m[name] = mm
        paths[name] = res.theta_path
        info[name] = {"n_configs": res.n_configs, "selected": res.selected, **res.extra}
        th_mean = float(np.nanmean(res.theta_path)) if np.isfinite(res.theta_path).any() else np.nan
        rows.append({"strategy": name, "theta": th_mean, **{c: float(mm[c].mean()) for c in CURVE_COLS}})
        yearly.append(pd.DataFrame({"year": years, "strategy": name, "return": mm["y_factor"].mean(0),
                                    "sharpe": mm["y_sharpe"].mean(0), "theta": _yearly_mean(res.theta_path, starts).mean(0)}))
        eq[name] = mm["equity"].mean(0)
    summary = ev.summary
    if rows:
        add = pd.DataFrame(rows)
        add["n_years"] = len(years)
        add["first_year"], add["last_year"] = int(years[0]), int(years[-1])
        summary = pd.concat([summary, add], ignore_index=True)
    summary["n_configs"] = summary["strategy"].map(lambda n: info.get(n, {}).get("n_configs", len(theta)))
    th_sd, th_rows = {}, []
    for name, path in paths.items():
        ym = _yearly_mean(path, starts)                                        # (S', Y)
        th_sd[name] = float(np.nanmean(np.nanstd(ym, axis=1, ddof=0))) if np.isfinite(ym).any() else np.nan
        turn_y = m[name]["y_turnover"].mean(0)
        for k, y in enumerate(years):
            th_rows.append({"strategy": name, "year": int(y),
                            "theta": float(np.nanmean(ym[:, k])) if np.isfinite(ym[:, k]).any() else np.nan,
                            "turnover": float(turn_y[k])})
    summary["theta_sd"] = summary["strategy"].map(th_sd)
    th_df = pd.DataFrame(th_rows)
    ret_cols = {name: m[name]["r"].mean(0) for name in list(named) + strategies}
    rets = pd.DataFrame(ret_cols, index=ps.dates)
    excess = rets.sub(rf, axis=0) if rf is not None else rets
    ev.summary = summary
    ev.yearly = pd.concat(yearly, ignore_index=True)
    ev.equity = pd.concat([ev.equity, pd.DataFrame(eq, index=ps.dates)], axis=1)
    ev.returns, ev.excess, ev.theta_yearly, ev.rule_info = rets, excess, th_df, info
    ev.calibration = calibration_report(ps, p_dec, dec.calib)
    return ev


def _yearly_mean(path: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """(S, T) → 연도별 평균 (S, Y), NaN 은 무시."""
    T = path.shape[-1]
    ends = np.r_[starts[1:], T]
    with np.errstate(invalid="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.stack([np.nanmean(path[:, a:b], axis=1) for a, b in zip(starts, ends)], axis=1)
