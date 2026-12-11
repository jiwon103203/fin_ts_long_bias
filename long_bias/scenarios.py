"""실행 시나리오별 평가 · 시행 기록 · DSR · 부트스트랩 (UPGRADE P1-5).

시나리오 = (비용 bp, 체결). 가이드의 주 판정 시나리오는 (5bp, next_close), 참고는 (0bp, close) · (5bp, next_open).
``evaluate_scenarios`` 는 PredictionSet 마다 시나리오별로 ``strategy.evaluate`` 를 돌려 결정 규칙까지 평가하고,
평가한 모든 조합을 ``trials.jsonl`` 에 남긴 뒤 DSR(시행 수 = 같은 주기 · 특징 묶음의 고유 설정 수)과
B&H · Update 대비 블록 부트스트랩 구간을 붙인 표를 만든다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .data import PERIODS_PER_YEAR
from .decision import DecisionConfig
from .stats import (MEAN_BLOCK, append_trials, deflated_sharpe, n_trials, read_trials, stationary_bootstrap_diff)
from .strategy import Evaluation, evaluate

logger = logging.getLogger(__name__)

DEFAULT_SCENARIOS = "0:close,5:next_close,5:next_open"
MAIN_SCENARIO = (5.0, "next_close")


@dataclass(frozen=True)
class Scenario:
    cost_bps: float
    exec_mode: str
    delay: int = 0

    @property
    def name(self) -> str:
        return f"{self.cost_bps:g}bp/{self.exec_mode}" + (f"+d{self.delay}" if self.delay else "")


def parse_scenarios(spec: Optional[str], delay: int = 0) -> List[Scenario]:
    """``"0:close,5:next_close,5:next_open"`` → [Scenario, ...]."""
    if not spec:
        return []
    out = []
    for part in spec.split(","):
        c, _, e = part.strip().partition(":")
        out.append(Scenario(float(c), e or "close", delay))
    return out


def evaluate_scenarios(preds, theta: np.ndarray, scenarios: Sequence[Scenario], decision: DecisionConfig,
                       update_first: float = 0.5, update_lookback: int = 0, update_metric: str = "mean",
                       use_rf: bool = False, variant: str = "rr_y", n_boot: int = 2000,
                       trials_path: Optional[str] = None) -> Tuple[Dict, Dict[str, pd.DataFrame]]:
    """돌려주는 값: ({(ps 색인, 시나리오 이름): Evaluation}, 표 묶음 dict)."""
    evs: Dict = {}
    rows, rets, thetas, infos, cals, trials = [], [], [], [], [], []
    for i, ps in enumerate(preds):
        periods = PERIODS_PER_YEAR[ps.freq]
        for sc in scenarios:
            if sc.exec_mode == "next_open" and ps.ret_on is None:
                logger.warning("%s %s: 시가가 없어 %s 시나리오를 건너뜁니다", ps.ticker, ps.freq, sc.name)
                continue
            ev = evaluate(ps, theta, periods, cost_bps=sc.cost_bps, delay=sc.delay, update_first=update_first,
                          update_lookback=update_lookback, update_metric=update_metric, exec_mode=sc.exec_mode,
                          use_rf=use_rf, strategies=list(decision.rules), decision=decision)
            evs[(i, sc.name)] = ev
            key = {"variant": variant, "scenario": sc.name, "cost_bps": sc.cost_bps, "delay": sc.delay,
                   "exec": sc.exec_mode, "freq": ps.freq, "feature_set": ps.feature_set, "ticker": ps.ticker}
            s = ev.summary.copy()
            for k, v in key.items():
                s[k] = v
            rows.append(s)
            r = ev.excess.reset_index(names="date").melt(id_vars="date", var_name="strategy", value_name="excess")
            r["ret"] = ev.returns.reset_index(names="date").melt(id_vars="date", value_name="r")["r"].to_numpy()
            for k, v in key.items():
                r[k] = v
            rets.append(r)
            t = ev.theta_yearly.copy()
            for k, v in key.items():
                t[k] = v
            thetas.append(t)
            infos.append({**key, "rules": ev.rule_info})
            if ev.calibration is not None and len(ev.calibration):
                cals.append(ev.calibration.assign(variant=variant, scenario=sc.name))
            for _, row in ev.summary.iterrows():
                if row["strategy"] == "Best":
                    n_cfg = len(theta)
                else:
                    n_cfg = int(row.get("n_configs", 1))
                trials.append({"ticker": ps.ticker, "freq": ps.freq, "feature_set": ps.feature_set,
                               "variant": variant, "strategy": row["strategy"], "calib": decision.calib,
                               "decision_on": decision.decision_on, "cost_bps": sc.cost_bps, "delay": sc.delay,
                               "exec": sc.exec_mode, "n_configs": n_cfg,
                               "avg_sharpe": float(row["avg_sharpe"]), "sharpe_full": float(row["sharpe_full"])})
    if trials_path:
        append_trials(trials_path, trials)
        tri = read_trials(trials_path)
    else:
        tri = pd.DataFrame(trials)

    summary = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    returns = pd.concat(rets, ignore_index=True) if rets else pd.DataFrame()
    summary = _add_dsr_and_bootstrap(summary, returns, tri, n_boot)
    tables = {"decision_summary": summary, "strategy_returns": returns,
              "theta_yearly": pd.concat(thetas, ignore_index=True) if thetas else pd.DataFrame(),
              "calibration_report": pd.concat(cals, ignore_index=True) if cals else pd.DataFrame(),
              "rule_info": infos}
    return evs, tables


def _add_dsr_and_bootstrap(summary: pd.DataFrame, returns: pd.DataFrame, trials: pd.DataFrame, n_boot: int
                           ) -> pd.DataFrame:
    if summary.empty:
        return summary
    out = summary.copy()
    for c in ("dsr", "sr0", "n_trials", "bh_diff", "bh_lo", "bh_hi", "bh_p", "upd_diff", "upd_lo", "upd_hi", "upd_p"):
        out[c] = np.nan
    gkeys = ["variant", "scenario", "freq", "feature_set", "ticker"]
    for (variant, scen, freq, fs, tk), g in out.groupby(gkeys, sort=False):
        periods = PERIODS_PER_YEAR[freq]
        N = n_trials(trials, freq, fs)
        # 시행 간 기간 Sharpe 분산: 같은 자산 · 주기 · 특징 묶음의 모든 시행 행
        tr = trials[(trials["freq"] == freq) & (trials["feature_set"] == fs) & (trials["ticker"] == tk)] \
            if not trials.empty else pd.DataFrame()
        V = trial_sharpe_var(tr, periods)
        sub = returns[(returns["variant"] == variant) & (returns["scenario"] == scen) & (returns["freq"] == freq)
                      & (returns["feature_set"] == fs) & (returns["ticker"] == tk)]
        piv = sub.pivot(index="date", columns="strategy", values="excess")
        for idx, row in g.iterrows():
            st = row["strategy"]
            if st not in piv.columns:
                continue
            d = deflated_sharpe(piv[st].to_numpy(), N, V)
            out.loc[idx, ["dsr", "sr0", "n_trials"]] = [d["dsr"], d["sr0"], N]
            for ref, pre in (("B&H", "bh"), ("Update", "upd")):
                if st == ref or ref not in piv.columns:
                    continue
                b = stationary_bootstrap_diff(piv[st].to_numpy(), piv[ref].to_numpy(), MEAN_BLOCK[freq], n_boot,
                                              seed=0, periods=periods)
                out.loc[idx, [f"{pre}_diff", f"{pre}_lo", f"{pre}_hi", f"{pre}_p"]] = [b["diff"], b["lo"], b["hi"], b["p"]]
    return out


def trial_sharpe_var(tr: pd.DataFrame, periods: float) -> float:
    """시행 간 기간 Sharpe 분산. 성과가 없는 시행 행(예: 반감기 선택처럼 시행 수만 더하는 행)의 NaN 은 뺀다:
    NaN 이 섞이면 분산이 NaN → SR0 = 0 이 되어 DSR 이 부풀려진다."""
    if tr is None or tr.empty or "sharpe_full" not in tr:
        return 0.0
    srs = tr["sharpe_full"].to_numpy(float) / np.sqrt(periods)
    srs = srs[np.isfinite(srs)]
    return float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0


def refresh_dsr(summary: pd.DataFrame, returns: pd.DataFrame, trials: pd.DataFrame) -> pd.DataFrame:
    """DSR · SR0 · 시행 수만 주어진 (최종) 시행 기록으로 다시 계산한다. 여러 변형을 차례로 평가하면 앞 변형은 그때까지의
    시행 수만 보므로, 모든 행을 같은 시행 기록 기준으로 맞출 때 쓴다. 부트스트랩 열은 건드리지 않는다."""
    if summary.empty:
        return summary
    out = summary.copy()
    gkeys = ["variant", "scenario", "freq", "feature_set", "ticker"]
    for (variant, scen, freq, fs, tk), g in out.groupby(gkeys, sort=False):
        periods = PERIODS_PER_YEAR[freq]
        N = n_trials(trials, freq, fs)
        tr = trials[(trials["freq"] == freq) & (trials["feature_set"] == fs) & (trials["ticker"] == tk)] \
            if not trials.empty else pd.DataFrame()
        V = trial_sharpe_var(tr, periods)
        sub = returns[(returns["variant"] == variant) & (returns["scenario"] == scen) & (returns["freq"] == freq)
                      & (returns["feature_set"] == fs) & (returns["ticker"] == tk)]
        piv = sub.pivot(index="date", columns="strategy", values="excess")
        for idx, row in g.iterrows():
            if row["strategy"] not in piv.columns:
                continue
            d = deflated_sharpe(piv[row["strategy"]].to_numpy(), N, V)
            out.loc[idx, ["dsr", "sr0", "n_trials"]] = [d["dsr"], d["sr0"], N]
    return out


# ---------------------------------------------------------------------------
# 판정 (가이드 '판정 기준')
# ---------------------------------------------------------------------------

def p1_verdict(summary: pd.DataFrame, returns: pd.DataFrame, scenario: str = "5bp/next_close",
               baseline: str = "Update", n_boot: int = 2000, sharpe_col: str = "sharpe_full") -> pd.DataFrame:
    """규칙마다: baseline 대비 Sharpe 가 높은 자산 수 / 회전율 감소율 / 자산 공동 블록 부트스트랩 평균 Sharpe 차이 구간 /
    DSR ≥ 0.95 자산 수. 채택 = 자산 ⅔ 이상 · 회전율 30% 이상 감소 · 구간 하한 > 0."""
    rows = []
    s = summary[summary["scenario"] == scenario]
    r = returns[returns["scenario"] == scenario]
    for (variant, freq, fs), g in s.groupby(["variant", "freq", "feature_set"], sort=False):
        piv = g.pivot_table(index="ticker", columns="strategy", values=sharpe_col)
        trn = g.pivot_table(index="ticker", columns="strategy", values="trades_per_year")
        dsr = g.pivot_table(index="ticker", columns="strategy", values="dsr")
        rr = r[(r["variant"] == variant) & (r["freq"] == freq) & (r["feature_set"] == fs)]
        wide = rr.pivot_table(index="date", columns=["strategy", "ticker"], values="excess")
        tickers = list(piv.index)
        for st in piv.columns:
            if st in ("Best", baseline):
                continue
            better = int((piv[st] > piv[baseline]).sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                cut = float(1 - trn[st].sum() / trn[baseline].sum()) if trn[baseline].sum() > 0 else np.nan
            a = np.stack([wide[(st, t)].to_numpy() for t in tickers]) if (st, tickers[0]) in wide else None
            b = np.stack([wide[(baseline, t)].to_numpy() for t in tickers])
            if a is not None:
                bt = stationary_bootstrap_diff(a, b, MEAN_BLOCK[freq], n_boot, 0, PERIODS_PER_YEAR[freq])
                lo, hi, md = (bt["mean_lo"], bt["mean_hi"], bt["mean_diff"]) if len(tickers) > 1 else \
                    (bt["lo"], bt["hi"], bt["diff"])
            else:
                lo = hi = md = np.nan
            need = int(np.ceil(len(tickers) * 2 / 3))
            ok = better >= need and cut >= 0.30 and lo > 0
            rows.append({"variant": variant, "freq": freq, "feature_set": fs, "strategy": st,
                         "n_assets": len(tickers), f"n_better_vs_{baseline}": better,
                         "turnover_cut": cut, "mean_sharpe_diff": md, "ci_lo": lo, "ci_hi": hi,
                         "n_dsr_ge_95": int((dsr[st] >= 0.95).sum()) if st in dsr else 0, "adopt": ok})
    return pd.DataFrame(rows)
