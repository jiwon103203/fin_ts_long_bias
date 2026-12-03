"""결과 표 · 그림 · summary.md."""

from __future__ import annotations

import os
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .data import FREQ_NAMES, LABELS

STRATEGIES = ("B&H", "50%", "Update", "Best")
STRATEGY_LABELS = {"B&H": "B&H (θ=0%)", "50%": "Symmetric (θ=50%)", "Update": "Update", "Best": "Ex-post best θ"}

# 논문 Table 3 (일간, 논문 특징 4개): (평균 수익배수, 평균 Sharpe), Best 는 (수익, Sharpe, θ)
PAPER_TABLE3 = {
    "SPY": {"50%": (1.1180, 1.0892), "B&H": (1.1469, 1.1903), "Update": (1.1436, 1.1941), "Best": (1.1566, 1.2440, 0.34)},
    "EWJ": {"50%": (1.0577, 0.6037), "B&H": (1.0689, 0.5408), "Update": (1.0768, 0.6345), "Best": (1.0820, 0.6813, 0.42)},
    "EWU": {"50%": (1.0903, 0.8059), "B&H": (1.0641, 0.6032), "Update": (1.1110, 0.8763), "Best": (1.1148, 0.8911, 0.43)},
    "EWG": {"50%": (1.1045, 0.7373), "B&H": (1.0786, 0.5749), "Update": (1.1102, 0.7355), "Best": (1.1162, 0.7797, 0.46)},
    "EWQ": {"50%": (1.0784, 0.6822), "B&H": (1.0831, 0.6065), "Update": (1.0898, 0.6360), "Best": (1.1090, 0.7211, 0.36)},
    "EWC": {"50%": (1.0820, 0.5754), "B&H": (1.0720, 0.5721), "Update": (1.0751, 0.5582), "Best": (1.0860, 0.6078, 0.48)},
    "EWI": {"50%": (1.0258, 0.2967), "B&H": (1.0818, 0.5751), "Update": (1.0616, 0.4761), "Best": (1.0818, 0.5751, 0.00)},
}


def label(ticker: str) -> str:
    return f"{ticker} ({LABELS[ticker]})" if ticker in LABELS else ticker


# ---------------------------------------------------------------------------
# 표
# ---------------------------------------------------------------------------

def improvement_table(summary: pd.DataFrame) -> pd.DataFrame:
    """논문 Table 4: 업데이트 전략 Sharpe 의 개선율 (U - X) / |X|."""
    sh = summary.pivot_table(index=["freq", "feature_set", "ticker"], columns="strategy", values="avg_sharpe")
    out = pd.DataFrame({"vs_50": (sh["Update"] - sh["50%"]) / sh["50%"].abs(),
                        "vs_bh": (sh["Update"] - sh["B&H"]) / sh["B&H"].abs(),
                        "best_vs_50": (sh["Best"] - sh["50%"]) / sh["50%"].abs(),
                        "best_vs_bh": (sh["Best"] - sh["B&H"]) / sh["B&H"].abs()})
    return out.reset_index()


def paper_check(summary: pd.DataFrame) -> pd.DataFrame:
    """일간 · 논문 특징 결과를 논문 Table 3 와 나란히 둔다."""
    rows = []
    sub = summary[(summary["freq"] == "D") & (summary["feature_set"] == "paper")]
    for _, r in sub.iterrows():
        ref = PAPER_TABLE3.get(r["ticker"], {}).get(r["strategy"])
        if ref is None:
            continue
        paper_theta = ref[2] if len(ref) > 2 else {"50%": 0.5, "B&H": 0.0}.get(r["strategy"], np.nan)
        rows.append({"ticker": r["ticker"], "strategy": r["strategy"],
                     "theta": r["theta"], "paper_theta": paper_theta,
                     "return": r["avg_return"], "paper_return": ref[0],
                     "sharpe": r["avg_sharpe"], "paper_sharpe": ref[1]})
    return pd.DataFrame(rows)


def feature_set_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    """같은 (주기, 자산, 전략)에서 ti − paper Sharpe."""
    sh = summary.pivot_table(index=["freq", "ticker", "strategy"], columns="feature_set", values="avg_sharpe")
    if {"paper", "ti"} <= set(sh.columns):
        sh["diff"] = sh["ti"] - sh["paper"]
    return sh.reset_index()


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _grid(n: int):
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    return rows, cols


def plot_sharpe_by_threshold(curves: pd.DataFrame, summary: pd.DataFrame, tickers: Sequence[str], title: str,
                             path: str) -> None:
    """논문 Fig. 2: θ 50% → 0% 막대 + B&H + Update. 50% · 사후 최적 · B&H · Update 는 빨간 테두리."""
    plt = _plt()
    from matplotlib import cm, colors
    rows, cols = _grid(len(tickers))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 3.6 * rows), squeeze=False)
    for ax, t in zip(axes.flat, tickers):
        c = curves[curves["ticker"] == t].sort_values("theta", ascending=False)
        s = summary[summary["ticker"] == t].set_index("strategy")
        vals = np.r_[c["avg_sharpe"].to_numpy(), s.loc["B&H", "avg_sharpe"], s.loc["Update", "avg_sharpe"]]
        names = [f"{v * 100:.0f}" for v in c["theta"]] + ["B&H", "Upd"]
        norm = colors.Normalize(vmin=np.nanmin(vals), vmax=np.nanmax(vals) if np.nanmax(vals) > np.nanmin(vals) else np.nanmin(vals) + 1e-9)
        bars = ax.bar(range(len(vals)), vals, color=cm.viridis(norm(vals)), width=0.8)
        best_theta = s.loc["Best", "theta"]
        mark = [0, len(vals) - 2, len(vals) - 1,
                int(np.argmin(np.abs(c["theta"].to_numpy() - best_theta)))]
        for i in set(mark):
            bars[i].set_edgecolor("red")
            bars[i].set_linewidth(1.6)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([n if (i % 10 == 0 or i >= len(vals) - 2) else "" for i, n in enumerate(names)],
                           fontsize=7, rotation=90)
        lo = min(0.0, np.nanmin(vals))
        ax.set_ylim(lo, np.nanmax(vals) * 1.1 if np.nanmax(vals) > 0 else 0.1)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(f"{label(t)}  best θ={best_theta * 100:.0f}%", fontsize=9)
        ax.set_xlabel("threshold θ (%)", fontsize=8)
        ax.set_ylabel("avg annual Sharpe", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes.flat[len(tickers):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_equity(equities: Dict[str, pd.DataFrame], summary: pd.DataFrame, tickers: Sequence[str], title: str,
                path: str) -> None:
    """논문 slide 11: 평가 연도를 이어 붙인 누적 수익배수 (시드 평균). 가는 선 = θ 격자."""
    plt = _plt()
    from matplotlib import cm
    rows, cols = _grid(len(tickers))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 3.8 * rows), squeeze=False)
    for ax, t in zip(axes.flat, tickers):
        eq = equities[t]
        s = summary[summary["ticker"] == t].set_index("strategy")
        for c in (c for c in eq.columns if c.startswith("theta=")):
            ax.plot(eq.index, eq[c], color=cm.viridis(min(float(c[6:]) / 0.5, 1.0)), lw=0.4, alpha=0.5)
        best = f"theta={s.loc['Best', 'theta']:.2f}"
        ax.plot(eq.index, eq["50%"], color="gold", lw=1.4, label="θ=50%")
        if best in eq:
            ax.plot(eq.index, eq[best], color="green", lw=1.4, label=f"best θ={float(best[6:]) * 100:.0f}%")
        ax.plot(eq.index, eq["B&H"], color="black", lw=1.6, label="B&H")
        ax.plot(eq.index, eq["Update"], color="red", lw=1.6, label="Update")
        ax.set_title(label(t), fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    for ax in axes.flat[len(tickers):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_strategy_bars(summary: pd.DataFrame, freq: str, tickers: Sequence[str], path: str) -> None:
    """논문 slide 13–14: 자산별 전략 Sharpe. 특징 묶음마다 한 줄."""
    plt = _plt()
    sets = [fs for fs in ("paper", "ti") if fs in set(summary["feature_set"])]
    fig, axes = plt.subplots(len(sets), 1, figsize=(max(8, 1.3 * len(tickers)), 3.4 * len(sets)), squeeze=False)
    palette = {"B&H": "#2e7d32", "50%": "#1f5f8b", "Update": "#d62728", "Best": "#f5b48a"}
    w = 0.2
    for ax, fs in zip(axes[:, 0], sets):
        sub = summary[(summary["freq"] == freq) & (summary["feature_set"] == fs)].set_index(["ticker", "strategy"])
        x = np.arange(len(tickers))
        for i, st in enumerate(STRATEGIES):
            vals = [sub.loc[(t, st), "avg_sharpe"] if (t, st) in sub.index else np.nan for t in tickers]
            ax.bar(x + (i - 1.5) * w, vals, w, label=STRATEGY_LABELS[st], color=palette[st])
        ax.set_xticks(x)
        ax.set_xticklabels(tickers)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_ylabel("avg annual Sharpe")
        ax.set_title(f"{FREQ_NAMES[freq]} · features = {fs}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# summary.md
# ---------------------------------------------------------------------------

def _fmt(v, nd=3):
    return "" if pd.isna(v) else f"{v:.{nd}f}"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def strategy_table(summary: pd.DataFrame, freq: str, feature_set: str) -> pd.DataFrame:
    sub = summary[(summary["freq"] == freq) & (summary["feature_set"] == feature_set)]
    rows = []
    for t, g in sub.groupby("ticker", sort=False):
        g = g.set_index("strategy")
        row = {"asset": t, "years": f"{g['first_year'].iloc[0]}–{g['last_year'].iloc[0]}"}
        for st in STRATEGIES:
            row[f"{st} ret/Sharpe"] = f"{_fmt(g.loc[st, 'avg_return'], 4)} / {_fmt(g.loc[st, 'avg_sharpe'])}"
        row["best θ"] = f"{g.loc['Best', 'theta'] * 100:.0f}%"
        row["Update θ avg"] = f"{g.loc['Update', 'theta'] * 100:.1f}%"
        row["Update MDD / B&H MDD"] = f"{g.loc['Update', 'mdd'] * 100:.1f}% / {g.loc['B&H', 'mdd'] * 100:.1f}%"
        rows.append(row)
    return pd.DataFrame(rows)


def noise_filter_table(curve: pd.DataFrame, summary: pd.DataFrame, freq: str, feature_set: str) -> pd.DataFrame:
    """논문 slide 15 · 27: θ = 50% 와 사후 최적 θ 에서 예측 하락 기간의 평균 수익률 · 연간 하락 신호 수 · 정확도."""
    rows = []
    sub = curve[(curve["freq"] == freq) & (curve["feature_set"] == feature_set)]
    best = summary[(summary["freq"] == freq) & (summary["feature_set"] == feature_set)
                   & (summary["strategy"] == "Best")].set_index("ticker")["theta"]
    for t, g in sub.groupby("ticker", sort=False):
        g = g.set_index(g["theta"].round(6))
        b = round(float(best.get(t, np.nan)), 6)
        row = {"asset": t, "best θ": f"{b * 100:.0f}%"}
        for name, th in (("50%", 0.5), ("best", b)):
            if th in g.index:
                r = g.loc[th]
                row[f"down ret ({name})"] = "" if pd.isna(r["ret_down"]) else f"{r['ret_down'] * 100:+.3f}%"
                row[f"up ret ({name})"] = "" if pd.isna(r["ret_up"]) else f"{r['ret_up'] * 100:+.3f}%"
                row[f"down/yr ({name})"] = f"{r['down_per_year']:.1f}"
                row[f"acc ({name})"] = f"{r['accuracy']:.3f}"
        row["B&H acc"] = f"{g.loc[0.0, 'accuracy']:.3f}" if 0.0 in g.index else ""
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary(path: str, summary: pd.DataFrame, improvement: pd.DataFrame, check: pd.DataFrame,
                  config: Dict, freqs: Sequence[str], feature_sets: Sequence[str],
                  curve: pd.DataFrame | None = None) -> None:
    out: List[str] = ["# 롱 바이어스 전략 결과", ""]
    out.append("설정: " + ", ".join(f"`{k}={v}`" for k, v in config.items()))
    out.append("")
    out.append("ret = 평가 연도별 최종 수익배수의 평균, Sharpe = 평가 연도별 연율화 Sharpe 의 평균 (논문 Table 3 방식, "
               "연도 · 시드 평균). Best = 평가구간 전체에서 사후에 고른 θ (낙관적). Update = 이전 평가 연도들에서 고른 θ.")
    for freq in freqs:
        out += ["", f"## {FREQ_NAMES[freq]} ({freq})"]
        for fs in feature_sets:
            tab = strategy_table(summary, freq, fs)
            if len(tab):
                out += ["", f"### features = {fs}", "", _md_table(tab)]
        imp = improvement[improvement["freq"] == freq]
        if len(imp):
            piv = imp.pivot_table(index="ticker", columns="feature_set", values=["vs_50", "vs_bh"], sort=False)
            piv.columns = [f"Update vs {'50%' if a == 'vs_50' else 'B&H'} ({b})" for a, b in piv.columns]
            piv = piv.map(lambda v: "" if pd.isna(v) else f"{v * 100:+.1f}%").reset_index()
            out += ["", "### 업데이트 전략 Sharpe 개선율 (논문 Table 4)", "", _md_table(piv)]
        if set(feature_sets) >= {"paper", "ti"}:
            sh = summary[summary["freq"] == freq].pivot_table(index="ticker", columns=["strategy", "feature_set"],
                                                              values="avg_sharpe", sort=False)
            rows = []
            for t in sh.index:
                row = {"asset": t}
                for st in STRATEGIES:
                    if (st, "paper") in sh.columns and (st, "ti") in sh.columns:
                        row[st] = f"{_fmt(sh.loc[t, (st, 'paper')])} → {_fmt(sh.loc[t, (st, 'ti')])}"
                rows.append(row)
            out += ["", "### 기술지표 추가 효과 (Sharpe: paper → ti)", "", _md_table(pd.DataFrame(rows))]
        if curve is not None:
            for fs in feature_sets:
                tab = noise_filter_table(curve, summary, freq, fs)
                if len(tab):
                    out += ["", f"### 예측 하락 기간의 평균 수익률 (features = {fs}, 논문 slide 15 · 27)", "",
                            "down ret = p̂ < θ 인 기간(현금)의 평균 수익률, up ret = p̂ ≥ θ 인 기간. "
                            "θ = 50% 의 down ret 이 양수면 약한 하락 신호가 잡음이라는 뜻이다. "
                            "acc = 방향 정확도, B&H acc = 상승 기간 비율.", "", _md_table(tab)]
    if len(check):
        c = check.copy()
        c["θ"] = c.apply(lambda r: f"{r['theta'] * 100:.1f}%" + ("" if pd.isna(r["paper_theta"])
                                                                   else f" ({r['paper_theta'] * 100:.0f}%)"), axis=1)
        c["return (paper)"] = c.apply(lambda r: f"{r['return']:.4f} ({r['paper_return']:.4f})", axis=1)
        c["Sharpe (paper)"] = c.apply(lambda r: f"{r['sharpe']:.3f} ({r['paper_sharpe']:.3f})", axis=1)
        out += ["", "## 논문 Table 3 과 비교 (일간, 논문 특징)", "",
                "B&H 는 모델과 무관해 데이터 · 성과 정의 확인용이다. 나머지는 LightGBM 학습 결과라 시드 · 라이브러리 버전에 따라 다를 수 있다.",
                "", _md_table(c[["ticker", "strategy", "θ", "return (paper)", "Sharpe (paper)"]])]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
