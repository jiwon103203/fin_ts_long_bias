#!/usr/bin/env python
"""P1 · P3 실행 결과를 results/upgrade_p1_p3/ 로 모은다 (UPGRADE S10-5).

    python scripts/summarize_upgrade.py --p1 out/p1_matrix --p3 out/reweight --out results/upgrade_p1_p3

P1 매트릭스(run_p1_matrix.sh)와 P3 러너(run_reweight.py)의 결과 폴더에서 판정 표와 핵심 숫자를 뽑아 summary.md 를 쓰고,
커밋할 만한 크기의 표 · 그림만 복사한다(수익 경로 · 학습 캐시는 복사하지 않는다).
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from long_bias.report import _fmt, _md_table  # noqa: E402

MAIN = "5bp/next_close"
SCEN = ["0bp/close", "5bp/next_close", "5bp/next_open"]
RULES = ["Update", "plateau", "hysteresis", "ev_band", "ramp", "hedge", "aci", "50%", "B&H"]


def _pct(x):
    return "" if pd.isna(x) else f"{x * 100:+.0f}%"


def p1_section(p1: str):
    dec = pd.read_csv(os.path.join(p1, "decision_summary.csv"))
    ver = pd.read_csv(os.path.join(p1, "p1_verdict.csv"))
    dec = dec[dec["strategy"] != "Best"]
    out = ["## P1 결정 계층", "",
           f"9개 자산(G7 ETF 7개 + ^KS11 + ^KQ11), 일 · 주 · 월, paper · ti, 시드 20, 재학습 없음(저장된 예측만 사용). "
           f"판정 시나리오는 비용 5bp · 다음 종가 체결({MAIN}).", "",
           "### 판정 (가이드 '판정 기준' 1)", "",
           "채택 = 현행 Update 대비 전체 구간 Sharpe 가 높은 자산 ≥ 6/9, 연간 회전율 30% 이상 감소, 9개 자산 공동 정상 블록 "
           "부트스트랩의 평균 Sharpe 차이 95% 구간 하한 > 0. DSR ≥ 0.95 는 자산 수.", ""]
    v = ver[~ver["strategy"].isin(["50%", "B&H"])].copy()
    v["Sharpe↑ 자산"] = v["n_better_vs_Update"].astype(str) + "/" + v["n_assets"].astype(str)
    v["회전율 변화"] = (-v["turnover_cut"]).map(_pct)
    v["평균 ΔSharpe [95%]"] = v.apply(lambda r: f"{r['mean_sharpe_diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", axis=1)
    v["DSR≥0.95"] = v["n_dsr_ge_95"].astype(str)
    v["채택"] = v["adopt"].map({True: "예", False: "아니오"})
    out.append(_md_table(v[["freq", "feature_set", "strategy", "Sharpe↑ 자산", "회전율 변화", "평균 ΔSharpe [95%]",
                            "DSR≥0.95", "채택"]]))
    bh = ver[ver["strategy"] == "B&H"][["freq", "feature_set", "n_better_vs_Update", "mean_sharpe_diff", "ci_lo", "ci_hi"]]
    out += ["", "참고: 같은 시나리오에서 B&H 가 Update 보다 Sharpe 가 높은 자산 수와 평균 차이", "",
            _md_table(bh.assign(**{"B&H − Update [95%]": bh.apply(
                lambda r: f"{r['mean_sharpe_diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", axis=1)})
                      [["freq", "feature_set", "n_better_vs_Update", "B&H − Update [95%]"]])]
    for freq in ("D", "W", "M"):
        sub = dec[dec["freq"] == freq]
        if sub.empty:
            continue
        piv = sub.pivot_table(index=["feature_set", "strategy"], columns="scenario", values="sharpe_full", aggfunc="mean")
        trn = sub.pivot_table(index=["feature_set", "strategy"], columns="scenario", values="trades_per_year", aggfunc="mean")
        rows = []
        for (fs, st) in piv.index:
            if st not in RULES:
                continue
            row = {"features": fs, "strategy": st}
            for sc in SCEN:
                if sc in piv.columns:
                    row[f"Sharpe {sc}"] = _fmt(piv.loc[(fs, st), sc], 3)
            for sc in SCEN:
                if sc in trn.columns:
                    row[f"회전율 {sc}"] = _fmt(trn.loc[(fs, st), sc], 1)
            rows.append(row)
        rows.sort(key=lambda r: (r["features"], RULES.index(r["strategy"])))
        out += ["", f"### {freq}: 시나리오별 자산 평균 (전체 구간 Sharpe, 연간 회전율)", "", _md_table(pd.DataFrame(rows))]
    k = dec[(dec["ticker"] == "^KQ11") & (dec["freq"] == "D") & (dec["feature_set"] == "ti")
            & dec["strategy"].isin(["B&H", "Update", "plateau", "hedge"])]
    if len(k):
        k = k.assign(**{"B&H 대비 ΔSharpe [95%], p": k.apply(
            lambda r: "" if pd.isna(r["bh_diff"]) else f"{r['bh_diff']:+.3f} [{r['bh_lo']:+.3f}, {r['bh_hi']:+.3f}], p={r['bh_p']:.3f}",
            axis=1)})
        out += ["", "### KOSDAQ 일간 ti (가이드 '판정 기준' 5)", "",
                _md_table(k[["scenario", "strategy", "avg_sharpe", "sharpe_full", "trades_per_year", "dsr",
                             "B&H 대비 ΔSharpe [95%], p"]].round(3))]
    return out, dec, ver


def p3_section(p3: str):
    dec = pd.read_csv(os.path.join(p3, "decision_summary.csv"))
    ver = pd.read_csv(os.path.join(p3, "p3_verdict.csv"))
    wsd = pd.read_csv(os.path.join(p3, "segment_weight_sd.csv")) if os.path.exists(os.path.join(p3, "segment_weight_sd.csv")) else pd.DataFrame()
    out = ["", "## P3 DDG-DA 학습 샘플 재가중", "",
           "9개 자산 일간, paper · ti, 시드 5. 변형: rr_y(현행 연 1회), rr_m(월 1회), gfexp_m(월 1회 + 반감기 2·4·7년 중첩 선택), "
           "ddgda_qlib(월 조각 · H 30 · IC), ddgda_lite(분기 조각 · H 8 · MSE). 모든 변형은 평가 행이 같고 같은 P1 결정 계층을 쓴다.",
           "", "### 판정 (가이드 '판정 기준' 2 · 3, 주 시나리오)", "",
           "채택 = 같은 결정 규칙(Update · P1 규칙)에서 DDG 변형의 자산 평균 Sharpe 가 rr_m 과 gfexp_m 을 모두 넘고, 기간별 "
           "조각 가중치 표준편차 중앙값 ≥ 0.05 (점추정 기준, 가이드 문구 그대로). 구간은 9개 자산 공동 블록 부트스트랩의 평균 "
           "Sharpe 차이 95% 구간, '구간>0' 은 두 구간 하한이 모두 0 초과, 'DSR≥0.95' 는 자산 수.", ""]
    v = ver[~ver["strategy"].isin(["B&H", "Best"]) & ~ver["strategy"].astype(str).str.endswith("%")].copy()
    v["Sharpe (DDG / rr_y / rr_m / gfexp_m)"] = v.apply(
        lambda r: f"{r['sharpe']:.3f} / {r['rr_y_sharpe']:.3f} / {r['rr_m_sharpe']:.3f} / {r['gfexp_m_sharpe']:.3f}", axis=1)
    for ref in ("rr_m", "gfexp_m"):
        v[f"vs {ref} [95%]"] = v.apply(lambda r: f"{r[f'vs_{ref}_diff']:+.3f} [{r[f'vs_{ref}_lo']:+.3f}, {r[f'vs_{ref}_hi']:+.3f}]", axis=1)
    v["가중치 sd"] = v["weight_sd_median"].map(lambda x: _fmt(x, 3))
    v["채택"] = v["adopt"].map({True: "예", False: "아니오"})
    cols = ["feature_set", "strategy", "variant", "Sharpe (DDG / rr_y / rr_m / gfexp_m)", "vs rr_m [95%]",
            "vs gfexp_m [95%]", "가중치 sd"]
    if "ci_excludes_0" in v:
        v["구간>0"] = v["ci_excludes_0"].map({True: "예", False: "아니오"})
        v["DSR≥0.95"] = v["n_dsr_ge_95"].astype(int).astype(str) + "/" + v["n_assets"].astype(int).astype(str)
        cols += ["구간>0", "DSR≥0.95"]
    out.append(_md_table(v[cols + ["채택"]]))
    ad = v[v["adopt"]]
    sig = v[v["adopt"] & v.get("ci_excludes_0", False)] if "ci_excludes_0" in v else ad
    out += ["", f"점추정 채택 {len(ad)} 건, 그중 두 부트스트랩 구간이 모두 0 을 넘는 것 {len(sig)} 건. "
            f"DDG 변형 결정 규칙 행 중 DSR ≥ 0.95 인 자산-행: {int(v['n_dsr_ge_95'].sum()) if 'n_dsr_ge_95' in v else 'n/a'} 개."]
    k = dec[(dec["ticker"] == "^KQ11") & (dec["freq"] == "D") & (dec["feature_set"] == "ti")
            & (dec["strategy"].isin(["B&H", "Update"]))]
    if len(k):
        k = k.pivot_table(index=["scenario", "variant"], columns="strategy", values=["sharpe_full", "dsr"])
        k.columns = [f"{b} {a}" for a, b in k.columns]
        out += ["", "### KOSDAQ 일간 ti (가이드 '판정 기준' 5, 변형별)", "",
                _md_table(k.map(lambda x: _fmt(x, 3)).reset_index())]
    d = dec[dec["strategy"] != "Best"]
    for fs in ("paper", "ti"):
        sub = d[d["feature_set"] == fs]
        if sub.empty:
            continue
        for sc in SCEN:
            s2 = sub[sub["scenario"] == sc]
            if s2.empty:
                continue
            piv = s2.pivot_table(index="strategy", columns="variant", values="sharpe_full", aggfunc="mean")
            piv = piv.reindex([r for r in RULES if r in piv.index])
            cols = [c for c in ("rr_y", "rr_m", "gfexp_m", "ddgda_qlib", "ddgda_lite") if c in piv.columns]
            out += ["", f"### 일간 · {fs} · {sc}: 변형 × 규칙 자산 평균 Sharpe", "",
                    _md_table(piv[cols].map(lambda x: _fmt(x, 3)).reset_index())]
    if len(wsd):
        w = wsd.groupby(["variant", "feature_set"])["weight_sd"].describe()[["mean", "50%", "min", "max"]]
        out += ["", "### 조각 가중치 표준편차 (기간별)", "", _md_table(w.map(lambda x: _fmt(x, 3)).reset_index())]
    return out, dec, ver


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--p1", default="out/p1_matrix")
    p.add_argument("--p3", default="out/reweight")
    p.add_argument("--out", default="results/upgrade_p1_p3")
    p.add_argument("--header", default=None, help="summary.md 맨 앞에 붙일 markdown 파일")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    lines = ["# P1 · P3 업그레이드 결과", "",
             "구현 기록과 결정 사항은 `docs/UPGRADE_LOG.md`, 재현 명령은 README 의 'P1 · P3 업그레이드' 절에 있다.", "",
             "## 기본 실행 재현성", "",
             "새 옵션 없이 돌린 결과는 작업 전 코드(ac83231)와 바이트 단위로 같다. 같은 가격 캐시 · 학습 캐시로 9개 자산 × "
             "D · W · M × paper · ti × 시드 20 기본 실행과 `--cost-bps 5 --delay 1` 실행을 두 코드로 돌려 summary.csv · "
             "threshold_curve.csv · yearly.csv · update_thresholds.csv · improvement.csv 가 모두 같음을 확인했다(cmp). "
             "테스트로는 합성 데이터 회귀(항상)와 SPY · ^KS11 회귀(`LONG_BIAS_REAL_REGRESSION=1`)가 rtol 1e-10 으로 지킨다.", "",
             "커밋된 `results/long_bias/` 와 비교하면 B&H 는 모든 행이 같고(같은 가격 데이터), 모델 전략의 avg_sharpe 는 "
             "평균 0.01 (최대 0.08) 다르다. README 에 적힌 Yahoo 수정주가 재다운로드 차이 때문이다.", ""]
    if a.header and os.path.exists(a.header):
        lines += open(a.header, encoding="utf-8").read().splitlines() + [""]
    if os.path.exists(os.path.join(a.p1, "decision_summary.csv")):
        l1, *_ = p1_section(a.p1)
        lines += l1
        d1 = os.path.join(a.out, "p1")
        os.makedirs(d1, exist_ok=True)
        for f in ("summary.md", "decision_summary.csv", "p1_verdict.csv", "run_config.json", "summary.csv"):
            if os.path.exists(os.path.join(a.p1, f)):
                shutil.copy(os.path.join(a.p1, f), os.path.join(d1, f))
        for f in glob.glob(os.path.join(a.p1, "theta_path_*.png")):
            shutil.copy(f, d1)
    if os.path.exists(os.path.join(a.p3, "decision_summary.csv")):
        l3, *_ = p3_section(a.p3)
        lines += l3
        d3 = os.path.join(a.out, "p3")
        os.makedirs(d3, exist_ok=True)
        for f in ("summary.md", "decision_summary.csv", "p3_verdict.csv", "p1_verdict.csv", "run_config.json",
                  "segment_weight_sd.csv", "gfexp_half_life.csv", "timings.json"):
            if os.path.exists(os.path.join(a.p3, f)):
                shutil.copy(os.path.join(a.p3, f), os.path.join(d3, f))
        for f in glob.glob(os.path.join(a.p3, "*.png")) + glob.glob(os.path.join(a.p3, "meta_*.json")):
            shutil.copy(f, d3)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(a.out, "summary.md"))


if __name__ == "__main__":
    main()
