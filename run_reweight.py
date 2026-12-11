#!/usr/bin/env python
"""P3 실험 러너 (UPGRADE P3-4): 학습 샘플 재가중 변형을 같은 P1 결정 계층 위에서 비교한다.

변형
    rr_y        연 1회 재학습, 균등 가중 (현행)
    rr_m        월 1회 재학습, 균등 가중
    gfexp_m     월 1회 재학습, 지수 망각 반감기 {2, 4, 7} 년 중첩 선택
    ddgda_qlib  configs/reweight_qlib.json (조각 = 월, H = 30, IC 손실, 월 재학습)
    ddgda_lite  configs/reweight_lite.json (조각 = 분기, H = 8, MSE 손실, 분기 재학습)

선택 변형 (``--variants`` 로만 켠다; 기본 실행에는 들어가지 않는다)
    metail_m    연 1회 기본 모델 + 월마다 최신 조각으로 증분 적응 (MetaDA 논문 Table 2 의 MetaIL)
    metada_m    metail_m + 과제 추론 모듈이 고른 과거 조각 h* 를 적응 데이터에 더함 (configs/metada.json)

    python run_reweight.py                                   # 9개 자산, 일간, paper · ti, 시드 5
    python run_reweight.py --smoke                           # 자산 2개, 평가 2015–2017, 시드 2 (10분 안)
    python run_reweight.py --variants rr_m,ddgda_lite --feature-sets paper --seeds 20
    python run_reweight.py --variants rr_y,rr_m,gfexp_m,ddgda_qlib,ddgda_lite,metail_m,metada_m   # MetaDA 비교

판정(가이드 '판정 기준' 2 · 3): 같은 결정 규칙에서 DDG 변형이 rr_m 과 gfexp_m 을 모두 넘어야 채택, 기간별 조각 가중치의
표준편차가 0.05 미만이면 사실상 균등 가중이라 DDG 효과로 해석하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

from long_bias.data import PERIODS_PER_YEAR, UNIVERSES, load_prices, resample
from long_bias.decision import DECISION_RULES, DecisionConfig
from long_bias.features import FEATURE_SETS, make_dataset
from long_bias.predict import WindowConfig, evaluation_years, run_rolling
from long_bias.report import _fmt, _md_table
from long_bias.reweight.baselines import select_half_life
from long_bias.reweight.ddgda import DDGDAConfig, DDGDAProvider
from long_bias.schedule import GFExp
from long_bias.scenarios import (MAIN_SCENARIO, Scenario, evaluate_scenarios, p1_verdict, parse_scenarios,
                                  refresh_dsr)
from long_bias.stats import MEAN_BLOCK, read_trials, stationary_bootstrap_diff
from long_bias.strategy import theta_grid

logger = logging.getLogger("long_bias")
VARIANTS = ("rr_y", "rr_m", "gfexp_m", "ddgda_qlib", "ddgda_lite")
METADA_VARIANTS = ("metail_m", "metada_m")          # 옵션으로만 (기본 --variants 에는 없음)
ALL_VARIANTS = VARIANTS + METADA_VARIANTS


def _csv(s, cast=str):
    return [cast(x.strip()) for x in s.split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", type=_csv, default=list(VARIANTS))
    p.add_argument("--universe", choices=sorted(UNIVERSES), default="all")
    p.add_argument("--tickers", type=_csv, default=None)
    p.add_argument("--meta-only", type=_csv, default=[],
                   help="패널(메타 학습)에만 넣는 자산, 예 EWA,EWH,EWL (평가 · 다운스트림 학습 제외)")
    p.add_argument("--freqs", type=lambda s: _csv(s.upper()), default=["D"], help="P3 는 일간만 (기본 D)")
    p.add_argument("--feature-sets", type=_csv, default=list(FEATURE_SETS))
    p.add_argument("--ti-windows", type=lambda s: _csv(s, int), default=[5, 20])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--train-years", type=int, default=14)
    p.add_argument("--test-start", type=int, default=2011)
    p.add_argument("--test-end", type=int, default=2025)
    p.add_argument("--n-estimators", type=int, default=None)
    p.add_argument("--gfexp-half-lives", type=lambda s: _csv(s, float), default=[2.0, 4.0, 7.0])
    p.add_argument("--configs-dir", default="configs")
    p.add_argument("--metada-config", default=None,
                   help="MetaDA 설정 json (기본 CONFIGS_DIR/metada.json). metail_m 은 같은 설정에서 과거 조각만 끈다")
    p.add_argument("--device", default="auto", help="DDG-DA 메타 계산 장치: auto | cpu | cuda")
    p.add_argument("--decision-rules", type=_csv, default=list(DECISION_RULES))
    p.add_argument("--scenarios", default="0:close,5:next_close,5:next_open")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="out/reweight")
    p.add_argument("--cache-dir", default=None, help="LightGBM 학습 캐시 (기본 OUT/cache)")
    p.add_argument("--n-jobs", type=int, default=os.cpu_count() or 1)
    p.add_argument("--smoke", action="store_true", help="자산 2개 (SPY, ^KS11), 평가 2015–2017, 시드 2, 나무 200")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--resummarize", action="store_true",
                   help="학습 · 평가 없이 --out 의 저장 결과(decision_summary, strategy_returns, trials.jsonl, ...)로 "
                        "DSR · 판정 · summary.md 만 다시 만든다")
    p.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args(argv)
    bad = [v for v in a.variants if v not in ALL_VARIANTS]
    if bad:
        p.error(f"--variants 는 {ALL_VARIANTS} 중에서: {bad}")
    if a.smoke:
        a.tickers = a.tickers or ["SPY", "^KS11"]
        a.test_start, a.test_end, a.seeds = 2015, 2017, min(a.seeds, 2)
        a.n_estimators = a.n_estimators or 200
        a.n_boot = min(a.n_boot, 200)
    return a


def build_jobs(specs, freqs, feature_sets, ti_windows, data_dir, test_end):
    jobs = []
    data_end = pd.Timestamp(test_end, 12, 31)
    for spec in specs:
        name, daily = load_prices(spec, data_dir)
        daily = daily[daily.index <= data_end]
        for freq in freqs:
            bars = resample(daily, freq)
            for fs in feature_sets:
                ds, cols = make_dataset(bars, fs, ti_windows)
                jobs.append({"ticker": name, "freq": freq, "feature_set": fs, "ds": ds, "cols": cols,
                             "data_start": daily.index[0]})
    return jobs


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if a.resummarize:
        return resummarize(a.out, a.n_boot)
    os.makedirs(a.out, exist_ok=True)
    tickers = a.tickers or UNIVERSES[a.universe]
    lgbm = {} if a.n_estimators is None else {"n_estimators": a.n_estimators}
    cfg = WindowConfig(train_years=a.train_years, test_start=a.test_start, test_end=a.test_end, n_seeds=a.seeds)
    if lgbm:
        cfg = WindowConfig(**{**cfg.__dict__, "lgbm": {**cfg.lgbm, **lgbm}})
    theta = theta_grid()
    cache = a.cache_dir or os.path.join(a.out, "cache")
    decision = DecisionConfig(rules=tuple(a.decision_rules))
    scen = parse_scenarios(a.scenarios)
    main_sc = Scenario(*MAIN_SCENARIO)
    if main_sc.name not in [s.name for s in scen]:
        scen = [main_sc] + scen
    ddg_cfgs = {v: DDGDAConfig.from_json(os.path.join(a.configs_dir, f"reweight_{v.split('_', 1)[1]}.json"))
                for v in a.variants if v.startswith("ddgda_")}
    for c in ddg_cfgs.values():
        c.meta_only = tuple(a.meta_only)
        c.device = a.device
        c.n_jobs = a.n_jobs
    mda_cfgs = {}
    if any(v in METADA_VARIANTS for v in a.variants):
        from dataclasses import replace as _replace

        from long_bias.reweight.metada import MetaDAConfig
        path = a.metada_config or os.path.join(a.configs_dir, "metada.json")
        base = MetaDAConfig.from_json(path) if os.path.exists(path) else MetaDAConfig()
        base = _replace(base, meta_only=tuple(a.meta_only), device=a.device)
        mda_cfgs = {"metada_m": _replace(base, name="metada_m", use_history=True),
                    "metail_m": _replace(base, name="metail_m", use_history=False)}
        mda_cfgs = {k: v for k, v in mda_cfgs.items() if k in a.variants}
    config = {"variants": a.variants, "tickers": tickers, "meta_only": a.meta_only, "freqs": a.freqs,
              "feature_sets": a.feature_sets, "seeds": a.seeds, "lgbm": cfg.lgbm, "train_years": a.train_years,
              "test": f"{a.test_start}-{a.test_end}", "gfexp_half_lives": a.gfexp_half_lives,
              "decision": decision.to_dict(), "scenarios": [s.name for s in scen],
              "ddgda": {k: v.__dict__ for k, v in ddg_cfgs.items()}}
    if mda_cfgs:   # 기본 실행의 run_config.json 은 그대로 둔다
        config["metada"] = {k: v.__dict__ for k, v in mda_cfgs.items()}
    with open(os.path.join(a.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2, default=list)

    t0 = time.time()
    timings = {}
    jobs = build_jobs(tickers, a.freqs, a.feature_sets, a.ti_windows, a.data_dir, a.test_end)
    meta_jobs = build_jobs(a.meta_only, ["D"], a.feature_sets, a.ti_windows, a.data_dir, a.test_end) if a.meta_only else []
    timings["data"] = time.time() - t0

    trials_path = os.path.join(a.out, "trials.jsonl")
    all_tabs, ddg_diag, gf_choice, mda_diag = [], {}, [], {}
    for variant in a.variants:
        t1 = time.time()
        if variant == "rr_y":
            preds = run_rolling(jobs, cfg, a.n_jobs, cache)
        elif variant == "rr_m":
            preds = run_rolling(jobs, cfg, a.n_jobs, cache, retrain_freq="M")
        elif variant == "gfexp_m":
            by_h = {h: run_rolling(jobs, cfg, a.n_jobs, cache, retrain_freq="M", weight_provider=GFExp(h))
                    for h in a.gfexp_half_lives}
            preds = []
            for i in range(len(by_h[a.gfexp_half_lives[0]])):
                sets = {h: by_h[h][i] for h in a.gfexp_half_lives}
                ps0 = sets[a.gfexp_half_lives[0]]
                ps, ch = select_half_life(sets, theta, PERIODS_PER_YEAR[ps0.freq], main_sc.cost_bps, main_sc.delay,
                                          main_sc.exec_mode, first=a.gfexp_half_lives[len(a.gfexp_half_lives) // 2])
                preds.append(ps)
                gf_choice.append(ch.assign(ticker=ps.ticker, freq=ps.freq, feature_set=ps.feature_set))
        elif variant == "metail_m":
            from long_bias.reweight.metada import run_metada
            preds = run_metada(jobs, cfg, mda_cfgs[variant], None, a.n_jobs, cache)
        elif variant == "metada_m":
            from long_bias.reweight.metada import TaskInference, run_metada
            mcfg = mda_cfgs[variant]
            preds = []
            for fs in a.feature_sets:
                for freq in a.freqs:
                    js = [j for j in jobs if j["feature_set"] == fs and j["freq"] == freq]
                    mj = [j for j in meta_jobs if j["feature_set"] == fs and j["freq"] == freq]
                    if not js:
                        continue
                    years = sorted({y for j in js for y in evaluation_years(j["ds"], j["data_start"], cfg)})
                    sel = TaskInference(mcfg, {j["ticker"]: j["ds"] for j in js + mj}, js[0]["cols"], years,
                                        cache_dir=os.path.join(a.out, "reweight_cache"), tag=f"{freq}-{fs}")
                    preds += run_metada(js, cfg, mcfg, sel, a.n_jobs, cache)
                    mda_diag[(variant, freq, fs)] = sel
        else:
            dcfg = ddg_cfgs[variant]
            preds = []
            for fs in a.feature_sets:
                for freq in a.freqs:
                    js = [j for j in jobs if j["feature_set"] == fs and j["freq"] == freq]
                    mj = [j for j in meta_jobs if j["feature_set"] == fs]
                    if not js:
                        continue
                    years = sorted({y for j in js for y in evaluation_years(j["ds"], j["data_start"], cfg)})
                    prov = DDGDAProvider(dcfg, {j["ticker"]: j["ds"] for j in js + mj}, js[0]["cols"], years,
                                         cache_dir=os.path.join(a.out, "reweight_cache"), tag=f"{freq}-{fs}")
                    preds += run_rolling(js, cfg, a.n_jobs, cache, retrain_freq=dcfg.retrain, weight_provider=prov)
                    ddg_diag[(variant, freq, fs)] = prov
        timings[f"train_{variant}"] = time.time() - t1
        t2 = time.time()
        _, tabs = evaluate_scenarios(preds, theta, scen, decision, variant=variant, n_boot=a.n_boot,
                                     trials_path=trials_path)
        if variant == "gfexp_m":   # 반감기 선택도 시행 수에 넣는다
            from long_bias.stats import append_trials
            append_trials(trials_path, [{"ticker": t, "freq": f, "feature_set": fs, "variant": "gfexp_m",
                                         "strategy": "half_life_selection", "calib": "none", "decision_on": "seed",
                                         "cost_bps": main_sc.cost_bps, "delay": main_sc.delay,
                                         "exec": main_sc.exec_mode, "n_configs": len(a.gfexp_half_lives) - 1}
                                        for t, f, fs in {(p.ticker, p.freq, p.feature_set) for p in preds}])
        timings[f"eval_{variant}"] = time.time() - t2
        all_tabs.append(tabs)
        logger.info("variant %s: train %.0fs, eval %.0fs", variant, timings[f"train_{variant}"], timings[f"eval_{variant}"])

    dec = pd.concat([t["decision_summary"] for t in all_tabs], ignore_index=True)
    rets = pd.concat([t["strategy_returns"] for t in all_tabs], ignore_index=True)
    # 모든 변형의 DSR 을 최종 시행 기록(모든 변형의 시행 합) 기준으로 맞춘다
    dec = refresh_dsr(dec, rets, read_trials(trials_path))
    thy = pd.concat([t["theta_yearly"] for t in all_tabs], ignore_index=True)
    dec.to_csv(os.path.join(a.out, "decision_summary.csv"), index=False)
    rets.to_csv(os.path.join(a.out, "strategy_returns.csv.gz"), index=False)
    thy.to_csv(os.path.join(a.out, "theta_yearly.csv"), index=False)
    if gf_choice:
        pd.concat(gf_choice, ignore_index=True).to_csv(os.path.join(a.out, "gfexp_half_life.csv"), index=False)

    wstd = []
    for (variant, freq, fs), prov in ddg_diag.items():
        prov.weight_table().assign(variant=variant, freq=freq, feature_set=fs).to_csv(
            os.path.join(a.out, f"segment_weights_{variant}_{freq}_{fs}.csv.gz"), index=False)
        wstd.append(prov.weight_std().assign(variant=variant, freq=freq, feature_set=fs))
        with open(os.path.join(a.out, f"meta_{variant}_{freq}_{fs}.json"), "w", encoding="utf-8") as f:
            json.dump(prov.meta_diagnostics(), f, ensure_ascii=False, default=str)
        timings[f"ddg_{variant}_{freq}_{fs}"] = prov.timings
    wstd = pd.concat(wstd, ignore_index=True) if wstd else pd.DataFrame()
    for (variant, freq, fs), sel in mda_diag.items():
        sel.selection_table().assign(variant=variant, freq=freq, feature_set=fs).to_csv(
            os.path.join(a.out, f"metada_selection_{freq}_{fs}.csv"), index=False)
        with open(os.path.join(a.out, f"metada_meta_{freq}_{fs}.json"), "w", encoding="utf-8") as f:
            json.dump(sel.diagnostics(), f, ensure_ascii=False, default=str)
        timings[f"metada_{freq}_{fs}"] = sel.timings
    if len(wstd):
        wstd.to_csv(os.path.join(a.out, "segment_weight_sd.csv"), index=False)

    names = [s.name for s in scen]
    p1v = p1_verdict(dec, rets, scenario=main_sc.name, n_boot=a.n_boot)
    p1v.to_csv(os.path.join(a.out, "p1_verdict.csv"), index=False)
    p3v = p3_verdict(dec, rets, wstd, main_sc.name, a.n_boot)
    p3v.to_csv(os.path.join(a.out, "p3_verdict.csv"), index=False)
    mdv = metada_verdict(dec, rets, main_sc.name, a.n_boot, _selection_rates(a.out))
    if len(mdv):
        mdv.to_csv(os.path.join(a.out, "metada_verdict.csv"), index=False)
    timings["total"] = time.time() - t0
    with open(os.path.join(a.out, "timings.json"), "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2, default=float)
    order = [main_sc.name] + [n for n in names if n != main_sc.name]
    write_reweight_summary(os.path.join(a.out, "summary.md"), dec, p3v, wstd, config, order, timings, mdv)
    if not a.no_plots:
        for (variant, freq, fs), prov in ddg_diag.items():
            plot_weight_heatmap(prov.weight_table(), os.path.join(a.out, f"weights_{variant}_{freq}_{fs}.png"),
                                f"{variant} segment weights ({freq}, {fs})")
        if len(wstd):
            plot_weight_sd(wstd, os.path.join(a.out, "weight_sd.png"))
    print(f"결과: {a.out}/summary.md ({timings['total']:.0f}s)")
    return 0


# ---------------------------------------------------------------------------
# 판정 · 리포트
# ---------------------------------------------------------------------------

def resummarize(out: str, n_boot: int = 2000) -> int:
    """저장된 결과만으로 DSR(최종 시행 기록 기준) · P1/P3 판정 · summary.md 를 다시 만든다 (학습 · 평가 없음)."""
    dec = pd.read_csv(os.path.join(out, "decision_summary.csv"))
    rets = pd.read_csv(os.path.join(out, "strategy_returns.csv.gz"), parse_dates=["date"])
    wpath = os.path.join(out, "segment_weight_sd.csv")
    wstd = pd.read_csv(wpath) if os.path.exists(wpath) else pd.DataFrame()
    with open(os.path.join(out, "run_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    tpath = os.path.join(out, "timings.json")
    timings = json.load(open(tpath, encoding="utf-8")) if os.path.exists(tpath) else {}
    dec = refresh_dsr(dec, rets, read_trials(os.path.join(out, "trials.jsonl")))
    dec.to_csv(os.path.join(out, "decision_summary.csv"), index=False)
    main_name = Scenario(*MAIN_SCENARIO).name
    p1_verdict(dec, rets, scenario=main_name, n_boot=n_boot).to_csv(os.path.join(out, "p1_verdict.csv"), index=False)
    p3v = p3_verdict(dec, rets, wstd, main_name, n_boot)
    p3v.to_csv(os.path.join(out, "p3_verdict.csv"), index=False)
    names = config.get("scenarios", [main_name])
    order = [main_name] + [n for n in names if n != main_name]
    mdv = metada_verdict(dec, rets, main_name, n_boot, _selection_rates(out))
    if len(mdv):
        mdv.to_csv(os.path.join(out, "metada_verdict.csv"), index=False)
    write_reweight_summary(os.path.join(out, "summary.md"), dec, p3v, wstd, config, order, timings, mdv)
    print(f"결과: {out}/summary.md (resummarize)")
    return 0


def is_decision_rule(strategy: str) -> bool:
    """P3 채택 비교 대상: Update 와 P1 결정 규칙. B&H · 고정 θ(예 '50%') · Best(사후 선택)는 제외."""
    return strategy not in ("B&H", "Best") and not str(strategy).endswith("%")


def p3_verdict(dec: pd.DataFrame, rets: pd.DataFrame, wstd: pd.DataFrame, scenario: str, n_boot: int = 2000
               ) -> pd.DataFrame:
    """규칙 · 특징 묶음마다: 변형별 자산 평균 Sharpe(전체 구간), DDG − rr_m · DDG − gfexp_m 의 자산 공동 부트스트랩 구간,
    가중치 표준편차 중앙값, 채택 여부."""
    rows = []
    s = dec[(dec["scenario"] == scenario) & (dec["strategy"] != "Best")]
    r = rets[rets["scenario"] == scenario]
    for (freq, fs, st), g in s.groupby(["freq", "feature_set", "strategy"], sort=False):
        mean_sh = g.groupby("variant")["sharpe_full"].mean()
        rr = r[(r["freq"] == freq) & (r["feature_set"] == fs) & (r["strategy"] == st)]
        wide = rr.pivot_table(index="date", columns=["variant", "ticker"], values="excess")
        for v in [x for x in mean_sh.index if x.startswith("ddgda")]:
            row = {"freq": freq, "feature_set": fs, "strategy": st, "variant": v, "sharpe": mean_sh[v]}
            for ref in ("rr_y", "rr_m", "gfexp_m"):
                row[f"{ref}_sharpe"] = mean_sh.get(ref, np.nan)
            beats = []
            for ref in ("rr_m", "gfexp_m"):
                if ref not in mean_sh:
                    row[f"vs_{ref}_lo"] = row[f"vs_{ref}_hi"] = np.nan
                    beats.append(False)
                    continue
                tks = sorted(set(t for vv, t in wide.columns if vv == v) & set(t for vv, t in wide.columns if vv == ref))
                A = np.stack([wide[(v, t)].to_numpy() for t in tks])
                B = np.stack([wide[(ref, t)].to_numpy() for t in tks])
                bt = stationary_bootstrap_diff(A, B, MEAN_BLOCK[freq], n_boot, 0, PERIODS_PER_YEAR[freq])
                lo, hi = (bt["mean_lo"], bt["mean_hi"]) if len(tks) > 1 else (bt["lo"], bt["hi"])
                row[f"vs_{ref}_diff"] = mean_sh[v] - mean_sh[ref]
                row[f"vs_{ref}_lo"], row[f"vs_{ref}_hi"] = lo, hi
                beats.append(mean_sh[v] > mean_sh[ref])
            w = wstd[(wstd["variant"] == v) & (wstd["freq"] == freq) & (wstd["feature_set"] == fs)] if len(wstd) else wstd
            row["weight_sd_median"] = float(w["weight_sd"].median()) if len(w) else np.nan
            row["near_uniform"] = bool(row["weight_sd_median"] < 0.05) if np.isfinite(row["weight_sd_median"]) else True
            dv = g[g["variant"] == v]["dsr"] if "dsr" in g else pd.Series(dtype=float)
            row["n_assets"] = int(g[g["variant"] == v]["ticker"].nunique())
            row["n_dsr_ge_95"] = int((dv >= 0.95).sum())
            row["ci_excludes_0"] = bool(all(np.isfinite(row.get(f"vs_{ref}_lo", np.nan)) and row[f"vs_{ref}_lo"] > 0
                                            for ref in ("rr_m", "gfexp_m")))
            row["adopt"] = bool(is_decision_rule(st) and all(beats) and not row["near_uniform"])
            rows.append(row)
    return pd.DataFrame(rows)


def _selection_rates(out: str) -> pd.DataFrame:
    """metada_selection_*.csv 에서 (freq, feature_set) 별 과거 조각을 넣은 달의 비율."""
    import glob

    rows = []
    for f in sorted(glob.glob(os.path.join(out, "metada_selection_*.csv"))):
        t = pd.read_csv(f)
        if len(t):
            rows.append({"freq": t["freq"].iloc[0], "feature_set": t["feature_set"].iloc[0],
                         "h_rate": float(t["included"].astype(bool).mean()), "n_periods": len(t)})
    return pd.DataFrame(rows)


def metada_verdict(dec: pd.DataFrame, rets: pd.DataFrame, scenario: str, n_boot: int = 2000,
                   rates: pd.DataFrame | None = None) -> pd.DataFrame:
    """MetaDA · MetaIL 판정. 규칙 · 특징 묶음마다 후보(metail_m · metada_m)의 자산 평균 Sharpe(전체 구간)를 같은 실행의
    다른 모든 변형(rr_y · rr_m · gfexp_m · ddgda_* · 다른 후보)과 비교한다. 채택 = 결정 규칙에서 모든 변형보다 높음.
    각 비교의 자산 공동 정상 블록 부트스트랩 95% 구간, ci_excludes_0 = 모든 구간 하한 > 0, DSR ≥ 0.95 자산 수를 함께 낸다."""
    rows = []
    s = dec[(dec["scenario"] == scenario) & (dec["strategy"] != "Best")]
    r = rets[rets["scenario"] == scenario]
    for (freq, fs, st), g in s.groupby(["freq", "feature_set", "strategy"], sort=False):
        mean_sh = g.groupby("variant")["sharpe_full"].mean()
        cands = [v for v in METADA_VARIANTS if v in mean_sh.index]
        if not cands:
            continue
        rr = r[(r["freq"] == freq) & (r["feature_set"] == fs) & (r["strategy"] == st)]
        wide = rr.pivot_table(index="date", columns=["variant", "ticker"], values="excess")
        for v in cands:
            refs = [x for x in ALL_VARIANTS if x in mean_sh.index and x != v]
            row = {"freq": freq, "feature_set": fs, "strategy": st, "variant": v, "sharpe": mean_sh[v]}
            lows = []
            for ref in refs:
                tks = sorted(set(t for vv, t in wide.columns if vv == v) & set(t for vv, t in wide.columns if vv == ref))
                row[f"{ref}_sharpe"] = mean_sh[ref]
                row[f"vs_{ref}_diff"] = mean_sh[v] - mean_sh[ref]
                if not tks:
                    row[f"vs_{ref}_lo"] = row[f"vs_{ref}_hi"] = np.nan
                    lows.append(np.nan)
                    continue
                A = np.stack([wide[(v, t)].to_numpy() for t in tks])
                B = np.stack([wide[(ref, t)].to_numpy() for t in tks])
                bt = stationary_bootstrap_diff(A, B, MEAN_BLOCK[freq], n_boot, 0, PERIODS_PER_YEAR[freq])
                lo, hi = (bt["mean_lo"], bt["mean_hi"]) if len(tks) > 1 else (bt["lo"], bt["hi"])
                row[f"vs_{ref}_lo"], row[f"vs_{ref}_hi"] = lo, hi
                lows.append(lo)
            dv = g[g["variant"] == v]["dsr"] if "dsr" in g else pd.Series(dtype=float)
            row["n_assets"] = int(g[g["variant"] == v]["ticker"].nunique())
            row["n_dsr_ge_95"] = int((dv >= 0.95).sum())
            row["beats_all"] = bool(refs) and all(mean_sh[v] > mean_sh[x] for x in refs)
            row["ci_excludes_0"] = bool(refs) and all(np.isfinite(x) and x > 0 for x in lows)
            hr = rates[(rates["freq"] == freq) & (rates["feature_set"] == fs)]["h_rate"] \
                if rates is not None and len(rates) and v == "metada_m" else pd.Series(dtype=float)
            row["h_rate"] = float(hr.iloc[0]) if len(hr) else np.nan
            row["adopt"] = bool(is_decision_rule(st) and row["beats_all"])
            rows.append(row)
    return pd.DataFrame(rows)


def write_reweight_summary(path, dec, p3v, wstd, config, scenarios, timings, mdv=None):
    out = ["# P3 학습 샘플 재가중 비교", "",
           "설정: " + ", ".join(f"`{k}={v}`" for k, v in config.items() if k not in ("ddgda", "decision")), "",
           "모든 변형은 같은 평가 행 · 같은 P1 결정 계층을 쓴다. Sharpe = 평가 구간 전체 Sharpe 의 자산 평균 (시드 평균)."]
    if len(p3v):
        v = p3v.copy()
        for c in [c for c in v.columns if c.endswith(("_sharpe", "_lo", "_hi", "_diff")) or c == "sharpe"]:
            v[c] = v[c].map(lambda x: _fmt(x, 3))
        v["weight_sd_median"] = v["weight_sd_median"].map(lambda x: _fmt(x, 3))
        out += ["", f"## 판정 (주 시나리오 {scenarios[0] if scenarios else ''}, 가이드 '판정 기준' 2 · 3)", "",
                "adopt = 결정 규칙(Update · P1 규칙; B&H · 고정 θ 제외)에서 DDG 변형의 자산 평균 Sharpe 가 rr_m 과 "
                "gfexp_m 을 모두 넘고, 가중치 표준편차 중앙값 ≥ 0.05. 구간은 자산 공동 정상 블록 부트스트랩의 자산 평균 "
                "Sharpe 차이 95% 구간, ci_excludes_0 = 두 구간 하한이 모두 0 초과. n_dsr_ge_95 = DSR ≥ 0.95 인 자산 수 "
                "(DSR 은 모든 변형의 시행을 합친 최종 시행 기록 기준).", "", _md_table(v)]
    if mdv is not None and len(mdv):
        m = mdv.copy()
        keep = ["freq", "feature_set", "strategy", "variant", "sharpe"]
        keep += [c for c in m.columns if c.startswith("vs_") and c.endswith(("_diff", "_lo", "_hi"))]
        keep += ["n_dsr_ge_95", "h_rate", "beats_all", "ci_excludes_0", "adopt"]
        m = m[[c for c in keep if c in m.columns]]
        for c in [c for c in m.columns if c.endswith(("_lo", "_hi", "_diff")) or c in ("sharpe", "h_rate")]:
            m[c] = m[c].map(lambda x: _fmt(x, 3))
        out += ["", f"## MetaDA 판정 (주 시나리오 {scenarios[0] if scenarios else ''})", "",
                "adopt = 결정 규칙(Update · P1 규칙)에서 후보의 자산 평균 Sharpe 가 같은 실행의 다른 모든 변형보다 높음. "
                "vs_X = 후보 − X 의 자산 평균 Sharpe 차이와 자산 공동 정상 블록 부트스트랩 95% 구간. "
                "ci_excludes_0 = 모든 구간 하한 > 0. h_rate = 과거 조각 h* 를 넣은 달의 비율 (신뢰도 κ 통과).",
                "", _md_table(m)]
    for sc in scenarios:
        s = dec[(dec["scenario"] == sc) & (dec["strategy"] != "Best")]
        if s.empty:
            continue
        for (freq, fs), g in s.groupby(["freq", "feature_set"], sort=False):
            piv = g.pivot_table(index="strategy", columns="variant", values="sharpe_full", aggfunc="mean", sort=False)
            piv = piv.map(lambda x: _fmt(x, 3)).reset_index()
            out += ["", f"## 변형 × 규칙 ({freq} · {fs} · {sc}), 자산 평균 Sharpe", "", _md_table(piv)]
            trn = g.pivot_table(index="strategy", columns="variant", values="trades_per_year", aggfunc="mean", sort=False)
            out += ["", "연간 회전율 (자산 평균)", "", _md_table(trn.map(lambda x: _fmt(x, 1)).reset_index())]
    if len(wstd):
        w = wstd.groupby(["variant", "freq", "feature_set"])["weight_sd"].describe()[["mean", "50%", "min", "max"]]
        out += ["", "## 조각 가중치 표준편차 (기간별)", "", _md_table(w.map(lambda x: _fmt(x, 3)).reset_index())]
    out += ["", "## 소요 시간 (초)", "", "```", json.dumps(timings, indent=1, default=float), "```"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def plot_weight_heatmap(wt: pd.DataFrame, path: str, title: str) -> None:
    if wt.empty:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wt = wt.copy()
    wt["age_seg"] = wt.groupby("period_start").cumcount(ascending=False)    # 0 = 가장 최근 조각
    piv = wt.pivot_table(index="age_seg", columns="period_start", values="weight")
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=0.5, vmax=2.0, origin="lower")
    cols = list(piv.columns)
    step = max(1, len(cols) // 12)
    ax.set_xticks(range(0, len(cols), step))
    ax.set_xticklabels([pd.Timestamp(c).strftime("%Y-%m") for c in cols[::step]], rotation=45, fontsize=7)
    ax.set_ylabel("segment age (0 = most recent)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="weight")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_weight_sd(wstd: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    for (v, f, fs), g in wstd.groupby(["variant", "freq", "feature_set"]):
        ax.plot(pd.to_datetime(g["period_start"]), g["weight_sd"], lw=1, label=f"{v} {f} {fs}")
    ax.axhline(0.05, color="black", ls="--", lw=0.8, label="0.05 (near uniform)")
    ax.set_ylabel("segment weight sd")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
