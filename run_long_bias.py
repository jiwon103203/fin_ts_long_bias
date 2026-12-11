#!/usr/bin/env python
"""롱 바이어스 전략 실험 (Masutani, Iwata, Kumagai, APIEMS 2026) — 일간 · 주간 · 월간, 논문 특징 · 기술지표 추가.

    python run_long_bias.py                                   # G7 ETF + KOSPI · KOSDAQ, D/W/M, paper/ti, 시드 20
    python run_long_bias.py --universe g7 --freqs D --feature-sets paper   # 논문 재현만
    python run_long_bias.py --tickers ^KS11,^KQ11 --freqs W,M
    python run_long_bias.py --seeds 3 --n-jobs 4               # 빠른 확인
    python run_long_bias.py --cost-bps 5 --delay 1             # 거래비용 · 체결 지연 민감도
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

from long_bias.data import FREQS, PERIODS_PER_YEAR, UNIVERSES, load_prices, resample
from long_bias.execution import EXEC_MODES, attach_rf, count_open_fallback
from long_bias.features import FEATURE_SETS, make_dataset
from long_bias.predict import BOUNDARIES, WindowConfig, run_rolling
from long_bias.schedule import RETRAIN_FREQS, parse_reweight
from long_bias.report import (STRATEGY_LABELS, feature_set_comparison, improvement_table, paper_check,
                              plot_equity, plot_sharpe_by_threshold, plot_strategy_bars, write_summary)
from long_bias.calibration import CALIB_METHODS
from long_bias.decision import DECISION_RULES, DecisionConfig
from long_bias.report import decision_section, plot_theta_paths
from long_bias.scenarios import MAIN_SCENARIO, Scenario, evaluate_scenarios, p1_verdict, parse_scenarios
from long_bias.strategy import UPDATE_METRICS, evaluate, theta_grid

logger = logging.getLogger("long_bias")


def _csv_list(s: str, cast=str):
    return [cast(x.strip()) for x in s.split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("데이터")
    g.add_argument("--universe", choices=sorted(UNIVERSES), default="all",
                   help="g7 = 논문 ETF 7개, korea = ^KS11 · ^KQ11, all = 둘 다 (기본)")
    g.add_argument("--tickers", type=_csv_list, default=None,
                   help="쉼표로 구분한 yfinance 티커 또는 csv 경로 (주면 --universe 무시)")
    g.add_argument("--freqs", type=lambda s: _csv_list(s.upper()), default=list(FREQS), help="D,W,M 중 (기본 모두)")
    g.add_argument("--data-dir", default="data", help="yfinance 캐시 (기본 data/)")
    g.add_argument("--refresh-data", action="store_true", help="캐시를 무시하고 다시 받기")

    g = p.add_argument_group("특징 · 모델")
    g.add_argument("--feature-sets", type=_csv_list, default=list(FEATURE_SETS),
                   help="paper = 논문 4개, ti = 논문 4개 + 기술지표 10개 × --ti-windows (기본 둘 다)")
    g.add_argument("--ti-windows", type=lambda s: _csv_list(s, int), default=[5, 20],
                   help="기술지표 입력 창 n, 기간 단위 (기본 5,20)")
    g.add_argument("--seeds", type=int, default=20, help="LightGBM 시드 수 (논문 20)")
    g.add_argument("--subsample-freq", type=int, default=1,
                   help="LightGBM bagging 주기. 0 이면 subsample=0.8 이 꺼져 시드와 무관해짐 (기본 1)")
    g.add_argument("--n-estimators", type=int, default=None, help="나무 수 (기본 논문 1000)")

    g = p.add_argument_group("rolling window · 평가")
    g.add_argument("--train-years", type=int, default=14)
    g.add_argument("--test-start", type=int, default=2011)
    g.add_argument("--test-end", type=int, default=2025)
    g.add_argument("--boundary", choices=BOUNDARIES, default="auto",
                   help="paper = 매년 첫 거래일 수익률 제외(논문 값과 일치), full = 포함, auto = 일간 paper · 주/월간 full")
    g.add_argument("--theta-min", type=float, default=0.0, help="θ 격자 최소 %% (기본 0)")
    g.add_argument("--theta-max", type=float, default=50.0, help="θ 격자 최대 %% (기본 50)")
    g.add_argument("--theta-step", type=float, default=1.0, help="θ 간격 %% (기본 1)")
    g.add_argument("--update-first", type=float, default=50.0, help="업데이트 전략 첫 평가 연도의 θ %% (기본 50)")
    g.add_argument("--update-lookback", type=int, default=0, help="θ 선택에 쓰는 과거 평가 연도 수, 0 = 모두 (기본)")
    g.add_argument("--update-metric", choices=UPDATE_METRICS, default="mean",
                   help="mean = 연도별 Sharpe 평균 (기본), pooled = 이어 붙인 수익률의 Sharpe")
    g.add_argument("--cost-bps", type=float, default=0.0, help="비중 변화 1당 거래비용 bp (논문 0)")
    g.add_argument("--delay", type=int, default=0, help="신호 → 체결 지연 기간 수 (논문 0)")
    g.add_argument("--exec", dest="exec_mode", choices=EXEC_MODES, default="close",
                   help="체결: close = 결정한 종가 (기본), next_close = 다음 종가 (= --delay 1), "
                        "next_open = 다음 시가 (야간 수익은 이전 비중, 장중 수익은 새 비중)")
    g.add_argument("--rf", default="none",
                   help='무위험금리: none (기본, rf = 0) 또는 "us=path,kr=path" (csv: date, rate_pct 연율 %%). '
                        "Sharpe 는 초과수익으로 낸다")
    g.add_argument("--rf-map", default=None, help='자산별 금리 지역 덮어쓰기, 예 "EWJ=us,KOSPI=kr"')

    g.add_argument("--retrain", choices=RETRAIN_FREQS, default="Y",
                   help="재학습 주기: Y = 매년 (기본, 논문), Q = 분기, M = 월 (평가 행은 같다)")
    g.add_argument("--reweight", default="none",
                   help="학습 샘플 가중치: none (기본) 또는 gfexp:H (반감기 H 년 지수 망각). DDG-DA 는 run_reweight.py")

    g = p.add_argument_group("P1 결정 계층 (UPGRADE)")
    g.add_argument("--decision-rules", type=_csv_list, default=[],
                   help="추가할 결정 규칙: " + ",".join(DECISION_RULES) + " (기본 없음 = 기존 네 전략만)")
    g.add_argument("--calib", choices=CALIB_METHODS[:-1], default="none",
                   help="결정 규칙에 넣을 p̂ 보정 (과거 표본 밖 연도로 학습, 기본 none). ev_band 는 늘 return_map")
    g.add_argument("--decision-on", choices=("seed", "seedmean"), default="seed",
                   help="seed = 시드마다 결정 후 성과 평균 (기본), seedmean = 시드 평균 p̂ 하나로 결정")
    g.add_argument("--decision-fixed", action="store_true",
                   help="하이퍼파라미터를 중첩 선택하지 않고 고정값 하나로 (가이드 기본값)")
    g.add_argument("--scenarios", default=None,
                   help='결정 규칙을 평가할 실행 시나리오 "비용bp:체결,..." (예 "0:close,5:next_close,5:next_open"). '
                        "주 결과(summary.csv)는 --cost-bps/--exec 시나리오")
    g.add_argument("--n-boot", type=int, default=2000, help="블록 부트스트랩 반복 수 (기본 2000)")
    g.add_argument("--hedge-gain", choices=("log", "mv"), default="log", help="Hedge 이득: log(1+r) 또는 r − λr²")

    g = p.add_argument_group("실행")
    g.add_argument("--out", default="out/long_bias")
    g.add_argument("--n-jobs", type=int, default=os.cpu_count() or 1)
    g.add_argument("--cache-dir", default=None, help="학습 캐시 위치 (기본 OUT/cache). 다른 --out 에서 같은 학습을 다시 쓸 때")
    g.add_argument("--no-cache", action="store_true", help="학습 캐시를 쓰지 않음")
    g.add_argument("--no-plots", action="store_true")
    g.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args(argv)
    bad = [f for f in a.freqs if f not in FREQS]
    if bad:
        p.error(f"--freqs 는 {FREQS} 중에서: {bad}")
    bad = [f for f in a.feature_sets if f not in FEATURE_SETS]
    if bad:
        p.error(f"--feature-sets 는 {FEATURE_SETS} 중에서: {bad}")
    bad = [r for r in a.decision_rules if r not in DECISION_RULES]
    if bad:
        p.error(f"--decision-rules 는 {DECISION_RULES} 중에서: {bad}")
    if not 0 <= a.theta_min <= a.theta_max <= 100 or a.theta_step <= 0:
        p.error("θ 격자: 0 <= --theta-min <= --theta-max <= 100, --theta-step > 0")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    tickers = a.tickers or UNIVERSES[a.universe]
    lgbm = {} if a.n_estimators is None else {"n_estimators": a.n_estimators}
    cfg = WindowConfig(train_years=a.train_years, test_start=a.test_start, test_end=a.test_end, n_seeds=a.seeds,
                       subsample_freq=a.subsample_freq, boundary=a.boundary)
    if lgbm:
        cfg = WindowConfig(**{**cfg.__dict__, "lgbm": {**cfg.lgbm, **lgbm}})
    theta = theta_grid(a.theta_min / 100, a.theta_max / 100, a.theta_step / 100)
    os.makedirs(a.out, exist_ok=True)
    decision = DecisionConfig(rules=tuple(a.decision_rules), calib=a.calib, decision_on=a.decision_on,
                              nested=not a.decision_fixed, lookback=a.update_lookback, hedge_gain=a.hedge_gain)
    config = {"tickers": tickers, "freqs": a.freqs, "feature_sets": a.feature_sets, "ti_windows": a.ti_windows,
              "seeds": a.seeds, "subsample_freq": a.subsample_freq, "lgbm": cfg.lgbm,
              "train_years": a.train_years, "test": f"{a.test_start}-{a.test_end}", "boundary": a.boundary,
              "theta": f"{a.theta_min}-{a.theta_max}%/{a.theta_step}", "update_first": a.update_first,
              "update_lookback": a.update_lookback, "update_metric": a.update_metric,
              "cost_bps": a.cost_bps, "delay": a.delay, "exec": a.exec_mode, "rf": a.rf, "rf_map": a.rf_map}
    if a.retrain != "Y" or a.reweight != "none":
        config.update({"retrain": a.retrain, "reweight": a.reweight})
    if a.decision_rules or a.calib != "none" or a.decision_on != "seed":
        config["decision"] = decision.to_dict()
    with open(os.path.join(a.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # 데이터 → 표본
    t0 = time.time()
    data_end = pd.Timestamp(a.test_end, 12, 31)
    jobs = []
    for spec in tickers:
        name, daily = load_prices(spec, a.data_dir, a.refresh_data)
        daily = daily[daily.index <= data_end]
        for freq in a.freqs:
            bars = resample(daily, freq)
            for fs in a.feature_sets:
                ds, cols = make_dataset(bars, fs, a.ti_windows)
                jobs.append({"ticker": name, "freq": freq, "feature_set": fs, "ds": ds, "cols": cols,
                             "data_start": daily.index[0]})
                logger.info("%s %s %s: %d rows %s ~ %s, %d features", name, freq, fs, len(ds),
                            ds.index[0].date(), ds.index[-1].date(), len(cols))

    cache = None if a.no_cache else (a.cache_dir or os.path.join(a.out, "cache"))
    provider = parse_reweight(a.reweight)
    preds = run_rolling(jobs, cfg, n_jobs=a.n_jobs, cache_dir=cache, retrain_freq=a.retrain,
                        weight_provider=None if provider.name == "uniform" else provider)
    logger.info("training done in %.0fs", time.time() - t0)
    attach_rf(preds, a.rf, a.rf_map)
    use_rf = a.rf.strip().lower() != "none"
    if a.exec_mode == "next_open":
        for ps in preds:
            n = count_open_fallback(ps.ret_on, ps.ret_id)
            if ps.ret_on is None:
                raise SystemExit(f"{ps.ticker}: --exec next_open 인데 시가 데이터가 없습니다")
            if n:
                logger.info("%s %s: %d / %d rows without open → next_close fallback", ps.ticker, ps.freq, n, len(ps.ret))

    # 전략 평가
    main_sc = Scenario(a.cost_bps, a.exec_mode, a.delay)
    evs, tables, scen_list = {}, None, []
    if a.decision_rules:
        scen_list = parse_scenarios(a.scenarios, a.delay)
        if main_sc.name not in [sc.name for sc in scen_list]:
            scen_list = [main_sc] + scen_list
        t1 = time.time()
        evs, tables = evaluate_scenarios(preds, theta, scen_list, decision, update_first=a.update_first / 100,
                                         update_lookback=a.update_lookback, update_metric=a.update_metric,
                                         use_rf=use_rf, variant="rr_y", n_boot=a.n_boot,
                                         trials_path=os.path.join(a.out, "trials.jsonl"))
        logger.info("decision rules × %d scenarios evaluated in %.0fs", len(scen_list), time.time() - t1)
    curves, summaries, yearly, upd, pred_rows = [], [], [], [], []
    equities = {}
    for i, ps in enumerate(preds):
        if (i, main_sc.name) in evs:
            ev = evs[(i, main_sc.name)]
        else:
            ev = evaluate(ps, theta, PERIODS_PER_YEAR[ps.freq], cost_bps=a.cost_bps, delay=a.delay,
                          update_first=a.update_first / 100, update_lookback=a.update_lookback,
                          update_metric=a.update_metric, exec_mode=a.exec_mode, use_rf=use_rf)
        key = {"ticker": ps.ticker, "freq": ps.freq, "feature_set": ps.feature_set}
        curves.append(ev.curve.assign(**key))
        summaries.append(ev.summary.assign(**key, boundary=ps.boundary))
        yearly.append(ev.yearly.assign(**key))
        u = ev.update_theta.stack().rename("theta").reset_index().rename(columns={"level_1": "year"})
        upd.append(u.assign(**key))
        equities[(ps.freq, ps.feature_set, ps.ticker)] = ev.equity
        pred_rows.append(pd.DataFrame({**key, "date": ps.dates, "year": ps.year, "ret": ps.ret, "y": ps.y,
                                       "prob_mean": ps.prob.mean(0), "prob_sd": ps.prob.std(0)}))

    def _front(df):
        lead = ["freq", "feature_set", "ticker"]
        return df[lead + [c for c in df.columns if c not in lead]]

    curve = _front(pd.concat(curves, ignore_index=True))
    summary = _front(pd.concat(summaries, ignore_index=True))
    imp = improvement_table(summary)
    check = paper_check(summary)
    curve.to_csv(os.path.join(a.out, "threshold_curve.csv"), index=False)
    summary.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    _front(pd.concat(yearly, ignore_index=True)).to_csv(os.path.join(a.out, "yearly.csv"), index=False)
    _front(pd.concat(upd, ignore_index=True)).to_csv(os.path.join(a.out, "update_thresholds.csv"), index=False)
    imp.to_csv(os.path.join(a.out, "improvement.csv"), index=False)
    feature_set_comparison(summary).to_csv(os.path.join(a.out, "feature_set_comparison.csv"), index=False)
    if len(check):
        check.to_csv(os.path.join(a.out, "paper_check.csv"), index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(os.path.join(a.out, "predictions.csv.gz"), index=False)
    write_summary(os.path.join(a.out, "summary.md"), summary, imp, check, config, a.freqs, a.feature_sets, curve)
    if tables is not None:
        _write_decision_outputs(a, tables, scen_list, preds)

    if not a.no_plots:
        names = list(dict.fromkeys(ps.ticker for ps in preds))
        for freq in a.freqs:
            for fs in a.feature_sets:
                sub_c = curve[(curve["freq"] == freq) & (curve["feature_set"] == fs)]
                sub_s = summary[(summary["freq"] == freq) & (summary["feature_set"] == fs)]
                tks = [t for t in names if (freq, fs, t) in equities]
                if not tks:
                    continue
                plot_sharpe_by_threshold(sub_c, sub_s, tks, f"Average annual Sharpe by threshold ({freq}, {fs})",
                                         os.path.join(a.out, f"sharpe_by_threshold_{freq}_{fs}.png"))
                plot_equity({t: equities[(freq, fs, t)] for t in tks}, sub_s, tks,
                            f"Chained cumulative return over test years ({freq}, {fs}, mean over seeds)",
                            os.path.join(a.out, f"equity_{freq}_{fs}.png"))
            plot_strategy_bars(summary, freq, [t for t in names if ((summary["freq"] == freq) & (summary["ticker"] == t)).any()],
                               os.path.join(a.out, f"strategy_sharpe_{freq}.png"))

    pd.set_option("display.width", 200)
    view = summary.pivot_table(index=["freq", "feature_set", "ticker"], columns="strategy", values="avg_sharpe",
                               sort=False)[["B&H", "50%", "Update", "Best"]]
    print("\n평균 연간 Sharpe (" + ", ".join(STRATEGY_LABELS.values()) + ")")
    print(view.round(3).to_string())
    print(f"\n결과: {a.out}/summary.md ({time.time() - t0:.0f}s)")
    return 0


def _write_decision_outputs(a, tables, scen_list, preds):
    """P1 결정 규칙 결과: decision_summary.csv · strategy_returns.csv.gz · theta_yearly.csv · calibration_report.csv ·
    rule_info.json · p1_verdict.csv · summary.md 의 시나리오 절 · theta_path_*.png."""
    dec, rets, thy = tables["decision_summary"], tables["strategy_returns"], tables["theta_yearly"]
    dec.to_csv(os.path.join(a.out, "decision_summary.csv"), index=False)
    rets.to_csv(os.path.join(a.out, "strategy_returns.csv.gz"), index=False)
    thy.to_csv(os.path.join(a.out, "theta_yearly.csv"), index=False)
    if len(tables["calibration_report"]):
        tables["calibration_report"].to_csv(os.path.join(a.out, "calibration_report.csv"), index=False)
    with open(os.path.join(a.out, "rule_info.json"), "w", encoding="utf-8") as f:
        json.dump(tables["rule_info"], f, ensure_ascii=False, default=float)
    names = [sc.name for sc in scen_list]
    main = Scenario(*MAIN_SCENARIO).name
    vsc = main if main in names else names[0]
    verdict = p1_verdict(dec, rets, scenario=vsc, n_boot=a.n_boot)
    verdict.to_csv(os.path.join(a.out, "p1_verdict.csv"), index=False)
    order = [vsc] + [n for n in names if n != vsc]
    lines = decision_section(dec, thy, verdict, a.freqs, a.feature_sets, order)
    with open(os.path.join(a.out, "summary.md"), "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    if not a.no_plots:
        for freq in a.freqs:
            for fs in a.feature_sets:
                plot_theta_paths(thy, freq, fs, vsc, os.path.join(a.out, f"theta_path_{freq}_{fs}.png"))


if __name__ == "__main__":
    sys.exit(main())
