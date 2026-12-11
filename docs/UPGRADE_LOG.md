# P1 · P3 업그레이드 기록

"fin_ts_long_bias P1·P3 구현 가이드와 프롬프트"(2026-12-11)를 단계 순서대로 반영한 기록입니다. 단계마다 바꾼 파일,
새 CLI 옵션, 테스트 결과, 가이드가 모호해서 정한 내용을 적습니다.

## S0. 기준 픽스처

- 작업 전 코드(ac83231)로 `python run_long_bias.py --tickers SPY,^KS11 --freqs D --seeds 2 --out out/baseline_small`
  을 돌려 `summary.csv` · `threshold_curve.csv` 를 `tests/fixtures/baseline_small/` 에 저장했습니다.
- 결정: Yahoo 수정주가는 내려받을 때마다 조금씩 달라서 실제 데이터 픽스처는 같은 `data/` 캐시가 있어야 재현됩니다(`data/` 는
  커밋하지 않음). 그래서 회귀 테스트를 둘로 나눴습니다.
  - 합성 데이터 2개 자산 × 일간 · 주간 × paper · ti (`tests/fixtures/baseline_synthetic/`): 항상 실행.
  - 실제 데이터 SPY · ^KS11: `LONG_BIAS_REAL_REGRESSION=1` 일 때만 실행.
- 비교는 rtol 1e-10 (가이드 기본값).
- 테스트: 29 passed (기존 27 + 회귀 2).

## S1. P1-1 실행 계층 (`long_bias/execution.py`)

- 바꾼 파일: `long_bias/execution.py`(새), `long_bias/strategy.py`(`apply_execution` 은 얇은 래퍼, `exec_kwargs`,
  `_metrics` 의 rf · 실수 비중 처리), `long_bias/features.py`(`ret_on`, `ret_id`), `long_bias/predict.py`
  (`PredictionSet.feat_dates/ret_on/ret_id/rf`), `run_long_bias.py`.
- 새 CLI: `--exec {close,next_close,next_open}`, `--rf none|"us=path,kr=path"`, `--rf-map "EWJ=us,..."`.
- 결정
  - next_open 의 무위험 수익은 야간 구간에 붙입니다: 1 + r = (1 + w_prev·on + (1 − w_prev)·rf)(1 + w·id).
  - 시가가 없는 날은 그날 종가에 체결한 것으로 봅니다(그날은 이전 비중만 받음). 다음 날 야간 구간은 새 비중이 받아 일관됩니다.
  - `held` (평균 비중 · frac_long) 는 next_open 에서 장중 비중, 시가가 없는 날은 이전 비중입니다.
  - rf 가 있으면 Sharpe(연도별 · 전체 구간 · Update 의 pooled 선택)만 초과수익으로 내고, 수익배수 · CAGR · MDD 는 총수익입니다.
  - accuracy 는 0/1 신호면 기존 식 그대로, 실수 비중이면 비중 ≥ 0.5 를 상승 예측으로 봅니다.
- 테스트: 43 passed, 1 skipped (실제 데이터 회귀는 `LONG_BIAS_REAL_REGRESSION=1` 로 따로 통과).

## S2. P1-2 보정 (`long_bias/calibration.py`)

- API: `calibrate(ps, method, target="y", min_obs=750, rank_window=250, on="seed", return_interval=False)`,
  `calibration_report(ps, cal, method)` (연도별 ECE · 로그손실 · Brier 보정 전 · 후), `venn_abers`, `rolling_rank`.
- 결정
  - 로지스틱(platt · beta)은 sklearn 판마다 벌점 인자가 바뀌어 무벌점 IRLS 로 직접 풉니다.
  - Venn-Abers 는 `venn-abers` 패키지 없이 isotonic 두 번으로 구현했고, 시험 점수를 소수 셋째 자리로 묶어 고유값마다 풉니다.
  - rolling_rank 는 직전 예측이 `rank_window` 개 미만인 행만 항등입니다(일간이면 사실상 첫 평가 연도).
  - return_map 은 과거 표본이 `min_obs` 미만이면 선형(기울기 음수면 상수 평균)이고, 첫 평가 연도는 기대수익 0(ev_band 는 현금 유지)입니다.
    return_map 은 대상이 R 이라 주간 · 월간에도 허용합니다. 그 밖의 주간 · 월간 요청(isotonic · venn_abers · rolling_rank)은 경고 후 platt.
- 테스트: 미래 연도 교란 불변(6개 방법) · 첫 해 항등 · 항등 보정 = 기존 결과 · isotonic 단조와 platt 대체 · p0 ≤ p ≤ p1 ·
  rolling_rank 인과성 · seedmean 모양 · 리포트. 전체 59 passed, 1 skipped.

## S3 · S4. P1-3 상태형 규칙 · P1-4 θ 선택 규칙 (`long_bias/decision.py`, `long_bias/strategy.py`)

- 규칙: `ema`, `hysteresis`, `ev_band`, `ramp` (S3) / `select_params`, `plateau`(`smooth_axis`), `hedge`, `aci` (S4).
  `run_rule` 이 규칙마다 설정 격자를 만들고 과거 표본 밖 Sharpe 로 매년 중첩 선택합니다. `select_update_thresholds` 는
  `select_params` 를 부르도록 바꿨고 기존 테스트가 그대로 통과합니다.
- `strategy.evaluate(..., strategies=[...], decision=DecisionConfig(...))`: 새 규칙을 summary · yearly · equity 에 행으로
  붙이고 `returns`(시드 평균 기간 수익) · `theta_yearly`(연도별 평균 θ · 회전율) · `rule_info`(설정 수 · 고른 설정 ·
  Hedge 연말 가중치) · `calibration` 을 돌려줍니다. 규칙을 주면 summary 에 `n_configs`, `theta_sd` 열이 붙습니다.
- 새 CLI: `--decision-rules plateau,hysteresis,ev_band,ramp,hedge,aci`, `--calib {none,platt,beta,isotonic,venn_abers,
  rolling_rank}`, `--decision-on {seed,seedmean}`, `--decision-fixed`, `--hedge-gain {log,mv}`.
- 결정 (가이드가 정하지 않은 부분)
  - 설정 격자: hysteresis = θ 51 × band {0, .01, .02, .03} × span {1, 3, 5} = 612, ramp = θ 51 × width {0, .02, .05, .10}
    = 204, ev_band = κ {1, 2}, hedge = η {10, 30, 100} × β {.99, .996, .999} = 9, aci = ρ {.80, .85, .90, .95, auto} × γ
    {.002, .005, .01} = 15, plateau = θ 51 (w = 2 고정).
  - 첫 평가 연도 설정: θ 50% · band 0 · span 1 · width 0 (= 대칭 전략), hedge (η 30, β .996), aci (ρ .9, γ .005), ev_band κ 1.
  - 중첩 선택 점수는 과거 평가 연도별 Sharpe 의 평균(`--update-metric` 의 mean 과 같은 기준)이고 `--update-lookback` 을 따릅니다.
  - 상태형 규칙은 설정마다 평가 첫날부터 끊김 없이 돌리고, 연도마다 고른 설정의 경로를 따라갑니다(연도 경계의 비중 변화는
    회전율 · 비용에 들어감).
  - aci 의 ρ = auto 는 그해 Update θ 가 과거 평가 연도 예측에서 낸 롱 비율입니다. ACI · 보정 · seedmean 에서 쓰는 Update θ 는
    결정용 p̂ 에서 다시 고릅니다(보정 없음 · seed 면 기존 Update θ 와 같음).
  - 보정(`--calib`)은 새 규칙의 입력에만 적용합니다. 기존 네 전략(B&H · 50% · Update · Best)은 원래 p̂ 그대로입니다.
  - hedge 의 mv 이득 λ 기본 1.
- 테스트: band 0 · span 1 hysteresis == p ≥ θ / width 0 ramp == p ≥ θ / band 증가 → 회전율 비증가 / 전문가 1개 Hedge ==
  그 전문가 / η = 0 Hedge = 균등 혼합 / γ = 0 ACI == 고정 θ / w = 0 plateau == Update / 모든 규칙 미래 교란(원시 함수 ·
  evaluate 전체) / 기존 네 전략 행 불변. 전체 88 passed, 1 skipped.
