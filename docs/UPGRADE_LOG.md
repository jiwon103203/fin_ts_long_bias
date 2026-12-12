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

## S5. P1-5 평가 · 리포트 (`long_bias/stats.py`, `long_bias/scenarios.py`, `long_bias/report.py`)

- `deflated_sharpe(r, n_trials, sr_var)`, `stationary_bootstrap_diff(r_a, r_b, mean_block, n_boot=2000, seed=0)`
  (여러 자산을 같은 블록 인덱스로 재표본, 자산 평균 차이 포함), `append_trials` / `read_trials` / `n_trials`.
- `scenarios.evaluate_scenarios`: 시나리오 × 자산 × 전략 평가 → `decision_summary.csv` (DSR, B&H · Update 대비
  ΔSharpe 95% 구간 · 단측 p), `strategy_returns.csv.gz`, `theta_yearly.csv`, `rule_info.json`, `calibration_report.csv`,
  `trials.jsonl`, `p1_verdict.csv`, summary.md 의 "실행 시나리오별 전략 표" 절, `theta_path_*.png`.
- 새 CLI: `--scenarios "0:close,5:next_close,5:next_open"`, `--n-boot`. `scripts/run_p1_matrix.sh`.
- 결정
  - DSR · 부트스트랩은 시드 평균 포트폴리오의 기간 (초과)수익 경로로 냅니다(표의 Sharpe 는 기존처럼 시드별 Sharpe 의 평균).
  - 시행 수 N = trials.jsonl 에서 같은 주기 · 특징 묶음의 고유 (변형, 전략, 보정, 시나리오) 마다 n_configs 를 더한 값
    (자산 하나 기준). Best(사후 최적)도 θ 51개로 셉니다. 같은 out 폴더에서 다시 돌리면 중복은 한 번만 셉니다.
  - 시행 간 Sharpe 분산 V = 같은 자산 · 주기 · 특징 묶음의 시행 행들의 기간 Sharpe(전체 구간) 표본분산.
  - P1 판정의 Sharpe 는 전체 구간 Sharpe(`sharpe_full`)입니다. 부트스트랩 구간과 같은 정의라서입니다. 회전율 감소율은
    자산 합계 기준 1 − Σ회전율(규칙) / Σ회전율(Update), 자산 수 기준은 ⌈⅔·자산 수⌉ (9개면 6개).
- 테스트: DSR 식 대조(scipy) · N=1 이면 PSR · 블록 길이 · 같은 수익이면 차이 0 · 평균 이동 검출 · 다자산 NaN · 시행 중복 제거 ·
  규칙 6개 × 시나리오 3개 전체 실행. 전체 95 passed, 1 skipped.

## S6. P3-1 재학습 일정 · 가중치 경로 (`long_bias/schedule.py`, `long_bias/predict.py`)

- `periods`, `train_mask`, 가중치 공급자 `Uniform` · `GFExp(half_life_years)`, `normalize_weights`, `weight_hash`.
- `run_rolling(..., retrain_freq="Y"|"Q"|"M", weight_provider=None)`, `fit_predict(..., sample_weight=None)`,
  `_task_key(..., schedule=None)`.
- 새 CLI: `--retrain {Y,Q,M}`, `--reweight {none,gfexp:H}`.
- 결정
  - 연 1회 · 가중치 없음은 기존 코드 경로를 그대로 타서 캐시 키도 같습니다(기존 `out/long_bias/cache` 를 그대로 씀).
    그 밖에는 캐시 키에 {재학습 주기, 공급자 이름, sample_weight sha1} 을 더합니다.
  - Uniform 은 sample_weight 를 넘기지 않습니다. 평균 1 로 정규화한 1 벡터를 넘겨도 결과가 같음을 테스트로 확인했습니다.
  - GFExp 의 나이는 (기간 시작 − 목표 날짜) / 365.25 년입니다.
- 테스트: Y + Uniform == 기존 결과(비트 단위) / Y 기간 = split_masks / Q · M 기간의 평가 행 합집합 == 기존 평가 행, 기간끼리
  겹치지 않음 / 모든 학습 행의 목표 날짜 < 기간 시작 / 가중치 · 일정이 바뀌면 캐시 키가 바뀜. 전체 102 passed, 1 skipped.

## S7 · S8. P3-2 패널 · 프록시 · 성과 행렬, P3-3 메타모델 (`long_bias/reweight/`)

- `panel.build_panel` (z = R / σ60, 달력 월 · 분기 조각), `proxy.fit_segment_proxies` (조각 내부 표준화 + 배치
  `torch.linalg.solve`, float64), `proxy.perf_matrix`, `meta.make_meta_tasks`, `meta.TimeWeightMeta`, `meta.TaskLoss` ·
  `meta.batch_loss` (패딩 + 마스크 배치), `meta.fit_dynamic`.
- 환경: 이 작업 환경(클라우드 컨테이너)에는 GPU 가 없어 CPU torch 2.x 로 돌렸습니다. `proxy.torch_env()` 가 torch 판 ·
  CUDA 빌드 · capability(12, 0) · cu128 이상 여부를 기록하고, GPU 가 없으면 CPU 로 계속합니다(가이드 S7 대로). Blackwell
  장비에서는 `--device cuda` 로 같은 코드를 씁니다.
- 결정
  - 저장하는 perf 는 행 평균을 빼지 않은 원래 값(자기 조각 = NaN)입니다. 행 평균 제거 · 0 채움은 메타 태스크가 쓸 수 있는
    열(학습창 조각)만 골라 그때 합니다. 전체 행 평균을 미리 빼면 미래 조각의 프록시가 과거 블록 행에 섞이기 때문입니다.
    그래서 "블록 b 이후 교란 시 perf 불변" 테스트는 perf[:b, :b] 로 확인합니다.
  - 특징의 결측(기술지표 앞쪽 warmup)은 조각 표준화 후 0(= 조각 평균)입니다. 프록시로 다른 블록을 예측할 때도 결측 특징은
    프록시 조각의 평균으로 둡니다.
  - 리지의 절편은 벌점에서 뺍니다. 메타 손실의 가중 리지는 조각별 Gram 충분통계로 풉니다(행 단위 계산과 수치상 같음).
  - 엠바고: 테스트 시작보다 2 거래일 앞선 날짜 이전에 끝난 블록만 히스토리로 씁니다. 달력 월 블록이면 바로 앞 달은 빠지고
    그 앞 30개월(lite 는 8분기)을 씁니다.
  - 메타 학습은 Qlib 처럼 태스크마다 Adam 한 걸음(batch_size 1)이고, (평가 연도, 메타 시드) 학습을 프로세스로 나눠 돌립니다
    (결과는 n_jobs 와 무관함을 테스트로 확인). 에폭 0(초기값)도 후보에 넣어 검증 손실이 가장 낮은 에폭을 씁니다.
- 테스트: σ60 · z 정의 / 패널 미래 교란 / 조각 계수 = 넘파이 리지, 다른 조각 교란에 불변 / perf = 넘파이 단순 구현
  (atol 1e-8) / perf[:b, :b] 미래 교란 불변 / 메타 태스크의 히스토리 · 학습 조각이 모두 테스트 전 / clip_weight = 1 이면
  가중치 1 / 연도 Y 모델은 Y 이전에 끝난 태스크만 / 합성 데이터에서 최근 조각 가중치 증가 / 병렬 = 직렬.

## S9. P3-4 적용 · 실험 러너 (`long_bias/reweight/ddgda.py`, `baselines.py`, `run_reweight.py`, `configs/`)

- `DDGDAProvider(config, datasets, feature_cols, eval_years)`: schedule 의 가중치 공급자 인터페이스. 조각 가중치는 달력
  기준이라 모든 자산이 같은 날짜에 같은 가중치를 받습니다. 프록시가 없는 조각의 행은 직전 조각 가중치를 받습니다.
- `configs/reweight_qlib.json` (seg M, H 30, IC, 월 재학습), `configs/reweight_lite.json` (seg Q, H 8, MSE, 분기 재학습).
- `run_reweight.py --variants rr_y,rr_m,gfexp_m,ddgda_qlib,ddgda_lite`: 변형별 PredictionSet → P1 과 같은 규칙 · 시나리오로
  평가 → `decision_summary.csv`, `p1_verdict.csv`, `p3_verdict.csv`, `segment_weights_*.csv.gz`, `segment_weight_sd.csv`,
  `meta_*.json`(연도별 선형층 계수 · k · 손실 곡선), `weights_*.png`(히트맵), `weight_sd.png`, `timings.json`, `summary.md`.
  `--meta-only EWA,EWH,...` 로 메타 전용 자산을 패널에만 넣습니다.
- 결정
  - gfexp_m 반감기 {2, 4, 7} 년은 자산 · 특징 묶음마다 과거 평가 연도의 주 시나리오(5bp, next_close) Update Sharpe 로 매년
    고릅니다(첫해 4년). 선택 자체도 시행 수에 넣습니다.
  - P3 판정의 "넘는다"는 자산 평균 전체 구간 Sharpe 비교이고, 자산 공동 부트스트랩 구간을 함께 적습니다.
- 스모크(자산 2개, 평가 2015–2017, 시드 2, 나무 200): 아래 "실행 결과" 참고.

## S10. 실행 결과

- 기본 실행 재현성: 작업 전 코드(ac83231)와 현재 코드로 같은 캐시를 써서 9개 자산 × D · W · M × paper · ti × 시드 20 기본
  실행과 `--cost-bps 5 --delay 1` 실행을 돌려 summary · threshold_curve · yearly · update_thresholds · improvement 가
  바이트 단위로 같음을 확인했습니다.
- P1 매트릭스(`scripts/run_p1_matrix.sh`, 시드 20): 학습 786개 모두 캐시 적중(재학습 없음), 결정 규칙 × 시나리오 3개 평가
  1,021초(4코어). 채택 기준을 모두 채운 조합 없음. 표는 `results/upgrade_p1_p3/summary.md`.
- P3 스모크(`run_reweight.py --smoke`): 학습 캐시 없이 2분 55초(4코어 CPU), 캐시가 있으면 2분 7초.
- 시드 20 재확인(S10-4)은 기준을 충족한 조합만 대상이라 P1 에서는 돌릴 것이 없습니다.
- P3 전체(`python run_reweight.py --out out/reweight --n-jobs 4`, 9개 자산 일간 · paper · ti · 시드 5): 12,287초(4코어 CPU,
  GPU 없음). 학습 시간 rr_y 148초, rr_m 1,647초, gfexp_m 5,131초(반감기 3개), ddgda_qlib 2,110초(메타 학습 그룹당 2~3분),
  ddgda_lite 689초.
- DSR 수정: 첫 실행의 `decision_summary.csv` 에서 DDG 변형만 DSR 중앙값이 0.9 로 높았습니다. gfexp_m 반감기 선택을 시행 수에
  넣는 행(성과 열이 NaN)이 trials.jsonl 에 들어간 뒤로 시행 간 Sharpe 분산이 NaN → SR0 = 0 이 되었기 때문입니다.
  `trial_sharpe_var` 가 NaN 을 빼도록 고쳤고(테스트 추가), 변형을 차례로 평가하며 앞 변형이 그때까지의 시행 수만 보던 것도
  `refresh_dsr` 로 최종 시행 기록 기준으로 맞췄습니다. 학습 · 평가 없이 `run_reweight.py --out out/reweight --resummarize`
  로 다시 계산했습니다(18분, 부트스트랩 포함).
- P3 판정: 고정 θ(50%) · B&H 는 채택 대상에서 뺐습니다(결정 규칙만 비교). 점추정 채택 5건(ti: ddgda_qlib Update · ramp ·
  hedge, paper: aci 두 변형), 차이 +0.001~+0.007, 두 부트스트랩 구간이 모두 0 을 넘는 행 0건, DSR ≥ 0.95 자산 0개. 가중치
  표준편차 중앙값 qlib 0.22 · 0.26, lite 0.13 · 0.11 (paper · ti) 로 균등 가중은 아닙니다. 결론: DDG-DA 효과 없음.
- 시드 20 재확인(S10-4): 점추정 채택 행이 있으나 구간이 모두 0 을 포함해 결론을 바꿀 가능성이 낮고, 이 환경(4코어 CPU)에서
  ti 한 묶음만 해도 약 5시간이라 돌리지 않았습니다. GPU 머신에서 다음으로 확인할 수 있습니다:
  `python run_reweight.py --variants rr_m,gfexp_m,ddgda_qlib --feature-sets ti --seeds 20 --out out/reweight_s20`
  (paper aci 까지 보려면 `--feature-sets paper,ti --variants rr_m,gfexp_m,ddgda_qlib,ddgda_lite`).

## M1. MetaDA (arXiv 2401.03865) 이식 (`long_bias/reweight/metada.py`, `configs/metada.json`)

Huang 등, "Incremental Learning of Stock Trends via Meta-Learning with Dynamic Adaptation"(2024)의 방법을 P3 와 같은 틀에서
비교했습니다. 새 변형은 `run_reweight.py --variants ...,metail_m,metada_m` 으로만 켜지고, 기본 `--variants`(rr_y · rr_m ·
gfexp_m · ddgda_qlib · ddgda_lite)는 그대로입니다.

- 논문 → 이 저장소
  | 논문 | 여기 |
  |---|---|
  | 적응 주기 T_ada = 15 거래일, 과제 = 그 사이 데이터 | 달력 월 조각 (`reweight.panel`, 모든 평가 자산 + `--meta-only`) |
  | 표본 임베딩 = 예측기 인코더 | LightGBM 에 은닉층이 없어 고정 항등 인코더: 특징을 자산별로 표준화 (평가 연도 Y 이전 행의 평균 · 표준편차) |
  | 과제 임베딩 (식 4–5, 주의 집계) | 그대로 (V1 q×q + ε, V2 q×p, v3, p = 16) |
  | 추론 네트워크 (단층 GRU), triplet 손실 γ = 1 | 그대로 (L = 12 개월, 은닉 32, Adam 1e-3, 배치 16) |
  | 검증 구간 예측 성과로 조기 종료 | 시간순 뒤 20% 기준 과제의 triplet 손실로 조기 종료 (인내 15, 최대 100 에폭, 에폭 0 포함) |
  | h* = argmin ‖E_h − E_p‖ (기억 = 이전 과제) | 기억 = 기간 시작 전 14년 안의 조각, 최신 조각 제외 |
  | κ = 80 신뢰도 | 학습 기준 과제의 최근접 기억 거리 분포의 80 분위수 τ 이하일 때만 D_h* 를 넣음 (논문 문장이 모호해 정한 해석) |
  | 예측기 한 걸음 미세조정 (식 13) | 체인 원점수를 init_score 로 받아 나무 10 개(학습률 0.02, 잎 4, 깊이 2, 최소 표본 5)를 D_tr ∪ D_h* 로 학습, 그달 예측 후 버림 |
  | 온라인 한 걸음 (식 15) | 아직 학습에 없던 최신 달 행으로 나무 10 개를 체인에 덧붙임. 체인은 매년 기본 모델(14년 창, rr_y 와 같은 파라미터 · 시드)에서 다시 시작 |
  | 데이터 · 라벨 어댑터 (식 10–12), MAML 메타 학습 | 옮기지 않음 (미분 가능한 예측기가 필요) |
  | MetaIL (Table 2 ablation) | `metail_m`: 같은 적응에서 D_h* 만 뺌 |
- 과제 추론 모듈은 평가 연도마다 그해 1월 1일 전에 끝난 조각으로만 학습합니다. 기간 시작 P 의 선택은 P 이전 달의 임베딩만 씁니다.
  결과는 `OUT/reweight_cache/metada_*.npz` 에 저장해 다시 씁니다.
- 출력: `metada_verdict.csv` (후보 − 다른 모든 변형의 자산 평균 Sharpe 차이 · 자산 공동 부트스트랩 95% 구간 · DSR ≥ 0.95 자산
  수 · h* 사용 비율 · 채택), `metada_selection_D_{fs}.csv` (기간별 h* · 거리 · τ · 사용 여부), `metada_meta_D_{fs}.json`
  (연도별 최적 에폭 · τ · 검증 적중률 · 손실 곡선), summary.md 의 "MetaDA 판정" 절.
- 채택 기준: 결정 규칙(Update · P1 규칙)에서 후보의 자산 평균 전체 구간 Sharpe 가 같은 실행의 다른 모든 변형(rr_y · rr_m ·
  gfexp_m · ddgda_qlib · ddgda_lite · 다른 후보)보다 높을 것. 구간 하한 > 0 과 DSR 은 함께 적습니다(P3 와 같은 방식).
- 시행 기록: 새 변형도 `evaluate_scenarios` 가 trials.jsonl 에 (변형, 규칙, 시나리오) 마다 기록하므로 DSR 의 시행 수에 들어갑니다.
  적응 강도 · κ · L 을 바꿔 다시 돌릴 때는 설정 파일의 `name` 을 바꿔야 시행 수에 따로 잡힙니다(같은 이름이면 한 번만 셈).
- 기본 실행 불변: 작업 전 코드와 새 코드로 `run_reweight.py --smoke` 를 같은 데이터로 돌려 decision_summary · p1/p3_verdict ·
  theta_yearly · segment_weight_sd · run_config 가 바이트 단위로 같고, strategy_returns · segment_weights(.gz)는 내용이 같음을
  확인했습니다(gzip 머리글 시각만 다름). trials.jsonl 은 줄 순서만 다릅니다(기존 코드의 gfexp 반감기 선택 행이 파이썬 set
  순서로 쓰여 실행마다 순서가 바뀜, 내용은 같음). `run_long_bias.py` 와 그것이 쓰는 모듈은 바꾸지 않았습니다.
- 테스트 (`tests/test_metada.py`): 적응 나무 0 개 = rr_y 예측 / 기간 시작 이후 라벨 교란 시 그 전 달 예측 불변 / h* 는 최신
  조각보다 앞서고 기억 창 안 / P 이후 데이터 교란 시 선택 · τ 불변 / 캐시 왕복 / 평가 행 = rr_y 평가 행 / 러너 전체 실행
  (판정 · 시행 기록 · resummarize) / 기본 변형 목록 불변.

### M1 실행 결과

- 명령: `python run_reweight.py --variants rr_y,rr_m,gfexp_m,ddgda_qlib,ddgda_lite,metail_m,metada_m --seeds 3 --out out/metada_s3 --n-jobs 4`
  (9개 자산 일간, paper · ti, 평가 2011–2025, KOSDAQ 2015–2025). 4코어 CPU 15,280초. 정리본은 `results/upgrade_metada/`.
- 시드: P3 전체 실행(시드 5)보다 줄인 3 입니다(GPU 없는 4코어에서 7개 변형을 한 번에 돌리려고). 그래서 rr_y · rr_m · gfexp_m ·
  ddgda 수치는 `results/upgrade_p1_p3/p3` 와 조금 다릅니다(시드 수 · Yahoo 수정주가 재다운로드).
- 학습 시간: metail_m 136초, metada_m 344초(과제 추론 모듈 학습 약 100초 × 특징 묶음 2개 포함)로 rr_m 1,252초 · gfexp_m 4,128초 ·
  ddgda_qlib 2,006초보다 훨씬 짧습니다(논문 Table 3 의 효율 주장과 같은 방향).
- 과제 추론 모듈: 검증 적중률(예측 임베딩이 다음 달에 음성 중앙값보다 가까운 비율) paper 0.74–0.91, ti 0.91–1.00.
  h* 사용 비율(κ = 80 통과) paper 0.88, ti 0.93. 고른 달은 기간 시작보다 평균 6.7년 앞(중앙값 6.8 · 7.2년)이고 한 달에 몰리지 않습니다.
- 주 시나리오(5bp/next_close) 자산 평균 전체 구간 Sharpe, Update: paper rr_y 0.374 · rr_m 0.375 · gfexp_m 0.375 · ddgda_qlib 0.388 ·
  ddgda_lite 0.382 · metail_m 0.360 · metada_m 0.363, ti 0.385 · 0.372 · 0.375 · 0.374 · 0.364 · 0.368 · 0.372 (B&H 0.428).
- MetaDA 판정: 점추정으로 다른 모든 변형을 넘는 결정 규칙 행 5개(ti hysteresis · aci 는 metada_m, paper hysteresis · ev_band 와
  ti ev_band 는 metail_m). 하지만 모든 비교의 95% 구간 하한이 0 을 넘는 행은 0개이고, DSR ≥ 0.95 인 자산도 0개입니다(DSR 최대
  0.80–0.85). h* 효과(metada_m − metail_m)는 규칙마다 −0.033 ~ +0.013 이고 구간은 모두 0 을 포함합니다. 위 행들의 Sharpe
  (0.376–0.394)도 B&H 0.428 보다 낮습니다. 결론: MetaDA · MetaIL 효과 없음, 현행(rr_y + Update) 유지.
- 확인하지 않은 것: 시드 20 재실행, 적응 강도(나무 수) · κ · L 민감도. 민감도를 돌리면 시행 수가 늘어 DSR 이 더 낮아집니다.
  다른 장비에서 시드를 늘려 확인하려면:
  `python run_reweight.py --variants rr_y,rr_m,gfexp_m,ddgda_qlib,ddgda_lite,metail_m,metada_m --seeds 20 --out out/metada_s20 --n-jobs <코어 수>`
  (LightGBM 은 CPU 로 돌고, GPU 는 DDG-DA · MetaDA 의 torch 부분에만 쓰입니다: `--device cuda`. 4코어 기준 약 17시간, 그중 gfexp_m 이 약 절반.)

### M1 결과 분석 (같은 학습 캐시에서 예측을 다시 읽어 계산)

- 예측 품질: 자산 평균 일별 로그손실은 rr_y 0.716 (paper) · 0.725 (ti) 로 이미 기저율(0.691)보다 나쁘고, AUC 는 모든 변형이
  0.507–0.510 입니다. 증분 적응은 p̂ 의 표준편차를 0.115 → 0.152–0.158 (paper), 0.129 → 0.174–0.181 (ti) 로 키우고
  로그손실을 0.739–0.766 으로 더 나쁘게 합니다. rr_y 와의 p̂ 상관은 rr_m 0.91, metail_m 0.66, metada_m 0.70 입니다.
  즉 한 달치(약 21행) 데이터로 덧붙인 나무는 신호보다 잡음을 더 많이 학습합니다.
- h* 의 효과: metada_m 은 h* 를 넣은 달에 metail_m 보다 월 로그손실이 낮습니다(paper −0.0046, t −5.9; ti −0.0078, t −8.0).
  그러나 h* 대신 기억 창에서 무작위로 고른 달을 같은 달들에 넣은 대조군(시드 2개)도 −0.0057 ~ −0.0070 (t −6.7 ~ −8.8) 으로
  같은 크기입니다. 개선은 "적응 데이터가 두 배가 되어 덜 과적합"한 효과이고, 과제 추론 모듈이 비슷한 과거를 골라서가 아닙니다.
  Update 전체 구간 Sharpe 도 무작위 대조군 0.364 · 0.365 (paper), 0.368 · 0.374 (ti) 로 metada_m (0.363 · 0.372) 과 같습니다.
- 점추정 채택 행(hysteresis · aci · ev_band)은 적응이 키운 p̂ 변동을 상태형 규칙이 걸러 주는 경우로 보입니다. metail_m 은 ti
  Update 회전율이 연 25.6회로 rr_y 20.5회보다 많고, 연도별 Sharpe 차이(metada_m − rr_y)는 해마다 부호가 바뀝니다.
- 실행 시나리오: 비용 0 · 당일 종가 체결에서는 모든 변형의 Update 가 B&H 를 넘지만(예: ti rr_y 0.559 vs 0.429), 5bp ·
  다음 종가에서는 모두 B&H 아래로 내려갑니다. 변형 간 차이(±0.03)보다 체결 가정의 차이(±0.15)가 훨씬 큽니다.

### M1-US. 미국 지수 (^GSPC · ^IXIC · ^NDX · ^SOX)

- 명령: `python run_reweight.py --tickers ^GSPC,^IXIC,^NDX,^SOX --variants rr_y,rr_m,gfexp_m,ddgda_qlib,ddgda_lite,metail_m,metada_m --seeds 3 --out out/metada_us_s3 --n-jobs 4`
  (가격지수, 배당 미포함, 평가 2011–2025, 4코어 6,933초). 패널(DDG-DA · MetaDA 메타 학습)도 이 4개 지수만 씁니다. 정리본은 `results/upgrade_metada_us/`.
- 5bp/next_close 자산 평균 Sharpe: B&H 0.791. Update: paper rr_y 0.752 · rr_m 0.761 · gfexp_m 0.738 · ddgda_qlib 0.758 ·
  ddgda_lite 0.729 · metail_m 0.743 · metada_m 0.754, ti 0.754 · 0.752 · 0.744 · 0.710 · 0.731 · 0.754 · 0.767.
  자산별로 B&H 를 넘는 Update 는 ^GSPC(일부 변형)와 ^IXIC ti metada_m 정도이고, ^NDX · ^SOX 는 모든 변형이 B&H 아래입니다.
- MetaDA 판정: 점추정 채택 7행. 그중 ti · ev_band metada_m (0.784) 만 rr_m · gfexp_m · ddgda 두 개 · metail_m 대비 구간 하한이
  0 위지만, rr_y 대비 구간은 [−0.030, +0.167] 이고 B&H(0.791)보다 낮습니다. ev_band 는 변형마다 0.65–0.78 로 흔들리고, 무작위
  과거 달 대조군도 0.739 · 0.707 이라 이 한 행은 다중 비교 속의 잡음으로 봅니다. DSR ≥ 0.95 는 plateau metail_m 의 ^NDX 1개뿐인데,
  ^NDX 는 B&H 자체의 DSR 이 0.962 라 시장 상승을 반영한 값입니다.
- 예측 품질은 G7 결과와 같은 양상입니다: AUC 0.510–0.513, 로그손실 rr_y 0.715 · 0.725 (기저율 0.688), 적응 후 p̂ 표준편차
  0.119 → 0.155–0.162 (paper). h* 의 월 로그손실 개선(−0.0053 · −0.0055)은 무작위 달 대조군(−0.0043 ~ −0.0072)과 같은 크기입니다.
- 결론: 미국 지수에서도 MetaDA · MetaIL 채택 근거 없음.
