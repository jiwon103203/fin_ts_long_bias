# fin_ts_long_bias

Masutani, Iwata, Kumagai (APIEMS 2026) **"Directional Prediction of ETFs Using Machine Learning and a Long-Bias Strategy Based on an Asymmetric Threshold"** 를 일간 · 주간 · 월간 데이터로 실험합니다. 논문 특징만 쓰는 버전과, [kosdaq_ti](https://github.com/jiwon103203/kosdaq_ti)의 기술지표 10개를 더한 버전을 함께 돌립니다.

논문의 주장은 다음과 같습니다. 금융 시계열은 신호 대 잡음비가 낮아 상승 확률 p̂이 50% 근처에서 흔들리고, 시장에는 장기 상승 편향이 있습니다. 그래서 매매 임계값 θ를 50%보다 낮추면(롱 바이어스) 약한 하락 예측(잡음)은 무시하고 강한 하락 예측에서만 현금으로 피할 수 있습니다. 그러면 B&H의 상승 추세 수익을 지키면서 하락 일부를 피해 Sharpe가 오릅니다.

## 실행

```bash
pip install -r requirements.txt
python run_long_bias.py                                              # G7 ETF + KOSPI · KOSDAQ, 일 · 주 · 월, paper · ti, 시드 20
python run_long_bias.py --universe g7 --freqs D --feature-sets paper # 논문 재현만
python run_long_bias.py --tickers ^KS11,^KQ11 --freqs W,M            # 한국 지수, 주간 · 월간
python run_long_bias.py --seeds 3                                    # 빠른 확인
python run_long_bias.py --cost-bps 5 --delay 1                       # 거래비용 · 체결 지연 민감도
python run_long_bias.py --tickers my_index.csv                       # 로컬 csv (date, close [, open, high, low, adj close])
pytest tests                                                         # 특징 식 · 미래 정보 미사용 · 분할 · 전략 · 전체 실행
```

전체 실행(9개 자산 × 3 주기 × 2 특징 묶음 × 평가 연도 × 시드 20 = 학습 약 15,700회)은 4코어에서 약 40분 걸립니다. 대부분 일간 학습(1회 약 1초)입니다. 학습 결과는 `out/.../cache/`에 저장되므로, 같은 데이터와 설정으로 다시 돌리면 임계값 · 업데이트 규칙 · 비용만 바꿔도 몇 초면 끝납니다.

## 논문을 그대로 따른 부분

| 항목 | 설정 |
|---|---|
| 대상 | G7 ETF: SPY · EWJ · EWU · EWG · EWQ · EWC · EWI (yfinance 수정종가) |
| 특징 (`paper`) | R_t, MA_{t,5}, MA_{t,20}, σ_{t,10} (표본표준편차) — 식 2–4 |
| 목표 | y_{t+1} = 1[R_{t+1} > 0] — 식 5 |
| 모델 | LightGBM, Table 2: learning_rate 0.02, n_estimators 1000, max_depth 4, num_leaves 15, min_child_samples 30, subsample 0.8, colsample_bytree 1.0. 목적함수는 logloss, early stopping 없음 |
| 검증 | rolling window 15년(학습 14년 + 평가 1년)을 1년씩 이동, 평가 2011–2025 |
| 시드 | 20개. 성과는 시드별로 낸 뒤 평균 |
| 매매 | p̂_{t+1} ≥ θ면 자산 전부, 아니면 현금(수익 0). θ = 0, 1, …, 50%. θ = 50%는 대칭 전략, θ = 0%는 B&H |
| 업데이트 전략 | 과거에 Sharpe가 가장 높았던 θ를 다음 해에 쓰고 매년 갱신 |
| 성과 (Table 3) | 평가 연도별 최종 수익배수와 연율화 Sharpe(무위험금리 0)를 연도 · 시드로 평균 |

## 논문에 적혀 있지 않아 정한 부분

**연도 경계 (`--boundary`)** — 논문 Table 3의 B&H 값은 모델과 무관합니다. 그래서 데이터와 성과 정의를 확인하는 기준으로 썼습니다. 매년 첫 거래일 수익률을 빼면 7개 ETF 모두 논문 값과 맞습니다. 표본을 특징 날짜(t)와 목표 날짜(t+1)가 모두 그 해에 있는 것으로 잡았다는 뜻입니다.

| 연도 경계 | SPY ret / Sharpe | EWJ | EWQ | 7개 오차 합 |
|---|---|---|---|---|
| 논문 Table 3 | 1.1469 / 1.1903 | 1.0689 / 0.5408 | 1.0831 / 0.6065 | |
| 첫 거래일 제외 (`paper`) | 1.1463 / 1.1875 | 1.0686 / 0.5396 | 1.0828 / 0.6050 | 0.019 |
| 첫 거래일 포함 (`full`) | 1.1486 / 1.1929 | 1.0718 / 0.5538 | 1.0835 / 0.5968 | 0.048 |

기본값 `auto`는 일간에서 `paper`, 주간 · 월간에서 `full`입니다. 월간에서 `paper`를 쓰면 매년 1월(12개 중 1개)이 빠지기 때문입니다.

**LightGBM 배깅 (`--subsample-freq`)** — `subsample=0.8`은 `subsample_freq`가 0(LightGBM 기본값)이면 동작하지 않습니다. 그러면 colsample_bytree = 1.0과 겹쳐 학습에 난수가 없어지고, 시드 20개가 모두 같은 결과를 냅니다. 논문이 시드 평균을 낸 취지에 맞추어 기본 `subsample_freq=1`로 배깅을 켰습니다. `--subsample-freq 0`이면 LightGBM 기본 동작이 됩니다.

**업데이트 전략** — 논문은 "초기 윈도우에서는 θ를 고를 과거 데이터가 충분히 쌓이지 않았다"고만 씁니다. 그래서 다음과 같이 정했습니다.
- 평가 연도 Y의 θ는 그 이전 평가 연도들(표본 밖 예측)에서 연도별 Sharpe 평균이 가장 높은 θ입니다. 시드마다 따로 고릅니다.
- 첫 평가 연도(2011)는 θ = 50%입니다(`--update-first`).
- 동점이면 가장 낮은 θ(롱 바이어스가 가장 강한 쪽)를 고릅니다. 과거에 한 번도 하락 신호가 나지 않은 θ들은 과거 성과가 B&H와 똑같아 동점이 됩니다.
- `--update-lookback k`는 최근 k년만 씁니다(0 = 전부 누적). `--update-metric pooled`는 과거 수익률을 이어 붙인 Sharpe로 고릅니다.

**그 밖**
- 한 해 내내 현금이라 표준편차가 0이면 그 해 Sharpe는 0입니다.
- 평가 연도는 원자료가 학습 창 첫날을 덮는 해만 씁니다. KOSDAQ(^KQ11, 2000-10~)은 2015년부터입니다.
- Yahoo의 수정주가는 내려받을 때마다 상대오차 1e-6 수준으로 다릅니다. LightGBM 예측은 이 정도 차이에도 바뀝니다(시드 2개 · 6년 기준 Sharpe가 0.07 차이 난 적이 있습니다). 그래서 처음 받은 데이터를 `data/`에 저장하고 같은 파일을 계속 씁니다(`--refresh-data`로 다시 받기).

## 주간 · 월간

일간 데이터를 주(월~금, 날짜 = 그 주 마지막 거래일) · 달력 월 봉으로 바꾼 뒤 같은 식을 적용합니다. 창은 모두 '기간' 단위입니다.

| | 일간 `D` | 주간 `W` | 월간 `M` |
|---|---|---|---|
| 예측 대상 | 다음 거래일 | 다음 주 | 다음 달 |
| MA5 · MA20 · σ10 | 5 · 20 · 10거래일 | 5 · 20 · 10주 | 5 · 20 · 10개월 |
| 학습 표본 (14년) | 약 3,500 | 약 730 | 약 168 |
| 평가 표본 (1년) | 약 250 | 52 | 12 |
| 연율화 | 252 | 52 | 12 |
| 연도 경계 (`auto`) | 첫 거래일 제외 | 포함 | 포함 |

- 월간은 학습 표본이 168개뿐인데 나무 1000개 · min_child_samples 30을 그대로 씁니다. 연도별 Sharpe도 월 12개로 계산해 잡음이 큽니다.
- MA20을 계산하려면 20개월이 필요합니다. 그래서 EW* ETF(1996-03~)의 월간 표본은 1997-12부터, KOSPI(1996-12~)는 1998-09부터 시작합니다. 첫 학습 창이 14년보다 1~2년 짧습니다.

## 기술지표 버전 (`ti`)

`paper` 4개에 kosdaq_ti의 10개 지표를 입력 창 n = 5, 20(기간 단위, `--ti-windows`)으로 더해 24개 특징을 씁니다. 식은 kosdaq_ti `ti_forecast/indicators.py`를 그대로 옮겼습니다(`long_bias/indicators.py`).

| 지표 | 식 (OHLC) |
|---|---|
| SMA · EMA | C / SMA_n(C) − 1, C / EMA_n(C) − 1 |
| ATR | Wilder_n(TR) / C |
| ADX | Wilder_n(DX) |
| CCI | (TP − SMA_n TP) / (0.015 · 평균편차) |
| ROC | C_t / C_{t−n} − 1 |
| RSI | Wilder 평활 |
| Williams %R, Stochastic %K · %D | n기간 최고 · 최저 기준, %D = EMA_3(%K) |

- 고가 · 저가가 모든 행에 있으면 OHLC 원식을 씁니다. 하나라도 없으면 종가 전용(고가 = 저가 = 종가) 식을 씁니다. yfinance의 수정 OHLC는 모두 있어 OHLC 원식을 씁니다.
- 학습 행은 `paper`와 같습니다. 논문 특징이 계산되는 행만 쓰고, 긴 창 지표 앞쪽의 NaN(warmup)은 LightGBM의 결측 처리에 맡깁니다. 그래서 두 버전의 차이는 특징만의 차이입니다.

## 대상

| 티커 | 자산 | 일간 데이터 시작 | 첫 평가 연도 |
|---|---|---|---|
| SPY | 미국 S&P 500 ETF | 1993-01 | 2011 |
| EWJ · EWU · EWG · EWQ · EWC · EWI | iShares MSCI 일본 · 영국 · 독일 · 프랑스 · 캐나다 · 이탈리아 | 1996-03 | 2011 |
| ^KS11 | KOSPI (가격지수, 배당 미포함) | 1996-12 | 2011 |
| ^KQ11 | KOSDAQ (가격지수) | 2000-10 | 2015 |

## 출력 (`--out`, 기본 `out/long_bias/`)

| 파일 | 내용 |
|---|---|
| `summary.md` | 주기 × 특징 묶음별 전략 표, 업데이트 전략 개선율(Table 4), 기술지표 추가 효과, 논문 Table 3 비교 |
| `summary.csv` | (주기, 특징 묶음, 자산) × 전략(B&H · 50% · Update · Best): avg_return, avg_sharpe, cagr, vol, sharpe_full, mdd, accuracy, frac_long, trades_per_year |
| `threshold_curve.csv` | θ별 같은 지표 + 예측 상승 · 하락일 평균 수익률(`ret_up`, `ret_down`, 논문 slide 15 · 27), 연간 하락 신호 수 |
| `yearly.csv` | 평가 연도 × 전략 수익 · Sharpe, 업데이트 전략이 고른 θ |
| `update_thresholds.csv` | 시드 × 평가 연도별 업데이트 θ |
| `improvement.csv` | 업데이트 · 사후 최적 Sharpe의 대칭 · B&H 대비 개선율 |
| `feature_set_comparison.csv` | 같은 전략의 ti − paper Sharpe |
| `paper_check.csv` | 일간 · paper 결과와 논문 Table 3 |
| `predictions.csv.gz` | 일별 표본 밖 예측(시드 평균 · 표준편차), 실제 수익률 |
| `sharpe_by_threshold_*.png` | θ 50% → 0% · B&H · Update 별 평균 Sharpe (논문 Fig. 2) |
| `equity_*.png` | 평가 연도를 이어 붙인 누적 수익배수 (논문 slide 11) |
| `strategy_sharpe_*.png` | 자산별 전략 Sharpe (논문 slide 13–14) |

`sharpe_full` · `cagr` · `mdd`는 평가 연도를 이어 붙인 전체 구간 값입니다. 논문식 `avg_sharpe`(연도별 Sharpe의 평균)는 같은 수익률이라도 전체 구간 Sharpe보다 높게 나옵니다(SPY B&H 1.19 vs 0.85). 그래서 두 값을 함께 봐야 합니다.

## 구조

```
run_long_bias.py        진입점 (CLI)
long_bias/
  data.py               yfinance · csv 로드, 캐시, 일간 → 주간 · 월간
  indicators.py         10개 기술지표 (kosdaq_ti 와 같은 식)
  features.py           논문 특징 · 기술지표 · 학습 표본 (목표 날짜 색인, d-1 특징)
  predict.py            rolling window · LightGBM · 연도 경계 · 학습 캐시 · 병렬
  strategy.py           θ 격자 전략 · 업데이트 전략 · 연도별 / 전체 구간 성과
  report.py             표 · 그림 · summary.md
tests/                  특징 식 · 미래 정보 미사용 · 분할 · 전략 · 업데이트 규칙 · 전체 실행
```
