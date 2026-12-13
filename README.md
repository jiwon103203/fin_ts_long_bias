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
python run_long_bias.py --tickers KOSPI=data/kospi_data.xlsx,KOSDAQ=data/kosdaq_data.xlsx --out out/long_bias_kr   # DataGuide 엑셀
pytest tests                                                         # 특징 식 · 미래 정보 미사용 · 분할 · 전략 · 전체 실행
```

전체 실행(9개 자산 × 3 주기 × 2 특징 묶음 × 평가 연도 × 시드 20 = 학습 약 15,700회)은 4코어에서 약 15분 걸립니다. 학습 결과는 `out/.../cache/`에 저장됩니다. 같은 데이터와 설정이면 θ 격자 · 업데이트 규칙 · 비용 · 지연만 바꿔 다시 돌려도 30초 안팎이면 끝납니다. 다른 `--out`에서 같은 학습을 쓰려면 `--cache-dir out/long_bias/cache`를 줍니다.

```bash
python run_long_bias.py --out out/long_bias_cost5 --cache-dir out/long_bias/cache --cost-bps 5   # 재학습 없이 비용만 바꿈
```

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
| KOSPI · KOSDAQ (DataGuide `.xlsx`) | 같은 지수, 시가 · 고가 · 저가 포함 | 1990-01 · 1996-07 | 2011 |

**파일 입력** — `.xlsx`는 DataGuide 형식(메타데이터 줄 뒤 `D A T E | 종가지수 | 시가지수 | 고가지수 | 저가지수`)이고, 열 순서가 아니라 머리글로 열을 찾습니다. `.csv`는 `date, close` (+ `open, high, low`, `adj close`)입니다. 티커 자리에 `NAME=경로`를 주면 결과에 NAME으로 표시됩니다. DataGuide 데이터는 라이선스 때문에 저장소에 올리지 않습니다(`data/`와 `*.xlsx`는 `.gitignore`).

파일 데이터에서 다음을 처리합니다.
- 시가 = 고가 = 저가 = 종가인 행(KOSDAQ 1996년 147행의 자리채움)과 시가가 고가 · 저가 밖에 있는 행(KOSPI 1992 · 1996년 3행, 전날 값이 복사된 stale 행)은 시가 · 고가 · 저가만 비웁니다. 종가는 그대로 씁니다.
- 기술지표는 시가 · 고가 · 저가가 없는 행만 종가 전용 식(고가 = 저가 = 종가)을 쓰고, 나머지 행은 OHLC 원식을 씁니다. 한두 행이 비었다고 전체를 종가 전용으로 바꾸지 않습니다.
- 1998-12까지 있던 토요일 장은 그대로 거래일로 씁니다(평가 구간과는 겹치지 않고 학습에만 들어갑니다). 주간 봉은 토요일 경계라 토요일 장이 앞선 월~금 주에 묶입니다.
- 종가가 없는 마지막 행(당일 장 마감 전)은 버립니다.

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
| `results/sensitivity.csv` | 기본 · 비용 5bp · 지연 1기간 실행의 전략 성과 (커밋한 결과에만 있음) |
| `predictions.csv.gz` | 일별 표본 밖 예측(시드 평균 · 표준편차), 실제 수익률 |
| `sharpe_by_threshold_*.png` | θ 50% → 0% · B&H · Update 별 평균 Sharpe (논문 Fig. 2) |
| `equity_*.png` | 평가 연도를 이어 붙인 누적 수익배수 (논문 slide 11) |
| `strategy_sharpe_*.png` | 자산별 전략 Sharpe (논문 slide 13–14) |

`sharpe_full` · `cagr` · `mdd`는 평가 연도를 이어 붙인 전체 구간 값입니다. 논문식 `avg_sharpe`(연도별 Sharpe의 평균)는 같은 수익률이라도 전체 구간 Sharpe보다 높게 나옵니다(SPY B&H 1.19 vs 0.85). 그래서 두 값을 함께 봐야 합니다.

## 결과 (`results/`)

기본 설정(시드 20, 비용 0, 지연 0, 평가 2011–2025, KOSDAQ은 2015–2025)으로 돌린 결과입니다. 전체 표와 그림은 `results/long_bias/`에 있습니다(`summary.md`부터 보면 됩니다). 비용 5bp와 체결 1기간 지연 결과는 `results/sensitivity.csv`에 있습니다. DataGuide 엑셀로 돌린 KOSPI · KOSDAQ 결과는 맨 아래 7번과 `results/long_bias_kr/`에 있습니다. 표의 Sharpe는 논문식(연도별 Sharpe의 평균)입니다.

**1. 논문 재현 (일간, 논문 특징)** — 괄호 안은 논문 Table 3 값입니다.

| ETF | B&H | θ = 50% | Update | 사후 최적 θ |
|---|---|---|---|---|
| SPY | 1.188 (1.190) | 1.145 (1.089) | 1.204 (1.194) | 33%: 1.245 (34%: 1.244) |
| EWJ | 0.540 (0.541) | 0.656 (0.604) | 0.573 (0.635) | 47%: 0.706 (42%: 0.681) |
| EWU | 0.600 (0.603) | 0.824 (0.806) | 0.876 (0.876) | 43%: 0.897 (43%: 0.891) |
| EWG | 0.573 (0.575) | 0.797 (0.737) | 0.725 (0.736) | 49%: 0.800 (46%: 0.780) |
| EWQ | 0.605 (0.607) | 0.702 (0.682) | 0.659 (0.636) | 34%: 0.758 (36%: 0.721) |
| EWC | 0.569 (0.572) | 0.590 (0.575) | 0.545 (0.558) | 37%: 0.617 (48%: 0.608) |
| EWI | 0.573 (0.575) | 0.326 (0.297) | 0.437 (0.476) | 0%: 0.573 (0%: 0.575) |

- 모델과 무관한 B&H는 0.003 안에서 맞습니다. 업데이트 전략의 B&H 대비 개선율은 7개 모두 논문과 부호가 같습니다(EWU +46.0% vs 논문 +45.3%, EWG +26.7% vs +27.9%, EWC −4.2% vs −2.4%, EWI −23.8% vs −17.2%). 50% 대비 개선율은 EWJ를 빼고 부호가 같습니다.
- 논문의 잡음 필터 설명도 재현됩니다. θ = 50%에서 하락으로 예측한 날의 평균 수익률은 SPY +0.032%, EWQ +0.014%, KOSDAQ +0.035%로 양수입니다. 사후 최적 θ에서는 −0.14%, −0.20%, −0.18%로 음수가 됩니다. 다만 그 θ에서 하락 신호는 연 7~16회뿐입니다(`summary.md`의 '예측 하락 기간의 평균 수익률' 표).
- 사후 최적 θ는 θ = 0%(B&H)와 50%를 모두 포함한 격자에서 평가구간을 보고 고른 값입니다. 그래서 두 전략보다 나쁠 수 없습니다. 논문의 "6/7 시장에서 둘 다 이김"은 이 구조에서 거의 자동으로 나오므로, 실제로 쓸 수 있는 근거는 업데이트 전략입니다.

**2. 한국 지수 (일간, 논문 특징)** — KOSPI는 B&H 0.396, 50% 0.370, Update 0.452, 사후 최적 45%: 0.533입니다. KOSDAQ(2015–)은 0.369, 0.351, 0.355, 32%: 0.458입니다. KOSPI에서는 업데이트 전략이 두 기준을 모두 넘고, KOSDAQ에서는 둘 사이입니다.

**3. 주기별 (9개 자산 중 이긴 수)**

| 주기 · 특징 | Update > B&H | Update > 50% | 50% > B&H |
|---|---|---|---|
| 일간 · paper | 6 | 5 | 5 |
| 일간 · ti | 7 | 3 | 5 |
| 주간 · paper | 0 | 2 | 4 |
| 주간 · ti | 2 | 3 | 5 |
| 월간 · paper | 0 | 8 | 0 |
| 월간 · ti | 0 | 8 | 0 |

- 월간에서는 θ를 낮출수록 대체로 좋아집니다. 사후 최적 θ는 18개(자산 9 × 특징 2) 중 13개에서 15% 이하로, B&H에 가깝습니다. 업데이트 전략은 대칭 전략보다 낫지만(8/9) B&H는 한 번도 넘지 못합니다.
- 주간에서는 업데이트 전략이 B&H도, 대칭 전략도 대체로 넘지 못합니다. 사후 최적 θ도 paper 기준 9개 중 6개가 16% 이하입니다.
- 정리하면, 대칭 50%보다 θ를 낮추는 쪽이 낫다는 점은 월간에서 가장 뚜렷합니다(Update > 50% 8/9). 일간은 자산마다 다릅니다(5/9, 3/9). 하지만 B&H를 넘는 것은 일간에서만 나타납니다. 주간 · 월간은 50% 전략의 방향 정확도가 상승 비율보다 낮습니다(예: 월간 SPY 0.586 vs 0.694). 학습 표본도 적습니다(월간 약 168개).

**4. 기술지표 추가 (ti, 일간)** — 결과가 엇갈립니다. 좋아진 곳은 SPY Update 1.204 → 1.302, EWI 50% 0.326 → 0.819, KOSDAQ 50% 0.351 → 0.798입니다. 나빠진 곳은 EWJ · EWU · EWG(50%, Update)와 KOSPI Update(0.452 → 0.338)입니다. 주간에서는 ti가 paper보다 B&H에 조금 가깝고, 월간에서는 차이가 없습니다.

**5. 거래비용 · 체결 지연 (일간)** — 일간 50% 전략은 연 약 90~110회, 업데이트 전략은 30~100회 포지션을 바꿉니다.

| 설정 | Update > B&H (paper / ti) | 50% > B&H (paper / ti) |
|---|---|---|
| 비용 0, 지연 0 (논문) | 6 / 7 | 5 / 5 |
| 비용 5bp | 2 / 2 | 0 / 1 |
| 다음 종가 체결 (`--delay 1`) | 1 / 2 | 0 / 2 |

일간의 우위는 비용 5bp만 넣어도 대부분 사라집니다. 하루만 늦게 체결해도 사라지므로 신호의 수명이 하루 정도입니다. 주간 · 월간은 회전율이 낮아 비용 영향이 작지만, 애초에 B&H를 넘지 못합니다.

**6. 통계적 신뢰도** — 평가 연도별 Sharpe 차이(Update − B&H, 15개 연도)의 대응 t값은 일간에서 −1.0 ~ +2.1입니다. t ≥ 1.9인 곳은 EWU(paper 2.0), EWI(ti 1.9), KOSDAQ(ti 2.1)뿐입니다. 자산 9개 × 설정 6개를 본 결과라 이 정도는 우연으로도 나옵니다. 반대로 주간 · 월간에는 B&H보다 나쁜 쪽으로 t ≤ −2인 곳이 있습니다(월간 EWG paper −2.9, 주간 EWU paper −2.4). 그리고 수정주가가 1e-6만큼 달라져도 LightGBM 결과가 바뀔 만큼 예측이 50% 근처에 몰려 있습니다. 그래서 숫자 하나하나보다는 '일간 · 비용 0에서만 B&H를 넘는다'는 패턴으로 읽는 편이 맞습니다.

**7. DataGuide 한국 지수 (KOSPI · KOSDAQ, `results/long_bias_kr/`)** — DataGuide 엑셀(`kospi_data.xlsx` 1990-01-03~, `kosdaq_data.xlsx` 1996-07-01~)을 `--tickers KOSPI=data/kospi_data.xlsx,KOSDAQ=data/kosdaq_data.xlsx`로 읽어 두 지수 모두 2011–2025(15개 연도, 학습 14년)를 평가했습니다. 2번의 yfinance 결과(KOSDAQ은 2015년부터)와 평가 구간이 달라 숫자를 직접 비교할 수 없습니다. 엑셀 원본은 라이선스 데이터라 저장소에 넣지 않았고(`.gitignore`), 예측 파일(`predictions.csv.gz`)도 일별 수익률이 담겨 있어 제외했습니다.

연도별 Sharpe의 평균(논문식)입니다. 사후 최적은 θ와 함께 적었습니다.

| 지수 | 주기 · 특징 | B&H | 50% | Update | 사후 최적 θ |
|---|---|---|---|---|---|
| KOSPI | 일간 · paper | 0.396 | 0.345 | 0.413 | 43%: 0.530 |
| | 일간 · ti | 0.396 | 0.485 | 0.370 | 50%: 0.485 |
| | 주간 · paper | 0.388 | 0.221 | 0.247 | 11%: 0.389 |
| | 주간 · ti | 0.388 | 0.300 | 0.362 | 30%: 0.453 |
| | 월간 · paper | 0.393 | 0.266 | 0.328 | 20%: 0.462 |
| | 월간 · ti | 0.393 | 0.143 | 0.249 | 0%: 0.393 |
| KOSDAQ | 일간 · paper | 0.326 | 0.491 | 0.475 | 46%: 0.553 |
| | 일간 · ti | 0.326 | 0.873 | 0.845 | 50%: 0.873 |
| | 주간 · paper | 0.290 | 0.446 | 0.463 | 44%: 0.486 |
| | 주간 · ti | 0.290 | 0.363 | 0.288 | 37%: 0.373 |
| | 월간 · paper | 0.431 | 0.271 | 0.405 | 32%: 0.475 |
| | 월간 · ti | 0.431 | 0.419 | 0.452 | 19%: 0.569 |

- **KOSPI**: 업데이트 전략이 B&H를 넘는 곳은 일간 paper(0.413 vs 0.396) 하나뿐이고 그 차이도 작습니다. 나머지 5개는 B&H 아래입니다. 사후 최적 θ를 봐도 주간 paper(11%)와 월간 ti(0%)는 사실상 B&H입니다. 일간 ti의 50%(0.485)는 B&H보다 높지만 Update(0.370)는 낮아서, θ를 고르는 쪽이 오히려 손해를 봤습니다.
- **KOSDAQ**: 일간은 paper · ti 모두, 주간은 paper가 B&H를 넘습니다. 월간 paper와 주간 ti에서는 Update가 B&H 아래입니다(월간 ti만 0.452 vs 0.431로 약간 위). 가장 큰 개선은 일간 ti입니다. 50%가 Sharpe 0.873 대 0.326, CAGR 10.4% 대 3.4%, 최대낙폭 −39.5% 대 −53.7%입니다(연도를 이어 붙인 값, 논문식 평균이 아님).
- **비용 · 지연** (`sensitivity.csv`, 일간 50% / Update, B&H는 KOSPI 0.396, KOSDAQ 0.326):

| 지수 · 특징 | 비용 5bp | 다음 종가 체결 |
|---|---|---|
| KOSPI · paper | −0.130 / 0.301 | 0.350 / 0.272 |
| KOSPI · ti | 0.071 / 0.249 | 0.321 / 0.296 |
| KOSDAQ · paper | 0.148 / 0.263 | 0.311 / 0.426 |
| KOSDAQ · ti | 0.571 / 0.543 | 0.578 / 0.502 |

  KOSPI 일간은 비용을 넣거나 하루 늦추면 어느 설정이든 B&H 아래로 내려갑니다. 2번의 G7 결과와 같은 패턴입니다. KOSDAQ 일간 ti는 비용 5bp와 1기간 지연에서도 0.50~0.58로 B&H(0.326)를 넘고, KOSDAQ paper는 다음 종가 체결의 Update(0.426)만 B&H 위입니다. 주간 · 월간은 회전율이 낮아 비용 영향이 작지만 B&H를 넘지 못하는 곳이 많습니다.
- **통계적 신뢰도** (`paired_tests.csv`, 연도별 Sharpe 차이 Update/50% − B&H의 대응 t, 15개 연도): 눈에 띄는 것은 KOSDAQ 일간 ti뿐입니다(50% t = 3.57 · p = 0.003, Update t = 3.50 · p = 0.004, 15개 중 12개 연도에서 B&H보다 높음). 24개 검정을 봤으니 Bonferroni 기준(p < 0.002)에는 미치지 못합니다. 나머지 22개 가운데 |t| ≥ 1.2인 것은 KOSPI 월간 ti Update(t = −1.78) 하나뿐입니다. 표본이 15개 연도라 검정력이 낮습니다.
- **KOSDAQ 일간 ti는 어디서 나오는가**: 먼저 OHLC 데이터 문제인지 확인했습니다. 시가 · 고가 · 저가를 빼고 종가만으로 같은 지표(종가 전용식)를 만들어도 50% 0.914, Update 0.894로 그대로입니다. 다음으로 가격 수준에 의존하는 특징(SMA · EMA · ATR 6개)을 빼도 0.846 / 0.806입니다. 그러니 가격 수준을 시간 대리변수로 쓴 결과도 아닙니다. KOSPI 일간 ti는 같은 확인에서 Update가 0.335(종가만) · 0.531(수준 특징 제외)로 크게 흔들렸습니다. 업데이트 전략의 θ 선택이 불안정하다는 뜻입니다. 이 두 확인은 임시 스크립트로 돌렸고 저장소에는 없습니다.
- 데이터 처리: 1998-12-05까지 있는 토요일 장은 앞선 월~금 주에 묶입니다. 시가 = 고가 = 저가 = 종가인 자리채움 행과 시가가 고가 · 저가 밖에 있는 stale 행은 시가 · 고가 · 저가만 비웁니다(종가는 유지). 그런 행은 기술지표에서 그 행만 종가 전용식을 씁니다. 마지막 행의 종가가 없는 행은 제거됩니다.
- 해석: KOSDAQ 일간 ti는 신호의 수명이 하루를 넘고 비용에도 견디는 드문 결과지만, 15개 연도 · 단일 지수 · 단일 데이터 출처라는 한계가 있습니다. 같은 방법이 KOSPI와 G7에서는 재현되지 않았습니다. 실전 근거로 삼기 전에 다른 시장 · 기간에서의 재현을 먼저 봐야 합니다.

## P1 · P3 업그레이드 (의사결정 계층 · DDG-DA 재가중)

"fin_ts_long_bias P1·P3 구현 가이드"를 단계 순서대로 반영했습니다. 기록과 결정 사항은 `docs/UPGRADE_LOG.md`, 결과는
`results/upgrade_p1_p3/summary.md` 에 있습니다. 새 기능은 모두 CLI 옵션으로만 켜지고, 옵션 없이 돌리면 결과가 작업 전과
바이트 단위로 같습니다(`tests/test_regression.py`).

```bash
# P1: 저장된 예측(학습 캐시)만으로 결정 규칙 × 실행 시나리오 평가
python run_long_bias.py --cache-dir out/long_bias/cache --out out/p1 --cost-bps 5 --exec next_close \
    --decision-rules plateau,hysteresis,ev_band,ramp,hedge,aci --scenarios 0:close,5:next_close,5:next_open
bash scripts/run_p1_matrix.sh                       # 9개 자산 × D · W · M × paper · ti 전체 (시드 20)
python run_long_bias.py --exec next_open --rf "us=data/rf_us.csv,kr=data/rf_kr.csv"   # 시가 체결 · 무위험금리
python run_long_bias.py --calib platt --decision-on seedmean --decision-rules hysteresis   # 보정 · 시드 평균 결정
# P3: 재학습 주기 · 학습 샘플 가중치
python run_long_bias.py --retrain M --reweight gfexp:4
python run_reweight.py --smoke                      # 자산 2개, 평가 2015–2017, 시드 2 (CPU 4코어 약 3분)
python run_reweight.py                              # rr_y · rr_m · gfexp_m · ddgda_qlib · ddgda_lite, 9개 자산 일간, 시드 5
python scripts/summarize_upgrade.py                 # results/upgrade_p1_p3/ 로 정리
```

| 단계 | 모듈 | 새 CLI |
|---|---|---|
| P1-1 실행 계층 | `long_bias/execution.py` | `--exec {close,next_close,next_open}`, `--rf`, `--rf-map` |
| P1-2 보정 | `long_bias/calibration.py` | `--calib`, `--decision-on {seed,seedmean}` |
| P1-3 · P1-4 결정 규칙 | `long_bias/decision.py` | `--decision-rules`, `--decision-fixed`, `--hedge-gain` |
| P1-5 평가 | `long_bias/stats.py`, `long_bias/scenarios.py` | `--scenarios`, `--n-boot` (`trials.jsonl`, DSR, 블록 부트스트랩) |
| P3-1 재학습 · 가중치 | `long_bias/schedule.py` | `--retrain {Y,Q,M}`, `--reweight {none,gfexp:H}` |
| P3-2 ~ P3-4 DDG-DA | `long_bias/reweight/`, `run_reweight.py`, `configs/` | `run_reweight.py --variants ...` |

**P1 결과 (9개 자산, 비용 5bp · 다음 종가 체결, 시드 20)** — 가이드의 채택 기준(현행 Update 대비 6/9 자산 이상 Sharpe 상승,
회전율 30% 이상 감소, 공동 부트스트랩 구간 하한 > 0)을 모두 채운 규칙 · 주기 조합은 없습니다. 가장 가까운 것은 plateau
(θ ±2%p 평탄 구간)로, 일간에서 8/9 자산의 Sharpe 가 오르고 평균 차이 구간이 0 위(paper +0.014 [+0.006, +0.023])지만
회전율은 15~17%만 줄었습니다. ev_band 는 회전율을 21~83% 줄이지만 Sharpe 가 오르지 않았습니다. 같은 시나리오에서 B&H 는
일간 9/9 자산에서 Update 보다 Sharpe 가 높습니다. DSR ≥ 0.95 를 넘는 결과가 없어 README 의 헤드라인 숫자는 바꾸지 않았습니다.
KOSDAQ 일간 ti 의 우위는 다음 시가 체결(5bp)에서 B&H 0.310 → Update 0.548(DSR 0.61)로 남지만, 다음 종가 체결에서는
0.307 → 0.304 로 사라집니다.

**P3 결과 (9개 자산 일간, paper · ti, 시드 5, 같은 결정 규칙 · 시나리오)** — DDG-DA 가 rr_m(월 재학습)과 gfexp_m(지수
망각)을 모두 넘는다는 근거는 없습니다. 점추정으로 둘 다 넘는 규칙 행이 5개(ti 의 Update · ramp · hedge 는 ddgda_qlib,
paper 의 aci 는 두 DDG 변형) 있지만 차이가 +0.001~+0.007 이고, 9개 자산 공동 부트스트랩 구간이 모두 0 을 포함하며, DSR ≥ 0.95
인 자산이 하나도 없어 "방향성 증거"로도 약합니다. 조각 가중치 표준편차 중앙값은 0.11~0.26 이라 메타모델이 균등 가중으로
무너진 것은 아닙니다(가중치는 실제로 달라졌지만 성과로 이어지지 않음). 예: paper · Update 자산 평균 Sharpe rr_y 0.376,
rr_m 0.385, gfexp_m 0.362, ddgda_qlib 0.374, ddgda_lite 0.379 (B&H 0.428). 시드 20 재확인(S10-4)은 아직 돌리지 않았습니다
(CPU 4코어로 약 5시간; 명령은 `docs/UPGRADE_LOG.md` S10).

## MetaDA (arXiv 2401.03865)

Huang 등의 MetaDA(과제 추론 모듈이 고른 과거 조각 + 최신 데이터로 증분 적응)를 P3 와 같은 틀로 비교했습니다. 예측기가
LightGBM 이라 과제 임베딩 · GRU 추론 네트워크 · triplet 손실 · κ 신뢰도는 논문대로 옮기고, 적응은 연 1회 기본 모델에 달마다
나무를 덧붙이는 방식으로 바꿨습니다(MAML · 데이터/라벨 어댑터는 제외). 자세한 대응표와 결정은 `docs/UPGRADE_LOG.md` M1.

```bash
python run_reweight.py --variants rr_y,rr_m,gfexp_m,ddgda_qlib,ddgda_lite,metail_m,metada_m --seeds 3   # 비교 (4코어 약 4시간)
python run_reweight.py --variants metail_m,metada_m --metada-config configs/metada.json                  # MetaDA 만
```

**결과 (9개 자산 일간, paper · ti, 시드 3, 5bp/next_close)** — 채택할 근거가 없습니다. 점추정으로 다른 6개 변형을 모두 넘는
규칙 행이 5개 있지만(예: ti · aci metada_m 0.376, ti · ev_band metail_m 0.387), 모든 비교의 공동 부트스트랩 구간이 0 을 포함하고
DSR ≥ 0.95 인 자산이 없으며, Sharpe 가 B&H(0.428)보다 낮습니다. 과거 조각 h* 를 더한 효과(metada_m − metail_m)도 −0.03 ~ +0.01
입니다. 학습 시간은 rr_m 의 1/4 이하입니다. 표는 `results/upgrade_metada/summary.md`.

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
  execution.py          연속 비중 · 무위험금리 · 시가 체결 (P1-1)
  calibration.py        과거 OOS 확률 보정 (P1-2)
  decision.py           상태형 규칙 · θ 선택 규칙 (P1-3, P1-4)
  stats.py              DSR · 정상 블록 부트스트랩 · 시행 기록 (P1-5)
  scenarios.py          실행 시나리오별 평가 · 판정 (P1-5)
  schedule.py           재학습 일정 · 학습 샘플 가중치 공급자 (P3-1)
  reweight/             DDG-DA 패널 · 프록시 · 메타모델 · 공급자 · GF-Exp (P3-2 ~ P3-4), MetaDA (metada.py)
run_reweight.py         P3 실험 러너
scripts/                run_p1_matrix.sh · summarize_upgrade.py
configs/                reweight_qlib.json · reweight_lite.json · metada.json
docs/UPGRADE_LOG.md     단계별 기록 · 결정 사항
tests/                  특징 식 · 미래 정보 미사용 · 분할 · 전략 · 업데이트 규칙 · 전체 실행 · 회귀 · P1 · P3
```

## 해외 시장 Update 결과로 KOSPI 예측 (`scripts/cross_market.py`)

미국 지수 4개 · G7 ETF 7개 · 닛케이에 같은 방법(LightGBM + Update)을 돌리고, 그 예측 · 신호 · 특징을 KOSPI 일간 예측에
합쳤습니다(특징 추가 2종, 예측 평균 · 혼합 · 스태킹, 신호 투표). 해외 값은 KOSPI 종가 시점에 이미 끝난 세션(날짜 D < t)만
씁니다. 결과는 `results/cross_market/summary.md` 에 있습니다.

```bash
python scripts/cross_market.py --seeds 20 --n-jobs 4 --out results/cross_market   # 4코어 약 6분
```

요약: 방향 정확도 · AUC 는 어떤 결합에서도 KOSPI 단독(0.502 · 0.497)과 구간상 차이가 없습니다. Update 전략 Sharpe 는 14개
비교 중 mix(5bp · 다음 종가, 0.297 → 0.349, [+0.01, +0.10]) 하나만 0 위였고, 그 값도 B&H(0.372) 아래입니다. 미국 장의
정보는 KOSPI 다음날 시가 갭에 거의 다 반영되기 때문입니다(갭과 상관 0.70, 다음 종가→종가와 0.026). 같은 날 미국 종가를
쓰면(시차 오류) AUC 0.63 · Sharpe 2.65 가 나와, 정렬을 잘못하면 결과가 크게 부풀려집니다.
