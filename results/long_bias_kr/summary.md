# 롱 바이어스 전략 결과

설정: `tickers=['KOSPI=data/kospi_data.xlsx', 'KOSDAQ=data/kosdaq_data.xlsx']`, `freqs=['D', 'W', 'M']`, `feature_sets=['paper', 'ti']`, `ti_windows=[5, 20]`, `seeds=20`, `subsample_freq=1`, `lgbm={'learning_rate': 0.02, 'n_estimators': 1000, 'max_depth': 4, 'num_leaves': 15, 'min_child_samples': 30, 'subsample': 0.8, 'colsample_bytree': 1.0}`, `train_years=14`, `test=2011-2025`, `boundary=auto`, `theta=0.0-50.0%/1.0`, `update_first=50.0`, `update_lookback=0`, `update_metric=mean`, `cost_bps=0.0`, `delay=0`

ret = 평가 연도별 최종 수익배수의 평균, Sharpe = 평가 연도별 연율화 Sharpe 의 평균 (논문 Table 3 방식, 연도 · 시드 평균). Best = 평가구간 전체에서 사후에 고른 θ (낙관적). Update = 이전 평가 연도들에서 고른 θ.

## daily (D)

### features = paper

| asset | years | B&H ret/Sharpe | 50% ret/Sharpe | Update ret/Sharpe | Best ret/Sharpe | best θ | Update θ avg | Update MDD / B&H MDD |
|---|---|---|---|---|---|---|---|---|
| KOSPI | 2011–2025 | 1.0718 / 0.396 | 1.0406 / 0.345 | 1.0705 / 0.413 | 1.0826 / 0.530 | 43% | 19.0% | -44.4% / -42.4% |
| KOSDAQ | 2011–2025 | 1.0569 / 0.326 | 1.0518 / 0.491 | 1.0599 / 0.475 | 1.0758 / 0.553 | 46% | 46.4% | -55.8% / -53.7% |

### features = ti

| asset | years | B&H ret/Sharpe | 50% ret/Sharpe | Update ret/Sharpe | Best ret/Sharpe | best θ | Update θ avg | Update MDD / B&H MDD |
|---|---|---|---|---|---|---|---|---|
| KOSPI | 2011–2025 | 1.0718 / 0.396 | 1.0708 / 0.485 | 1.0615 / 0.370 | 1.0708 / 0.485 | 50% | 37.3% | -40.2% / -42.4% |
| KOSDAQ | 2011–2025 | 1.0569 / 0.326 | 1.1232 / 0.873 | 1.1215 / 0.845 | 1.1232 / 0.873 | 50% | 48.8% | -40.1% / -53.7% |

### 업데이트 전략 Sharpe 개선율 (논문 Table 4)

| ticker | Update vs 50% (paper) | Update vs 50% (ti) | Update vs B&H (paper) | Update vs B&H (ti) |
|---|---|---|---|---|
| KOSDAQ | -3.3% | -3.2% | +45.7% | +159.6% |
| KOSPI | +19.4% | -23.8% | +4.2% | -6.7% |

### 기술지표 추가 효과 (Sharpe: paper → ti)

| asset | B&H | 50% | Update | Best |
|---|---|---|---|---|
| KOSPI | 0.396 → 0.396 | 0.345 → 0.485 | 0.413 → 0.370 | 0.530 → 0.485 |
| KOSDAQ | 0.326 → 0.326 | 0.491 → 0.873 | 0.475 → 0.845 | 0.553 → 0.873 |

### 예측 하락 기간의 평균 수익률 (features = paper, 논문 slide 15 · 27)

down ret = p̂ < θ 인 기간(현금)의 평균 수익률, up ret = p̂ ≥ θ 인 기간. θ = 50% 의 down ret 이 양수면 약한 하락 신호가 잡음이라는 뜻이다. acc = 방향 정확도, B&H acc = 상승 기간 비율.

| asset | best θ | down ret (50%) | up ret (50%) | down/yr (50%) | acc (50%) | down ret (best) | up ret (best) | down/yr (best) | acc (best) | B&H acc |
|---|---|---|---|---|---|---|---|---|---|---|
| KOSPI | 43% | +0.029% | +0.023% | 101.5 | 0.501 | -0.014% | +0.036% | 50.3 | 0.518 | 0.528 |
| KOSDAQ | 46% | +0.005% | +0.035% | 91.4 | 0.521 | -0.024% | +0.041% | 65.2 | 0.531 | 0.548 |

### 예측 하락 기간의 평균 수익률 (features = ti, 논문 slide 15 · 27)

down ret = p̂ < θ 인 기간(현금)의 평균 수익률, up ret = p̂ ≥ θ 인 기간. θ = 50% 의 down ret 이 양수면 약한 하락 신호가 잡음이라는 뜻이다. acc = 방향 정확도, B&H acc = 상승 기간 비율.

| asset | best θ | down ret (50%) | up ret (50%) | down/yr (50%) | acc (50%) | down ret (best) | up ret (best) | down/yr (best) | acc (best) | B&H acc |
|---|---|---|---|---|---|---|---|---|---|---|
| KOSPI | 50% | -0.005% | +0.046% | 98.3 | 0.508 | -0.005% | +0.046% | 98.3 | 0.508 | 0.528 |
| KOSDAQ | 50% | -0.062% | +0.073% | 89.8 | 0.540 | -0.062% | +0.073% | 89.8 | 0.540 | 0.548 |

## weekly (W)

### features = paper

| asset | years | B&H ret/Sharpe | 50% ret/Sharpe | Update ret/Sharpe | Best ret/Sharpe | best θ | Update θ avg | Update MDD / B&H MDD |
|---|---|---|---|---|---|---|---|---|
| KOSPI | 2011–2025 | 1.0707 / 0.388 | 1.0347 / 0.221 | 1.0530 / 0.247 | 1.0708 / 0.389 | 11% | 34.7% | -40.9% / -39.2% |
| KOSDAQ | 2011–2025 | 1.0642 / 0.290 | 1.0587 / 0.446 | 1.0681 / 0.463 | 1.0750 / 0.486 | 44% | 45.0% | -43.3% / -48.8% |

### features = ti

| asset | years | B&H ret/Sharpe | 50% ret/Sharpe | Update ret/Sharpe | Best ret/Sharpe | best θ | Update θ avg | Update MDD / B&H MDD |
|---|---|---|---|---|---|---|---|---|
| KOSPI | 2011–2025 | 1.0707 / 0.388 | 1.0433 / 0.300 | 1.0648 / 0.362 | 1.0756 / 0.453 | 30% | 21.5% | -39.1% / -39.2% |
| KOSDAQ | 2011–2025 | 1.0642 / 0.290 | 1.0531 / 0.363 | 1.0531 / 0.288 | 1.0695 / 0.373 | 37% | 39.9% | -41.6% / -48.8% |

### 업데이트 전략 Sharpe 개선율 (논문 Table 4)

| ticker | Update vs 50% (paper) | Update vs 50% (ti) | Update vs B&H (paper) | Update vs B&H (ti) |
|---|---|---|---|---|
| KOSDAQ | +3.8% | -20.4% | +59.8% | -0.5% |
| KOSPI | +11.9% | +20.4% | -36.3% | -6.9% |

### 기술지표 추가 효과 (Sharpe: paper → ti)

| asset | B&H | 50% | Update | Best |
|---|---|---|---|---|
| KOSPI | 0.388 → 0.388 | 0.221 → 0.300 | 0.247 → 0.362 | 0.389 → 0.453 |
| KOSDAQ | 0.290 → 0.290 | 0.446 → 0.363 | 0.463 → 0.288 | 0.486 → 0.373 |

### 예측 하락 기간의 평균 수익률 (features = paper, 논문 slide 15 · 27)

down ret = p̂ < θ 인 기간(현금)의 평균 수익률, up ret = p̂ ≥ θ 인 기간. θ = 50% 의 down ret 이 양수면 약한 하락 신호가 잡음이라는 뜻이다. acc = 방향 정확도, B&H acc = 상승 기간 비율.

| asset | best θ | down ret (50%) | up ret (50%) | down/yr (50%) | acc (50%) | down ret (best) | up ret (best) | down/yr (best) | acc (best) | B&H acc |
|---|---|---|---|---|---|---|---|---|---|---|
| KOSPI | 11% | +0.169% | +0.097% | 16.1 | 0.515 | -1.541% | +0.119% | 0.0 | 0.550 | 0.550 |
| KOSDAQ | 44% | -0.001% | +0.190% | 19.6 | 0.549 | -0.077% | +0.199% | 15.3 | 0.562 | 0.566 |

### 예측 하락 기간의 평균 수익률 (features = ti, 논문 slide 15 · 27)

down ret = p̂ < θ 인 기간(현금)의 평균 수익률, up ret = p̂ ≥ θ 인 기간. θ = 50% 의 down ret 이 양수면 약한 하락 신호가 잡음이라는 뜻이다. acc = 방향 정확도, B&H acc = 상승 기간 비율.

| asset | best θ | down ret (50%) | up ret (50%) | down/yr (50%) | acc (50%) | down ret (best) | up ret (best) | down/yr (best) | acc (best) | B&H acc |
|---|---|---|---|---|---|---|---|---|---|---|
| KOSPI | 30% | +0.123% | +0.116% | 20.8 | 0.500 | -0.018% | +0.144% | 8.1 | 0.532 | 0.550 |
| KOSDAQ | 37% | +0.031% | +0.167% | 18.6 | 0.540 | -0.065% | +0.164% | 10.4 | 0.548 | 0.566 |

## monthly (M)

### features = paper

| asset | years | B&H ret/Sharpe | 50% ret/Sharpe | Update ret/Sharpe | Best ret/Sharpe | best θ | Update θ avg | Update MDD / B&H MDD |
|---|---|---|---|---|---|---|---|---|
| KOSPI | 2011–2025 | 1.0710 / 0.393 | 1.0229 / 0.266 | 1.0534 / 0.328 | 1.0777 / 0.462 | 20% | 26.7% | -38.9% / -34.6% |
| KOSDAQ | 2011–2025 | 1.0628 / 0.431 | 1.0476 / 0.271 | 1.0644 / 0.405 | 1.0741 / 0.475 | 32% | 13.3% | -37.4% / -37.7% |

### features = ti

| asset | years | B&H ret/Sharpe | 50% ret/Sharpe | Update ret/Sharpe | Best ret/Sharpe | best θ | Update θ avg | Update MDD / B&H MDD |
|---|---|---|---|---|---|---|---|---|
| KOSPI | 2011–2025 | 1.0710 / 0.393 | 1.0007 / 0.143 | 1.0436 / 0.249 | 1.0710 / 0.393 | 0% | 25.4% | -34.9% / -34.6% |
| KOSDAQ | 2011–2025 | 1.0628 / 0.431 | 1.0384 / 0.419 | 1.0565 / 0.452 | 1.0807 / 0.569 | 19% | 27.0% | -39.7% / -37.7% |

### 업데이트 전략 Sharpe 개선율 (논문 Table 4)

| ticker | Update vs 50% (paper) | Update vs 50% (ti) | Update vs B&H (paper) | Update vs B&H (ti) |
|---|---|---|---|---|
| KOSDAQ | +49.7% | +8.0% | -5.9% | +5.0% |
| KOSPI | +23.1% | +74.2% | -16.6% | -36.7% |

### 기술지표 추가 효과 (Sharpe: paper → ti)

| asset | B&H | 50% | Update | Best |
|---|---|---|---|---|
| KOSPI | 0.393 → 0.393 | 0.266 → 0.143 | 0.328 → 0.249 | 0.462 → 0.393 |
| KOSDAQ | 0.431 → 0.431 | 0.271 → 0.419 | 0.405 → 0.452 | 0.475 → 0.569 |

### 예측 하락 기간의 평균 수익률 (features = paper, 논문 slide 15 · 27)

down ret = p̂ < θ 인 기간(현금)의 평균 수익률, up ret = p̂ ≥ θ 인 기간. θ = 50% 의 down ret 이 양수면 약한 하락 신호가 잡음이라는 뜻이다. acc = 방향 정확도, B&H acc = 상승 기간 비율.

| asset | best θ | down ret (50%) | up ret (50%) | down/yr (50%) | acc (50%) | down ret (best) | up ret (best) | down/yr (best) | acc (best) | B&H acc |
|---|---|---|---|---|---|---|---|---|---|---|
| KOSPI | 20% | +0.968% | +0.299% | 3.9 | 0.528 | -1.680% | +0.589% | 0.4 | 0.558 | 0.556 |
| KOSDAQ | 32% | +0.533% | +0.486% | 4.6 | 0.500 | -0.542% | +0.626% | 1.2 | 0.540 | 0.550 |

### 예측 하락 기간의 평균 수익률 (features = ti, 논문 slide 15 · 27)

down ret = p̂ < θ 인 기간(현금)의 평균 수익률, up ret = p̂ ≥ θ 인 기간. θ = 50% 의 down ret 이 양수면 약한 하락 신호가 잡음이라는 뜻이다. acc = 방향 정확도, B&H acc = 상승 기간 비율.

| asset | best θ | down ret (50%) | up ret (50%) | down/yr (50%) | acc (50%) | down ret (best) | up ret (best) | down/yr (best) | acc (best) | B&H acc |
|---|---|---|---|---|---|---|---|---|---|---|
| KOSPI | 0% | +1.637% | +0.044% | 3.6 | 0.515 |  | +0.519% | 0.0 | 0.556 | 0.556 |
| KOSDAQ | 19% | +0.396% | +0.608% | 5.9 | 0.504 | -1.056% | +0.770% | 1.7 | 0.552 | 0.550 |
