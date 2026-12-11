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
