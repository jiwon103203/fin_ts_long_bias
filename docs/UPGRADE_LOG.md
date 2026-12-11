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
