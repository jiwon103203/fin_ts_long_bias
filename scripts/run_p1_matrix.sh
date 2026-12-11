#!/usr/bin/env bash
# P1 매트릭스 (UPGRADE P1-5 · S10-1): G7 7개 + ^KS11 + ^KQ11, 일 · 주 · 월, paper · ti,
# 실행 시나리오 (0bp, close) · (5bp, next_close) · (5bp, next_open) × 결정 규칙 전체.
# 저장된 학습 캐시(--cache-dir)만 써야 한다. 로그의 "rolling windows: N tasks (N cached)" 에서 N 이 같은지 확인한다.
#
#   bash scripts/run_p1_matrix.sh                 # 기본: 시드 20, out/p1_matrix
#   SEEDS=5 OUT=out/p1_quick bash scripts/run_p1_matrix.sh
#   CALIB=platt bash scripts/run_p1_matrix.sh     # 보정한 p̂ 로 규칙 평가 (시행 수에 더해진다)
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-20}"
OUT="${OUT:-out/p1_matrix}"
CACHE="${CACHE:-out/long_bias/cache}"
CALIB="${CALIB:-none}"
RULES="${RULES:-plateau,hysteresis,ev_band,ramp,hedge,aci}"
SCENARIOS="${SCENARIOS:-0:close,5:next_close,5:next_open}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

mkdir -p "$OUT"
python run_long_bias.py --seeds "$SEEDS" --out "$OUT" --cache-dir "$CACHE" --n-jobs "$JOBS" \
    --cost-bps 5 --exec next_close \
    --decision-rules "$RULES" --scenarios "$SCENARIOS" --calib "$CALIB" "$@" 2>&1 | tee "$OUT/run.log"

grep -E "rolling windows" "$OUT/run.log" || true
echo "결과: $OUT/summary.md, $OUT/p1_verdict.csv"
