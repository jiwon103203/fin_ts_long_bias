"""DDG-DA 학습 샘플 재가중 (UPGRADE P3).

Qlib ``qlib/contrib/meta/data_selection`` (TimeWeightMeta · PredNet, Li et al., AAAI 2022) 구조를 따른다:
조각별 프록시 → 성과 행렬 → 공유 선형 메타모델 → 학습 샘플 가중치. 단면 IC 대신 여러 지수를 풀링한 시계열 상관을 쓴다.

    panel.py     자산 × 날짜 긴 표 (z = R / σ60, 달력 월 · 분기 조각)
    proxy.py     조각별 리지 프록시(torch 배치 해석해) · 성과 행렬
    meta.py      메타 태스크 · TimeWeightMeta · 동적 학습
    ddgda.py     가중치 공급자 DDGDAProvider (schedule 의 weights_for 인터페이스)
    baselines.py GF-Exp 반감기 중첩 선택
    metada.py    MetaDA (arXiv 2401.03865): 과제 추론 모듈로 고른 과거 조각 + 월 증분 적응 (run_reweight 의 metail_m · metada_m)
"""
