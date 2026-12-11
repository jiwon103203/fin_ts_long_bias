"""기본 실행 회귀 테스트 (UPGRADE S0).

새 옵션 없이 돌린 결과가 P1 · P3 작업 전 코드(커밋 ac83231)로 만든 픽스처와 같아야 한다.

* 합성 데이터 (네트워크 없이 항상 실행): ``tests/fixtures/baseline_synthetic/``
* 실제 데이터 SPY · ^KS11, 일간, 시드 2 (``LONG_BIAS_REAL_REGRESSION=1`` 이고 ``data/`` 에 같은 가격 캐시가 있을 때만):
  ``tests/fixtures/baseline_small/``. Yahoo 수정주가는 내려받을 때마다 조금씩 달라서, 픽스처를 만든 가격 캐시가 있어야 같다.

픽스처를 다시 만들려면 ``python -m tests.test_regression`` 을 작업 전 커밋에서 실행한다.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FIX_SYN = os.path.join(HERE, "fixtures", "baseline_synthetic")
FIX_REAL = os.path.join(HERE, "fixtures", "baseline_small")
FILES = ("summary.csv", "threshold_curve.csv")


def _synthetic_inputs(tmp):
    from tests.test_long_bias import synthetic_ohlc

    paths = []
    for name, seed, drift in (("SYN_A", 0, 3e-4), ("SYN_B", 7, 1e-4)):
        p = os.path.join(tmp, f"{name}.csv")
        synthetic_ohlc("1995-01-02", "2016-12-30", seed=seed, drift=drift).reset_index().to_csv(p, index=False)
        paths.append(p)
    return paths


def _synthetic_args(paths, out):
    return ["--tickers", ",".join(paths), "--freqs", "D,W", "--seeds", "2", "--n-estimators", "30",
            "--train-years", "12", "--test-start", "2011", "--test-end", "2016", "--out", out, "--n-jobs", "1",
            "-q", "--no-plots", "--no-cache"]


def _compare(out, fixture):
    for f in FILES:
        new = pd.read_csv(os.path.join(out, f))
        old = pd.read_csv(os.path.join(fixture, f))
        assert list(new.columns) == list(old.columns), f
        assert len(new) == len(old), f
        for c in old.columns:
            if pd.api.types.is_numeric_dtype(old[c]):
                np.testing.assert_allclose(new[c].to_numpy(float), old[c].to_numpy(float), rtol=1e-10, atol=0,
                                           equal_nan=True, err_msg=f"{f}:{c}")
            else:
                assert (new[c].astype(str) == old[c].astype(str)).all(), f"{f}:{c}"


def test_default_run_matches_baseline_synthetic(tmp_path):
    from run_long_bias import main

    out = str(tmp_path / "out")
    assert main(_synthetic_args(_synthetic_inputs(str(tmp_path)), out)) == 0
    _compare(out, FIX_SYN)


@pytest.mark.skipif(os.environ.get("LONG_BIAS_REAL_REGRESSION") != "1", reason="실제 데이터 회귀는 LONG_BIAS_REAL_REGRESSION=1 일 때만")
def test_default_run_matches_baseline_real(tmp_path):
    from run_long_bias import main

    out = str(tmp_path / "out")
    assert main(["--tickers", "SPY,^KS11", "--freqs", "D", "--seeds", "2", "--out", out, "-q", "--no-plots",
                 "--no-cache"]) == 0
    _compare(out, FIX_REAL)


if __name__ == "__main__":  # 픽스처 다시 만들기
    import shutil
    import tempfile

    sys.path.insert(0, os.path.dirname(HERE))
    from run_long_bias import main

    tmp = tempfile.mkdtemp()
    out = os.path.join(tmp, "out")
    main(_synthetic_args(_synthetic_inputs(tmp), out))
    os.makedirs(FIX_SYN, exist_ok=True)
    for f in FILES:
        shutil.copy(os.path.join(out, f), os.path.join(FIX_SYN, f))
    print("wrote", FIX_SYN)
