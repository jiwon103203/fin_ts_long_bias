"""UPGRADE P3-4 실험 러너: 합성 데이터로 다섯 변형 전체 실행."""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")


def test_run_reweight_end_to_end(tmp_path):
    from run_reweight import main
    from tests.test_long_bias import synthetic_ohlc

    paths = []
    for name, seed in (("SA", 0), ("SB", 5)):
        p = tmp_path / f"{name}.csv"
        synthetic_ohlc("1995-01-02", "2013-12-31", seed=seed).reset_index().to_csv(p, index=False)
        paths.append(str(p))
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    for v, seg, H, loss, retrain in (("qlib", "M", 12, "ic", "M"), ("lite", "Q", 4, "mse", "Q")):
        json.dump({"name": f"ddgda_{v}", "seg": seg, "H": H, "loss": loss, "retrain": retrain, "n_meta_seeds": 1,
                   "epochs": 2, "meta_train_years": 3}, open(cfg_dir / f"reweight_{v}.json", "w"))
    out = tmp_path / "out"
    rc = main(["--tickers", ",".join(paths), "--feature-sets", "paper", "--seeds", "2", "--n-estimators", "15",
               "--train-years", "8", "--test-start", "2012", "--test-end", "2013", "--configs-dir", str(cfg_dir),
               "--decision-rules", "plateau,hedge", "--scenarios", "5:next_close", "--n-boot", "50",
               "--gfexp-half-lives", "2,4", "--out", str(out), "--n-jobs", "1", "-q", "--device", "cpu"])
    assert rc == 0
    dec = pd.read_csv(out / "decision_summary.csv")
    assert set(dec["variant"]) == {"rr_y", "rr_m", "gfexp_m", "ddgda_qlib", "ddgda_lite"}
    # 모든 변형의 평가 행(연도 · 날짜)이 같다
    r = pd.read_csv(out / "strategy_returns.csv.gz")
    dates = r[r["strategy"] == "B&H"].groupby("variant")["date"].apply(lambda s: tuple(sorted(s)))
    assert dates.nunique() == 1
    bh = dec[dec["strategy"] == "B&H"].groupby("variant")["sharpe_full"].mean()
    np.testing.assert_allclose(bh.to_numpy(), bh.iloc[0])
    v = pd.read_csv(out / "p3_verdict.csv")
    assert set(v["variant"]) == {"ddgda_qlib", "ddgda_lite"} and "near_uniform" in v.columns
    assert (out / "segment_weight_sd.csv").exists() and (out / "weights_ddgda_qlib_D_paper.png").exists()
    assert "판정" in (out / "summary.md").read_text(encoding="utf-8")
    # 고정 θ · B&H 는 채택 대상이 아니다
    assert not v[v["strategy"].isin(["B&H"]) | v["strategy"].str.endswith("%")]["adopt"].any()
    # DSR 은 모든 변형이 같은 시행 기록(시행 수 · SR0)을 쓴다
    sub = dec[(dec["strategy"] == "plateau") & (dec["scenario"] == "5bp/next_close")]
    assert sub.groupby("ticker")["n_trials"].nunique().max() == 1
    assert sub.groupby("ticker")["sr0"].nunique().max() == 1
    # 저장 결과로 판정만 다시 만들기: 같은 결과
    before = pd.read_csv(out / "p3_verdict.csv")
    assert main(["--out", str(out), "--resummarize", "--n-boot", "50", "-q"]) == 0
    pd.testing.assert_frame_equal(before, pd.read_csv(out / "p3_verdict.csv"))
