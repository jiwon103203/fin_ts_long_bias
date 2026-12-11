"""UPGRADE P3-1 재학습 일정 · 가중치 경로."""

import numpy as np
import pandas as pd
import pytest

from long_bias.features import make_dataset
from long_bias.predict import WindowConfig, _task_key, run_rolling, split_masks
from long_bias.schedule import GFExp, Uniform, normalize_weights, periods, train_mask, weight_hash
from tests.test_long_bias import synthetic_ohlc


@pytest.fixture(scope="module")
def job():
    px = synthetic_ohlc("1995-01-02", "2013-12-31")
    ds, cols = make_dataset(px, "paper")
    return {"ticker": "SYN", "freq": "D", "feature_set": "paper", "ds": ds, "cols": cols, "data_start": px.index[0]}


@pytest.mark.parametrize("boundary", ["paper", "full"])
def test_yearly_period_equals_split_masks(job, boundary):
    ds = job["ds"]
    tr, te = split_masks(ds, 2011, 10, boundary)
    np.testing.assert_array_equal(train_mask(ds, pd.Timestamp(2011, 1, 1), 10, boundary), tr)
    (start, te_p), = periods(ds, 2011, "Y", te)
    np.testing.assert_array_equal(te_p, te)


@pytest.mark.parametrize("freq", ["Q", "M"])
def test_periods_partition_test_rows_and_train_before_start(job, freq):
    ds = job["ds"]
    _, te = split_masks(ds, 2012, 10, "paper")
    ps = periods(ds, 2012, freq, te)
    union = np.zeros(len(ds), bool)
    for start, m in ps:
        assert not (union & m).any()
        union |= m
        tr = train_mask(ds, start, 10, "paper")
        assert (ds.index[tr] < start).all() and (ds.index[m] >= start).all()
        assert (pd.DatetimeIndex(ds["feat_date"])[tr] >= start - pd.DateOffset(years=10)).all()
    np.testing.assert_array_equal(union, te)


def test_gfexp_weights_and_normalize():
    d = pd.DatetimeIndex(["2000-01-01", "2004-01-01", "2007-12-31"])
    w = GFExp(4).weights_for("X", d, pd.Timestamp("2008-01-01"))
    assert w[1] == pytest.approx(0.5, rel=1e-3) and w[2] > w[1] > w[0]
    n = normalize_weights(w)
    assert n.mean() == pytest.approx(1.0)
    assert Uniform().weights_for("X", d, pd.Timestamp("2008-01-01")) is None


def test_cache_key_changes_with_schedule_and_weights():
    rng = np.random.default_rng(0)
    X, y, Xt = rng.random((50, 3)), rng.integers(0, 2, 50), rng.random((5, 3))
    base = _task_key(X, y, Xt, {"a": 1}, [0])
    assert _task_key(X, y, Xt, {"a": 1}, [0], None) == base
    k1 = _task_key(X, y, Xt, {"a": 1}, [0], {"retrain": "M", "provider": "uniform", "weights": None})
    w = normalize_weights(rng.random(50))
    k2 = _task_key(X, y, Xt, {"a": 1}, [0], {"retrain": "M", "provider": "gfexp:4", "weights": weight_hash(w)})
    w2 = w.copy()
    w2[0] *= 1.01
    k3 = _task_key(X, y, Xt, {"a": 1}, [0], {"retrain": "M", "provider": "gfexp:4", "weights": weight_hash(w2)})
    assert len({base, k1, k2, k3}) == 4


def _cfg():
    return WindowConfig(train_years=10, test_start=2011, test_end=2013, n_seeds=2,
                        lgbm={"learning_rate": 0.05, "n_estimators": 20, "max_depth": 3, "num_leaves": 7,
                              "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 1.0})


def test_yearly_uniform_identical_and_monthly_same_rows(job, tmp_path):
    cfg = _cfg()
    (a,) = run_rolling([job], cfg)
    (b,) = run_rolling([job], cfg, retrain_freq="Y", weight_provider=Uniform())
    np.testing.assert_array_equal(a.prob, b.prob)
    (m,) = run_rolling([job], cfg, retrain_freq="M")
    np.testing.assert_array_equal(m.dates, a.dates)
    np.testing.assert_array_equal(m.ret, a.ret)
    assert not np.array_equal(m.prob, a.prob)
    # 가중치가 1 로 정규화된 균등 가중치면 sample_weight 를 넘겨도 결과가 같다(LightGBM 동작 확인)
    class Ones:
        name = "ones"

        def weights_for(self, asset, d, s):
            return np.ones(len(d))
    (o,) = run_rolling([job], cfg, retrain_freq="Y", weight_provider=Ones())
    np.testing.assert_allclose(o.prob, a.prob)
    (g,) = run_rolling([job], cfg, retrain_freq="Y", weight_provider=GFExp(2), cache_dir=str(tmp_path))
    assert not np.allclose(g.prob, a.prob)
    (g2,) = run_rolling([job], cfg, retrain_freq="Y", weight_provider=GFExp(2), cache_dir=str(tmp_path))
    np.testing.assert_array_equal(g.prob, g2.prob)
