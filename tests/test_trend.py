import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import trend as t


def make_ret(values):
    idx = pd.bdate_range("2000-01-03", periods=len(values))
    return pd.DataFrame({"A": values}, index=idx)


def test_sharpe_known_value():
    # mean 0.02, sample std 0.01 * sqrt(2), so daily ratio sqrt(2)
    assert np.isclose(t.sharpe([0.01, 0.03]), np.sqrt(2) * np.sqrt(252))


def test_momentum_sign_up_and_down():
    up = make_ret([0.01] * 40)
    down = make_ret([-0.01] * 40)
    assert t.momentum_sign(up, 21)["A"].iloc[-1] == 1
    assert t.momentum_sign(down, 21)["A"].iloc[-1] == -1
    assert np.isnan(t.momentum_sign(up, 21)["A"].iloc[5])


def test_momentum_sign_uses_only_the_past():
    r = np.full(40, 0.01)
    base = t.momentum_sign(make_ret(r), 21)
    r2 = r.copy()
    r2[30] = -0.9
    changed = t.momentum_sign(make_ret(r2), 21)
    pd.testing.assert_series_equal(base["A"].iloc[:31], changed["A"].iloc[:31])
    assert changed["A"].iloc[31] == -1


def test_weights_do_not_look_ahead():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 600)
    a = t.weights(make_ret(r), 63)
    r2 = r.copy()
    r2[400] += 0.5
    b = t.weights(make_ret(r2), 63)
    assert np.allclose(a.iloc[:401], b.iloc[:401])
    assert not np.allclose(a.iloc[401:], b.iloc[401:])


def test_asset_vol_of_constant_size_moves():
    r = make_ret(np.tile([0.01, -0.01], 100))
    vol = t.asset_vol(r)["A"].iloc[-1]
    assert np.isclose(vol, 0.01 * np.sqrt(252), rtol=0.05)


def test_cost_on_flipping_position():
    idx = pd.bdate_range("2000-01-03", periods=4)
    ret = pd.DataFrame({"A": [0.0, 0.0, 0.0, 0.0]}, index=idx)
    w = pd.DataFrame({"A": [1.0, -1.0, 1.0, -1.0]}, index=idx)
    net, turnover = t.strategy_returns(w, ret, cost_bp=1)
    assert list(turnover) == [0.0, 2.0, 2.0, 2.0]
    assert np.allclose(net, [0, -2e-4, -2e-4, -2e-4])


def test_zero_or_negative_price_gives_zero_return():
    p = pd.DataFrame({"A": [10.0, 5.0, -3.0, 4.0, 8.0]})
    r = t.daily_returns(p)["A"]
    assert r.iloc[1] == -0.5
    assert r.iloc[2] == 0 and r.iloc[3] == 0
    assert r.iloc[4] == 1.0


def test_bootstrap_of_constant_series_has_no_spread():
    # Sharpe of a constant is undefined, so use a series with only two values
    r = np.tile([0.01, 0.03], 500)
    s = t.block_bootstrap_sharpe(r, block=2, n_boot=500, seed=0)
    assert len(s) == 500
    assert np.allclose(s, t.sharpe(r))


def test_bootstrap_interval_contains_sample_value_and_is_reproducible():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0005, 0.01, 2000)
    lo, hi = t.ci(r, block=20, n_boot=500, seed=3)
    assert lo < t.sharpe(r) < hi
    assert t.ci(r, block=20, n_boot=500, seed=3) == (lo, hi)
    # true standard error of a daily Sharpe over 2000 days is about 1/sqrt(2000/252)=0.35
    assert 0.5 < hi - lo < 2.0
