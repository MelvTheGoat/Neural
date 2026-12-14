import numpy as np
import pandas as pd
import pytest

from volsurf.data.simulator import MarketConfig, simulate_chain
from volsurf.surface.prep import implied_forward, prepare_day


def test_implied_forward_exact():
    K = np.linspace(80, 120, 21)
    F, D = 101.3, 0.97
    diff = D * (F - K)
    call = np.maximum(diff, 0) + 5
    put = call - diff
    F_hat, D_hat = implied_forward(K, call, put)
    assert F_hat == pytest.approx(F, rel=1e-10)
    assert D_hat == pytest.approx(D, rel=1e-10)


def test_prepare_day_recovers_forward_and_rate():
    cfg = MarketConfig(n_days=1, seed=2)
    chain, st = simulate_chain(cfg)
    out = prepare_day(chain)
    row = st.iloc[0]
    assert not out.empty
    per_exp = out.groupby("expiry").first()
    true_F = row.spot * np.exp((row.rate - cfg.div_yield) * per_exp["tau"])
    true_D = np.exp(-row.rate * per_exp["tau"])
    np.testing.assert_allclose(per_exp["forward"], true_F, rtol=5e-4)
    np.testing.assert_allclose(per_exp["discount"], true_D, atol=2e-3)
    # only out of the money options are kept
    assert (out.loc[out["option_type"] == "P", "k"] < 0).all()
    assert (out.loc[out["option_type"] == "C", "k"] >= 0).all()
    # bid vol <= mid vol <= ask vol whenever all three exist
    both = out.dropna(subset=["iv_bid", "iv_ask"])
    assert (both["iv_bid"] <= both["iv"] + 1e-12).all()
    assert (both["iv"] <= both["iv_ask"] + 1e-12).all()


def test_bad_quotes_are_removed():
    cfg = MarketConfig(n_days=1, seed=4)
    chain, _ = simulate_chain(cfg)
    broken = chain.copy()
    broken.loc[broken.index[:50], "bid"] = 0.0
    broken.loc[broken.index[50:60], "ask"] = broken.loc[broken.index[50:60], "bid"] - 1
    out = prepare_day(broken)
    assert isinstance(out, pd.DataFrame)
    assert (out["mid"] > 0).all()
