import numpy as np

from volsurf.data import validate_chain
from volsurf.data.simulator import MarketConfig, simulate_chain, simulate_state
from volsurf.surface.ssvi import ssvi_total_variance


def test_state_is_sane():
    st = simulate_state(MarketConfig(n_days=300, seed=3))
    assert len(st) == 300
    assert (st["spot"] > 0).all()
    assert (st["variance"] > 0).all()
    assert st["rho"].between(-1, 0).all()
    # SSVI no-butterfly condition must hold every day
    assert (st["eta"] * (1 + st["rho"].abs()) <= 2.0 + 1e-12).all()


def test_chain_matches_schema_and_quotes_are_ordered():
    cfg = MarketConfig(n_days=5, seed=11)
    chain, _ = simulate_chain(cfg)
    clean = validate_chain(chain)
    assert len(clean) == len(chain)
    assert (chain["ask"] >= chain["bid"]).all()
    assert (chain["bid"] >= 0).all()
    assert set(chain["option_type"]) == {"C", "P"}
    assert chain["date"].nunique() == 5


def test_quotes_reflect_the_true_surface():
    from volsurf.pricing import implied_vol

    cfg = MarketConfig(n_days=1, seed=5, quote_noise=0.0)
    chain, st = simulate_chain(cfg)
    row = st.iloc[0]
    day = chain[(chain["option_type"] == "C")].copy()
    tau = (day["expiry"] - day["date"]).dt.days.to_numpy() / 365.0
    mid = 0.5 * (day["bid"] + day["ask"]).to_numpy()
    iv = implied_vol(mid, row.spot, day["strike"].to_numpy(), tau, row.rate, cfg.div_yield)

    F = row.spot * np.exp((row.rate - cfg.div_yield) * tau)
    k = np.log(day["strike"].to_numpy() / F)
    from volsurf.data.simulator import atm_total_variance

    theta = atm_total_variance(tau, row.var_slow, row.var_fast, cfg)
    true_vol = np.sqrt(ssvi_total_variance(k, theta, row.rho, row.eta, cfg.gamma) / tau)
    near = (np.abs(k) < 0.1) & np.isfinite(iv) & (tau > 0.05)
    # mids are rounded to a tick, so allow a small error
    assert np.median(np.abs(iv[near] - true_vol[near])) < 0.003
