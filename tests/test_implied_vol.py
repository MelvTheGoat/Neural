import numpy as np
import pytest

from volsurf.pricing import bs_price, bs_vega, implied_vol


def test_round_trip_random_options():
    rng = np.random.default_rng(42)
    n = 20_000
    S = 100.0
    K = S * np.exp(rng.uniform(-0.6, 0.6, n))
    T = rng.uniform(0.02, 3.0, n)
    r = rng.uniform(0.0, 0.06, n)
    q = rng.uniform(0.0, 0.03, n)
    sigma = rng.uniform(0.05, 1.5, n)
    is_call = rng.random(n) < 0.5

    price = bs_price(S, K, T, r, sigma, q, is_call)
    iv = implied_vol(price, S, K, T, r, q, is_call)

    # Options with (numerically) zero time value carry no information about vol.
    # Only those with a meaningful time value must be solved.
    F = S * np.exp((r - q) * T)
    intrinsic = np.exp(-r * T) * np.maximum(np.where(is_call, F - K, K - F), 0.0)
    identifiable = price - intrinsic > 1e-7
    ok = np.isfinite(iv)
    assert ok[identifiable].all()
    repriced = bs_price(S, K[ok], T[ok], r[ok], iv[ok], q[ok], is_call[ok])
    np.testing.assert_allclose(repriced, price[ok], atol=1e-8)

    # Where vega is not tiny, the vol itself must be recovered exactly.
    vega_ok = ok & (bs_vega(S, K, T, r, sigma, q) > 1e-3)
    np.testing.assert_allclose(iv[vega_ok], sigma[vega_ok], atol=1e-6)


def test_arbitrage_violations_give_nan():
    S, K, T, r = 100.0, 90.0, 1.0, 0.0
    # below intrinsic
    assert np.isnan(implied_vol(5.0, S, K, T, r, is_call=True))
    # above the spot
    assert np.isnan(implied_vol(120.0, S, K, T, r, is_call=True))
    # negative price
    assert np.isnan(implied_vol(-1.0, S, K, T, r, is_call=False))
    # expired
    assert np.isnan(implied_vol(10.0, S, K, 0.0, r, is_call=True))


@pytest.mark.parametrize("is_call", [True, False])
def test_atm_matches_brenner_subrahmanyam(is_call):
    # For ATM-forward options, price ~= 0.4 * F * sigma * sqrt(T)
    S, T, sigma = 100.0, 0.25, 0.2
    price = bs_price(S, S, T, 0.0, sigma, 0.0, is_call)
    assert implied_vol(price, S, S, T, 0.0, is_call=is_call) == pytest.approx(sigma, abs=1e-9)


def test_shape_is_preserved():
    price = bs_price(100.0, np.full((3, 4), 100.0), 0.5, 0.01, 0.3)
    iv = implied_vol(price, 100.0, 100.0, 0.5, 0.01)
    assert iv.shape == (3, 4)
    np.testing.assert_allclose(iv, 0.3, atol=1e-9)
