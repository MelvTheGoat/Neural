import numpy as np
import pytest

from volsurf.pricing.black_scholes import bs_delta, bs_price, bs_vega


def test_known_value():
    # Hull, Options Futures and Other Derivatives, example 15.6
    call = bs_price(42.0, 40.0, 0.5, 0.10, 0.20, is_call=True)
    put = bs_price(42.0, 40.0, 0.5, 0.10, 0.20, is_call=False)
    assert call == pytest.approx(4.76, abs=0.01)
    assert put == pytest.approx(0.81, abs=0.01)


def test_put_call_parity():
    rng = np.random.default_rng(0)
    S = rng.uniform(50, 150, 500)
    K = rng.uniform(50, 150, 500)
    T = rng.uniform(0.01, 3, 500)
    r = rng.uniform(0, 0.08, 500)
    q = rng.uniform(0, 0.04, 500)
    sigma = rng.uniform(0.05, 1.0, 500)
    c = bs_price(S, K, T, r, sigma, q, True)
    p = bs_price(S, K, T, r, sigma, q, False)
    np.testing.assert_allclose(c - p, S * np.exp(-q * T) - K * np.exp(-r * T), atol=1e-9)


def test_vega_matches_finite_difference():
    S, K, T, r, q, sigma = 100.0, 110.0, 0.75, 0.03, 0.01, 0.25
    h = 1e-5
    fd = (bs_price(S, K, T, r, sigma + h, q) - bs_price(S, K, T, r, sigma - h, q)) / (2 * h)
    assert bs_vega(S, K, T, r, sigma, q) == pytest.approx(fd, rel=1e-6)


def test_delta_matches_finite_difference():
    S, K, T, r, q, sigma = 100.0, 95.0, 0.4, 0.02, 0.0, 0.3
    h = 1e-4
    for is_call in (True, False):
        fd = (
            bs_price(S + h, K, T, r, sigma, q, is_call)
            - bs_price(S - h, K, T, r, sigma, q, is_call)
        ) / (2 * h)
        assert bs_delta(S, K, T, r, sigma, q, is_call) == pytest.approx(fd, rel=1e-5)


def test_zero_vol_gives_discounted_intrinsic():
    price = bs_price(100.0, 90.0, 1.0, 0.05, 0.0, is_call=True)
    assert price == pytest.approx(100.0 - 90.0 * np.exp(-0.05), abs=1e-10)
