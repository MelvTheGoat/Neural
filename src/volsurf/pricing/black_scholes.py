"""Black-Scholes and Black-76 formulas.

Everything is vectorised with numpy and works on arrays of any shape.
`is_call` can be a bool or a bool array (True = call, False = put).

Notation
--------
S      spot price
K      strike
T      time to expiry in years
r      continuously compounded risk-free rate
q      continuous dividend yield
sigma  volatility
F      forward price, F = S * exp((r - q) * T)
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def d1_d2(F, K, T, sigma):
    """Return d1 and d2 written in forward terms."""
    F, K, T, sigma = np.broadcast_arrays(*map(np.asarray, (F, K, T, sigma)))
    sqrt_t = np.sqrt(T)
    vol_sqrt_t = sigma * sqrt_t
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * vol_sqrt_t**2) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def black76_price(F, K, T, sigma, discount=1.0, is_call=True):
    """Undiscounted-forward Black-76 price times the discount factor.

    Handles the edge cases sigma -> 0 and T -> 0 by returning intrinsic value.
    """
    F, K, T, sigma, discount, is_call = np.broadcast_arrays(
        *map(np.asarray, (F, K, T, sigma, discount, is_call))
    )
    F = F.astype(float)
    K = K.astype(float)
    sign = np.where(is_call, 1.0, -1.0)

    intrinsic = np.maximum(sign * (F - K), 0.0)
    total_vol = sigma * np.sqrt(np.maximum(T, 0.0))
    live = total_vol > 1e-12

    d1, d2 = d1_d2(F, K, np.where(live, T, 1.0), np.where(live, sigma, 1.0))
    value = sign * (F * ndtr(sign * d1) - K * ndtr(sign * d2))
    value = np.where(live, value, intrinsic)
    return discount * value


def bs_price(S, K, T, r, sigma, q=0.0, is_call=True):
    """Black-Scholes price of a European option with continuous dividend yield."""
    S, K, T, r, q = map(np.asarray, (S, K, T, r, q))
    F = S * np.exp((r - q) * T)
    discount = np.exp(-r * T)
    return black76_price(F, K, T, sigma, discount, is_call)


def bs_vega(S, K, T, r, sigma, q=0.0):
    """dPrice/dSigma (same for calls and puts)."""
    S, K, T, r, q, sigma = map(np.asarray, (S, K, T, r, q, sigma))
    F = S * np.exp((r - q) * T)
    d1, _ = d1_d2(F, K, T, sigma)
    return np.exp(-r * T) * F * norm_pdf(d1) * np.sqrt(T)


def black76_vega(F, K, T, sigma, discount=1.0):
    F, K, T, sigma, discount = map(np.asarray, (F, K, T, sigma, discount))
    d1, _ = d1_d2(F, K, T, sigma)
    return discount * F * norm_pdf(d1) * np.sqrt(T)


def bs_delta(S, K, T, r, sigma, q=0.0, is_call=True):
    S, K, T, r, q, sigma = map(np.asarray, (S, K, T, r, q, sigma))
    F = S * np.exp((r - q) * T)
    d1, _ = d1_d2(F, K, T, sigma)
    call_delta = np.exp(-q * T) * ndtr(d1)
    return np.where(is_call, call_delta, call_delta - np.exp(-q * T))
