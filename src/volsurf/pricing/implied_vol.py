"""Implied volatility inversion.

We solve black76_price(sigma) = market_price for sigma, one option at a time but
fully vectorised over arrays of options.

Method
------
1. Reject prices that break no-arbitrage bounds (below intrinsic or above the
   forward/strike). These get NaN.
2. Start from the Corrado-Miller closed-form approximation.
3. Run a safeguarded Newton-Raphson: every option keeps a bracket [lo, hi] that
   is known to contain the root. If a Newton step lands outside the bracket, or
   vega is too small to trust, we take a bisection step instead. This converges
   quadratically near the root and can never diverge.
"""

from __future__ import annotations

import numpy as np

from volsurf.pricing.black_scholes import black76_price, black76_vega

SIGMA_MIN = 1e-4
SIGMA_MAX = 5.0


def _corrado_miller_guess(call_price, F, K, T):
    """Closed-form approximation of implied vol from an (undiscounted) call price."""
    half_moneyness = 0.5 * (F - K)
    a = call_price - half_moneyness
    disc = a * a - (F - K) ** 2 / np.pi
    root = np.sqrt(np.maximum(disc, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        guess = np.sqrt(2.0 * np.pi) / (F + K) * (a + root) / np.sqrt(T)
    guess = np.where(np.isfinite(guess) & (guess > 0), guess, 0.2)
    return np.clip(guess, 0.01, 3.0)


def implied_vol_black76(
    price,
    F,
    K,
    T,
    discount=1.0,
    is_call=True,
    tol: float = 1e-10,
    max_iter: int = 100,
):
    """Implied Black-76 volatility. Returns NaN where no valid vol exists."""
    price, F, K, T, discount, is_call = np.broadcast_arrays(
        *map(np.asarray, (price, F, K, T, discount, is_call))
    )
    shape = price.shape
    p = (price / discount).astype(float).ravel()
    F = F.astype(float).ravel()
    K = K.astype(float).ravel()
    T = T.astype(float).ravel()
    is_call = is_call.astype(bool).ravel()
    sign = np.where(is_call, 1.0, -1.0)

    intrinsic = np.maximum(sign * (F - K), 0.0)
    upper = np.where(is_call, F, K)
    valid = (
        np.isfinite(p)
        & (T > 0)
        & (F > 0)
        & (K > 0)
        & (p > intrinsic + 1e-12 * F)
        & (p < upper)
    )

    sigma = np.full(p.shape, np.nan)
    if not valid.any():
        return sigma.reshape(shape)

    pv, Fv, Kv, Tv, cv = p[valid], F[valid], K[valid], T[valid], is_call[valid]
    call_equiv = np.where(cv, pv, pv + (Fv - Kv))
    s = _corrado_miller_guess(call_equiv, Fv, Kv, Tv)

    lo = np.full_like(s, SIGMA_MIN)
    hi = np.full_like(s, SIGMA_MAX)
    # Prices above the SIGMA_MAX price cannot be matched inside our bracket.
    reachable = black76_price(Fv, Kv, Tv, SIGMA_MAX, 1.0, cv) >= pv
    abs_tol = tol * np.maximum(Fv, Kv)
    done = ~reachable

    for _ in range(max_iter):
        active = ~done
        if not active.any():
            break
        sa = s[active]
        model = black76_price(Fv[active], Kv[active], Tv[active], sa, 1.0, cv[active])
        diff = model - pv[active]

        converged = np.abs(diff) < abs_tol[active]
        # Price is increasing in sigma, so the sign of diff tells us which side we are on.
        lo_a = np.where(diff < 0, sa, lo[active])
        hi_a = np.where(diff > 0, sa, hi[active])

        vega = black76_vega(Fv[active], Kv[active], Tv[active], sa, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = sa - diff / vega
        use_newton = np.isfinite(newton) & (newton > lo_a) & (newton < hi_a) & (vega > 1e-14)
        s_new = np.where(use_newton, newton, 0.5 * (lo_a + hi_a))

        s[active] = np.where(converged, sa, s_new)
        lo[active] = lo_a
        hi[active] = hi_a
        idx = np.flatnonzero(active)
        done[idx[converged | (hi_a - lo_a < 1e-12)]] = True

    s = np.where(reachable, s, np.nan)
    sigma[valid] = s
    return sigma.reshape(shape)


def implied_vol(price, S, K, T, r, q=0.0, is_call=True, **kwargs):
    """Implied Black-Scholes volatility from spot, rate and dividend yield."""
    S, K, T, r, q = map(np.asarray, (S, K, T, r, q))
    F = S * np.exp((r - q) * T)
    discount = np.exp(-r * T)
    return implied_vol_black76(price, F, K, T, discount, is_call, **kwargs)
