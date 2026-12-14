"""Raw SVI smile fitting (Gatheral, 2004).

For one expiry, total implied variance w(k) = sigma_iv(k)^2 * T is modelled as

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + s^2))

Five numbers describe the whole smile:
    a      overall level
    b      slope of the wings
    rho    tilt (skew), between -1 and 1
    m      horizontal shift
    s      smoothness of the bottom of the smile

The fit minimises vol errors weighted by how tight each market is (a quote with a
narrow bid/ask counts more). We add penalty terms so the fitted smile:

* never has negative variance,
* satisfies Durrleman's condition g(k) >= 0 (no butterfly arbitrage, i.e. the
  implied risk-neutral density is never negative),
* respects Roger Lee's moment bound on the wings, b * (1 + |rho|) * T <= 4.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    s: float

    def to_array(self) -> np.ndarray:
        return np.array(astuple(self), dtype=float)


def svi_total_variance(k, a, b, rho, m, s):
    k = np.asarray(k, dtype=float)
    x = k - m
    return a + b * (rho * x + np.sqrt(x * x + s * s))


def svi_derivatives(k, a, b, rho, m, s):
    """Return w, dw/dk and d2w/dk2."""
    x = np.asarray(k, dtype=float) - m
    root = np.sqrt(x * x + s * s)
    w = a + b * (rho * x + root)
    w1 = b * (rho + x / root)
    w2 = b * s * s / root**3
    return w, w1, w2


def durrleman_g(k, w, w1, w2):
    """g(k) >= 0 everywhere <=> no butterfly arbitrage. Works on any smile."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1.0 - k * w1 / (2.0 * w)) ** 2 - 0.25 * w1**2 * (1.0 / w + 0.25) + 0.5 * w2


def svi_g(k, params: SVIParams):
    w, w1, w2 = svi_derivatives(k, *params.to_array())
    return durrleman_g(np.asarray(k, dtype=float), w, w1, w2)


@dataclass
class SVIFit:
    params: SVIParams
    rmse_vol: float  # unweighted RMSE in vol units
    n_quotes: int
    tau: float
    butterfly_free: bool


_PENALTY = 50.0


def _residuals(theta, k, iv, weight, tau, k_check):
    a, b, rho, m, s = theta
    w = svi_total_variance(k, a, b, rho, m, s)
    model_vol = np.sqrt(np.maximum(w, 1e-10) / tau)
    fit = weight * (model_vol - iv)

    wc, w1, w2 = svi_derivatives(k_check, a, b, rho, m, s)
    g = durrleman_g(k_check, np.maximum(wc, 1e-10), w1, w2)
    butterfly = _PENALTY * np.maximum(-g, 0.0)
    min_var = _PENALTY * max(-(a + b * s * np.sqrt(1 - rho * rho)), 0.0)
    lee = _PENALTY * max(b * (1 + abs(rho)) * tau - 4.0, 0.0)
    return np.concatenate([fit, butterfly, [min_var, lee]])


def _inner_linear(m, s, k, w, omega, tau):
    """For fixed (m, s), w = a + d*y + c*sqrt(y^2 + 1) is linear in (a, d, c).

    Solve the weighted least squares, then push the solution back inside the
    SVI domain (c >= 0, |d| <= c, Lee bound) and refit `a` if we had to clip.
    Returns (raw params, weighted squared error).
    """
    y = (k - m) / s
    root = np.sqrt(y * y + 1.0)
    X = np.column_stack([np.ones_like(y), y, root]) * omega[:, None]
    coef, *_ = np.linalg.lstsq(X, w * omega, rcond=None)
    a, d, c = coef
    c_max = 4.0 * s / (tau * 2.0)  # b * (1 + |rho|) * tau <= 4 with |rho| <= 1
    c_new = float(np.clip(c, 0.0, c_max))
    d_new = float(np.clip(d, -c_new, c_new))
    if c_new != c or d_new != d:
        resid = w - d_new * y - c_new * root
        a = float(np.sum(omega**2 * resid) / np.sum(omega**2))
    c, d = c_new, d_new
    err = omega * (a + d * y + c * root - w)
    b = c / s
    rho = d / c if c > 0 else 0.0
    return np.array([a, b, rho, m, s]), float(err @ err)


def _quasi_explicit(k, iv, weight, tau, m_range, s_range, starts, k_check):
    """Outer 2D Nelder-Mead over (m, s); inner exact linear solve.

    The outer objective also carries the butterfly penalty, so the search
    prefers smooth arbitrage-free smiles over sharp kinks that fit slightly
    better.
    """
    from scipy.optimize import minimize

    w = iv**2 * tau
    omega = weight / (2.0 * iv * tau)  # vol error ~= w error / (2 * vol * tau)
    log_s = (np.log(s_range[0]), np.log(s_range[1]))

    def solve(z):
        m = float(np.clip(z[0], *m_range))
        s = float(np.exp(np.clip(z[1], *log_s)))
        return _inner_linear(m, s, k, w, omega, tau)

    def objective(z):
        theta, err = solve(z)
        wc, w1, w2 = svi_derivatives(k_check, *theta)
        g = durrleman_g(k_check, np.maximum(wc, 1e-10), w1, w2)
        return err + float(np.sum(np.maximum(-g, 0.0) ** 2))

    if starts:
        # Warm start: refine from the given points only.
        best = None
        for m0, s0 in starts:
            res = minimize(
                objective,
                [m0, np.log(s0)],
                method="Nelder-Mead",
                options={"xatol": 1e-5, "fatol": 1e-12, "maxiter": 300},
            )
            if best is None or res.fun < best.fun:
                best = res
        return solve(best.x)[0]

    # Cold start: a coarse grid over (m, s) finds the right basin.
    grid = [
        (m0, s0)
        for m0 in np.linspace(m_range[0], m_range[1], 9)
        for s0 in np.geomspace(0.005, 1.0, 7)
    ]
    scored = sorted(grid, key=lambda z: objective([z[0], np.log(z[1])]))
    starts = scored[:3]

    best = None
    for m0, s0 in starts:
        res = minimize(
            objective,
            [m0, np.log(s0)],
            method="Nelder-Mead",
            options={"xatol": 1e-5, "fatol": 1e-12, "maxiter": 300},
        )
        if best is None or res.fun < best.fun:
            best = res
    return solve(best.x)[0]


def fit_svi(
    k,
    iv,
    tau: float,
    iv_spread=None,
    init: SVIParams | None = None,
) -> SVIFit:
    """Fit raw SVI to one expiry. `iv_spread` = ask vol - bid vol, used for weights.

    Step 1: quasi-explicit fit (Zeliade, 2009) gives a good, fast first guess.
    Step 2: a short penalised least squares polish adds the no-arbitrage terms.
    """
    k = np.asarray(k, dtype=float)
    iv = np.asarray(iv, dtype=float)
    ok = np.isfinite(k) & np.isfinite(iv) & (iv > 0)
    k, iv = k[ok], iv[ok]
    if iv_spread is None:
        weight = np.ones_like(iv)
    else:
        spread = np.asarray(iv_spread, dtype=float)[ok]
        fallback = np.nanmax(spread[np.isfinite(spread)], initial=0.05)
        spread = np.where(np.isfinite(spread), spread, fallback)
        weight = 1.0 / np.clip(spread, 0.002, 0.2)
    weight = weight / np.mean(weight)

    w = iv**2 * tau
    w_max = float(w.max())
    span = max(float(np.ptp(k)), 0.05)
    k_check = np.linspace(k.min() - span, k.max() + span, 41)
    # The bottom of the smile (m) must sit near the quoted strikes, and the
    # smile cannot bend on a scale finer than the strike spacing. Without these
    # limits the fit can collapse to a straight line with a far-away kink.
    k_sorted = np.sort(k)
    spacing = float(np.median(np.diff(k_sorted))) if k.size > 1 else 0.01
    m_range = (k.min() - 0.5 * span, k.max() + 0.5 * span)
    s_range = (max(1e-3, spacing), 2.0)

    starts = []
    if init is not None:
        starts = [(float(np.clip(init.m, *m_range)), float(np.clip(init.s, *s_range)))]
    # Unweighted on purpose: it is far more robust at finding the right basin.
    # The bid/ask weights are applied in the local polish below.
    x0 = _quasi_explicit(k, iv, np.ones_like(iv), tau, m_range, s_range, starts, k_check)

    lower = [-w_max, 0.0, -0.999, m_range[0], s_range[0]]
    upper = [w_max, 4.0 / tau, 0.999, m_range[1], s_range[1]]
    x0 = np.clip(x0, lower, upper)
    x0[1] = max(x0[1], 1e-6)
    res = least_squares(
        _residuals,
        x0,
        bounds=(lower, upper),
        args=(k, iv, weight, tau, k_check),
        method="trf",
        max_nfev=200,
    )

    params = SVIParams(*res.x)
    model_vol = np.sqrt(np.maximum(svi_total_variance(k, *res.x), 1e-10) / tau)
    rmse = float(np.sqrt(np.mean((model_vol - iv) ** 2)))
    g = svi_g(k_check, params)
    return SVIFit(params, rmse, int(len(k)), float(tau), bool((g >= -1e-6).all()))
