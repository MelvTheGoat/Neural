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


def fit_svi(
    k,
    iv,
    tau: float,
    iv_spread=None,
    init: SVIParams | None = None,
) -> SVIFit:
    """Fit raw SVI to one expiry. `iv_spread` = ask vol - bid vol, used for weights."""
    k = np.asarray(k, dtype=float)
    iv = np.asarray(iv, dtype=float)
    ok = np.isfinite(k) & np.isfinite(iv)
    k, iv = k[ok], iv[ok]
    if iv_spread is None:
        weight = np.ones_like(iv)
    else:
        spread = np.asarray(iv_spread, dtype=float)[ok]
        spread = np.where(np.isfinite(spread), spread, np.nanmax(spread[np.isfinite(spread)], initial=0.05))
        weight = 1.0 / np.clip(spread, 0.002, 0.2)
    weight = weight / np.mean(weight)

    w = iv**2 * tau
    w_max = float(w.max())
    span = max(np.ptp(k), 0.05)
    k_check = np.linspace(k.min() - span, k.max() + span, 41)

    lower = [-w_max, 1e-5, -0.999, k.min() - span, 1e-3]
    upper = [w_max, 4.0 / tau, 0.999, k.max() + span, 2.0]

    starts = []
    if init is not None:
        starts.append(np.clip(init.to_array(), lower, upper))
    k_min = float(k[np.argmin(w)])
    for m0, s0 in ((k_min, 0.1 * span + 0.01), (0.0, 0.3 * span + 0.02)):
        starts.append(np.clip([0.5 * w.min(), 0.1 * np.sqrt(tau) + 0.01, -0.5, m0, s0], lower, upper))

    best = None
    for x0 in starts:
        res = least_squares(
            _residuals,
            x0,
            bounds=(lower, upper),
            args=(k, iv, weight, tau, k_check),
            method="trf",
            x_scale="jac",
            max_nfev=400,
        )
        if best is None or res.cost < best.cost:
            best = res
        if init is not None and best.cost < 1e-6 * len(k):
            break

    params = SVIParams(*best.x)
    model_vol = np.sqrt(np.maximum(svi_total_variance(k, *best.x), 1e-10) / tau)
    rmse = float(np.sqrt(np.mean((model_vol - iv) ** 2)))
    g = svi_g(k_check, params)
    return SVIFit(params, rmse, int(len(k)), float(tau), bool((g >= -1e-6).all()))
