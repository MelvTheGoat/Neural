"""Put each day's surface on the same fixed grid so days can be compared.

Grid
----
Rows are tenors (days to expiry). Columns are time-scaled moneyness
x = k / sqrt(T), with k = ln(K / F). On a fixed k grid, a 2-week smile and a
2-year smile would cover very different numbers of standard deviations. Scaling
by sqrt(T) keeps every row covering a similar part of its smile (x = -0.6 is
about 3 standard deviations down for a 20% vol stock at any tenor).

Interpolation across expiries
-----------------------------
Listed expiries change every day, grid tenors do not. Between two fitted
expiries we interpolate total variance w linearly in T at fixed k. If the input
smiles have no calendar arbitrage this keeps the output free of it too. We
first enforce w_{i+1}(k) >= w_i(k) on the inputs (a running maximum across
expiries), which fixes small calendar violations caused by noisy fits.
Outside the listed range we keep the implied vol flat.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from volsurf.surface.svi import SVIFit, svi_total_variance

DEFAULT_TENORS = (14, 30, 60, 91, 182, 273, 365, 547, 730)
DEFAULT_MONEYNESS = tuple(np.round(np.linspace(-0.6, 0.2, 9), 4))


@dataclass(frozen=True)
class SurfaceGrid:
    tenors_days: tuple[int, ...] = DEFAULT_TENORS
    moneyness: tuple[float, ...] = field(default=DEFAULT_MONEYNESS)

    @property
    def tau(self) -> np.ndarray:
        return np.asarray(self.tenors_days, dtype=float) / 365.0

    @property
    def x(self) -> np.ndarray:
        return np.asarray(self.moneyness, dtype=float)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.tenors_days), len(self.moneyness)

    def k(self) -> np.ndarray:
        """Log-moneyness of every grid point, shape (n_tenors, n_moneyness)."""
        return self.x[None, :] * np.sqrt(self.tau)[:, None]

    def tenor_labels(self) -> list[str]:
        out = []
        for d in self.tenors_days:
            if d < 30:
                out.append(f"{d}d")
            elif d % 365 == 0:
                out.append(f"{d // 365}y")
            else:
                out.append(f"{round(d / 30.4)}m")
        return out


def surface_on_grid(fits: list[SVIFit], grid: SurfaceGrid) -> np.ndarray:
    """Total variance on the grid, shape (n_tenors, n_moneyness). NaN if no fits."""
    T, M = grid.shape
    if not fits:
        return np.full((T, M), np.nan)
    fits = sorted(fits, key=lambda f: f.tau)
    taus = np.array([f.tau for f in fits])
    params = np.stack([f.params.to_array() for f in fits])
    k = grid.k()

    out = np.empty((T, M))
    for i, tau_g in enumerate(grid.tau):
        kk = k[i]
        # total variance of every fitted expiry at this row's strikes
        w_all = np.stack([svi_total_variance(kk, *p) for p in params])
        w_all = np.maximum(w_all, 1e-8)
        w_all = np.maximum.accumulate(w_all, axis=0)  # calendar fix

        if tau_g <= taus[0]:
            out[i] = w_all[0] * tau_g / taus[0]
        elif tau_g >= taus[-1]:
            out[i] = w_all[-1] * tau_g / taus[-1]
        else:
            j = int(np.searchsorted(taus, tau_g)) - 1
            a = (tau_g - taus[j]) / (taus[j + 1] - taus[j])
            out[i] = (1 - a) * w_all[j] + a * w_all[j + 1]
    return out


def total_variance_to_vol(w: np.ndarray, grid: SurfaceGrid) -> np.ndarray:
    return np.sqrt(np.maximum(w, 0.0) / grid.tau[:, None])


def vol_to_total_variance(iv: np.ndarray, grid: SurfaceGrid) -> np.ndarray:
    return iv**2 * grid.tau[:, None]


def calendar_interp(grid: SurfaceGrid):
    """Fixed weights to read row i+1 at the strikes of row i.

    Because the grid scales with sqrt(T), row i+1 covers a wider k range than
    row i, so every k of row i lies inside row i+1. Returns (lo, hi, frac),
    each shape (n_tenors - 1, n_moneyness).
    """
    k = grid.k()
    T, M = grid.shape
    lo = np.zeros((T - 1, M), dtype=int)
    frac = np.zeros((T - 1, M))
    for i in range(T - 1):
        idx = np.clip(np.searchsorted(k[i + 1], k[i]) - 1, 0, M - 2)
        lo[i] = idx
        frac[i] = (k[i] - k[i + 1, idx]) / (k[i + 1, idx + 1] - k[i + 1, idx])
    return lo, lo + 1, frac
