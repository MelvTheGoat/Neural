"""Static arbitrage checks on a gridded surface.

Calendar arbitrage: at a fixed strike (fixed k), total variance must not fall
as maturity grows. Otherwise a calendar spread has negative cost.

Butterfly arbitrage: the risk-neutral density implied by each smile must be
non-negative. With total variance w(k) this is Durrleman's condition g(k) >= 0.
We evaluate it with finite differences along each row of the grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from volsurf.surface.grid import SurfaceGrid, calendar_interp
from volsurf.surface.svi import durrleman_g


@dataclass
class ArbitrageReport:
    calendar_violations: int
    calendar_points: int
    butterfly_violations: int
    butterfly_points: int
    worst_calendar: float  # most negative w_{i+1} - w_i
    worst_butterfly: float  # most negative g

    @property
    def calendar_rate(self) -> float:
        return self.calendar_violations / max(self.calendar_points, 1)

    @property
    def butterfly_rate(self) -> float:
        return self.butterfly_violations / max(self.butterfly_points, 1)


def calendar_gaps(w: np.ndarray, grid: SurfaceGrid) -> np.ndarray:
    """w_{i+1}(k_i) - w_i(k_i) for every point of rows 0..T-2. Works on (..., T, M)."""
    lo, hi, frac = calendar_interp(grid)
    rows = np.arange(grid.shape[0] - 1)[:, None]
    nxt = w[..., rows + 1, lo] * (1 - frac) + w[..., rows + 1, hi] * frac
    return nxt - w[..., :-1, :]


def butterfly_g(w: np.ndarray, grid: SurfaceGrid) -> np.ndarray:
    """Durrleman g on interior grid points of every row. Works on (..., T, M)."""
    k = grid.k()
    dk = k[:, 1:2] - k[:, 0:1]  # uniform spacing per row
    w_c = w[..., 1:-1]
    w1 = (w[..., 2:] - w[..., :-2]) / (2 * dk)
    w2 = (w[..., 2:] - 2 * w_c + w[..., :-2]) / dk**2
    return durrleman_g(k[:, 1:-1], np.maximum(w_c, 1e-10), w1, w2)


def check_surface(w: np.ndarray, grid: SurfaceGrid, tol: float = 1e-6) -> ArbitrageReport:
    cal = calendar_gaps(w, grid)
    g = butterfly_g(w, grid)
    return ArbitrageReport(
        calendar_violations=int((cal < -tol).sum()),
        calendar_points=int(cal.size),
        butterfly_violations=int((g < -tol).sum()),
        butterfly_points=int(g.size),
        worst_calendar=float(cal.min()),
        worst_butterfly=float(g.min()),
    )
