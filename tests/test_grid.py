import numpy as np

from volsurf.surface.arbitrage import calendar_gaps, check_surface
from volsurf.surface.grid import SurfaceGrid, calendar_interp, surface_on_grid
from volsurf.surface.ssvi import ssvi_total_variance
from volsurf.surface.svi import SVIFit, SVIParams


def _ssvi_surface(grid, theta_fn, rho=-0.7, eta=1.0):
    k = grid.k()
    theta = theta_fn(grid.tau)[:, None]
    return ssvi_total_variance(k, theta, rho, eta, 0.45)


def test_ssvi_surface_has_no_arbitrage():
    grid = SurfaceGrid()
    w = _ssvi_surface(grid, lambda t: 0.04 * t)
    rep = check_surface(w, grid)
    assert rep.calendar_violations == 0
    assert rep.butterfly_violations == 0


def test_detects_calendar_arbitrage():
    grid = SurfaceGrid()
    w = _ssvi_surface(grid, lambda t: 0.04 * t)
    w[4] = w[3] * 0.9  # longer tenor with less total variance
    rep = check_surface(w, grid)
    assert rep.calendar_violations > 0
    assert rep.worst_calendar < 0


def test_calendar_interp_is_exact_for_linear_rows():
    grid = SurfaceGrid()
    k = grid.k()
    w = 0.05 + 0.1 * k + 0.02 * grid.tau[:, None]  # linear in k on every row
    gaps = calendar_gaps(w, grid)
    expected = 0.02 * (grid.tau[1:] - grid.tau[:-1])[:, None]
    np.testing.assert_allclose(gaps, np.broadcast_to(expected, gaps.shape), atol=1e-12)
    lo, hi, frac = calendar_interp(grid)
    assert (frac >= 0).all() and (frac <= 1).all()


def test_surface_on_grid_interpolates_between_expiries():
    grid = SurfaceGrid(tenors_days=(30, 60, 90), moneyness=(-0.2, 0.0, 0.2))
    # flat 20% vol everywhere -> grid vol must be exactly 20%
    fits = [
        SVIFit(SVIParams(a=0.04 * t, b=0.0, rho=0.0, m=0.0, s=0.1), 0.0, 10, t, True)
        for t in (20 / 365, 75 / 365, 120 / 365)
    ]
    w = surface_on_grid(fits, grid)
    iv = np.sqrt(w / grid.tau[:, None])
    np.testing.assert_allclose(iv, 0.2, atol=1e-12)
