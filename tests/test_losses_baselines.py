import numpy as np
import torch

from volsurf.models.baselines import PCAFactorVAR, Persistence
from volsurf.models.losses import ArbitragePenalty
from volsurf.surface.arbitrage import calendar_gaps
from volsurf.surface.grid import SurfaceGrid
from volsurf.surface.ssvi import ssvi_total_variance


def _clean_iv(grid):
    w = ssvi_total_variance(grid.k(), 0.04 * grid.tau[:, None], -0.7, 1.0, 0.45)
    return np.sqrt(w / grid.tau[:, None])


def test_penalty_zero_on_clean_surface_and_positive_on_bad():
    grid = SurfaceGrid()
    pen = ArbitragePenalty(grid)
    iv = torch.tensor(_clean_iv(grid)[None], dtype=torch.float32)
    cal, fly = pen(iv)
    assert cal.item() == 0.0 and fly.item() == 0.0

    bad = iv.clone()
    bad[0, 5] *= 0.6  # big dip in one tenor -> calendar arbitrage with the next tenor
    bad[0, 2, 4] *= 0.5  # sharp hole in a smile -> butterfly arbitrage
    cal, fly = pen(bad)
    assert cal.item() > 0 and fly.item() > 0


def test_torch_calendar_matches_numpy():
    grid = SurfaceGrid()
    rng = np.random.default_rng(0)
    iv = _clean_iv(grid) * (1 + 0.2 * rng.standard_normal(grid.shape))
    w = iv**2 * grid.tau[:, None]
    gaps_np = calendar_gaps(w, grid)
    pen = ArbitragePenalty(grid)
    wt = torch.tensor(w[None], dtype=torch.float64)
    rel = (gaps_np / w[:-1]).clip(max=0) ** 2
    assert np.isclose(pen.calendar(wt.float()).item(), rel.mean(), rtol=1e-4)


def test_pca_var_learns_ar1_dynamics():
    rng = np.random.default_rng(0)
    n, T, M = 1500, 4, 5
    base = rng.standard_normal((T, M))
    f = np.zeros(n)
    for t in range(1, n):
        f[t] = 0.5 * f[t - 1] + 0.1 * rng.standard_normal()
    iv = 0.2 + 0.02 * f[:, None, None] * base[None]
    idx = np.arange(1, n - 1)
    model = PCAFactorVAR(n_factors=1, lags=1, ridge=0.0).fit(iv, idx[:1000])
    test = idx[1000:]
    err_model = np.mean((model.predict(iv, test) - iv[test + 1]) ** 2)
    err_rw = np.mean((Persistence().predict(iv, test) - iv[test + 1]) ** 2)
    assert err_model < 0.8 * err_rw
