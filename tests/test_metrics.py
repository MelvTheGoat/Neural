import numpy as np

from volsurf.evaluation.metrics import diebold_mariano, evaluate_forecasts
from volsurf.surface.grid import SurfaceGrid


def test_dm_detects_better_model():
    rng = np.random.default_rng(0)
    base = rng.chisquare(1, 500)
    worse = base + 0.5 + 0.1 * rng.standard_normal(500)
    stat, p = diebold_mariano(base, worse)
    assert stat < 0 and p < 0.01
    stat, p = diebold_mariano(base, base + 0.01 * rng.standard_normal(500))
    assert p > 0.01


def test_evaluate_forecasts_perfect_model():
    grid = SurfaceGrid()
    rng = np.random.default_rng(1)
    today = 0.2 + 0.01 * rng.standard_normal((50, *grid.shape))
    realised = today + 0.005 * rng.standard_normal(today.shape)
    table = evaluate_forecasts({"persistence": today, "oracle": realised}, realised, today, grid)
    assert table.loc["oracle", "rmse"] == 0
    assert table.loc["oracle", "oos_r2"] == 1
    assert table.loc["persistence", "oos_r2"] == 0
    assert table.loc["oracle", "dir_acc_atm"] == 1


def test_hit_rate_skips_no_change_forecasts():
    grid = SurfaceGrid()
    rng = np.random.default_rng(2)
    today = 0.2 + 0.01 * rng.standard_normal((40, *grid.shape))
    realised = today + 0.005 * rng.standard_normal(today.shape)
    flat = today.copy()  # a fully shrunk model: always "no change"
    table = evaluate_forecasts({"persistence": today, "flat": flat}, realised, today, grid)
    assert np.isnan(table.loc["flat", "dir_acc_atm"])
