"""How good is a surface forecast?

All errors are in implied vol points (1 vol point = 0.01).

rmse / mae         error of the forecast surface vs the realised one
oos_r2             1 - SSE(model) / SSE(persistence). Share of the persistence
                   error the model removes. > 0 means it beats "no change".
dir_acc_atm        how often the sign of the forecast 30d ATM change is right, on the
                   days the model calls a direction (a "no change" forecast is skipped)
dm_stat / dm_p     Diebold-Mariano test of equal accuracy vs persistence, with a
                   Newey-West variance (daily losses are autocorrelated). A small
                   p-value with a negative statistic means the model is
                   significantly more accurate.
arb_free_pct       share of forecast surfaces with no calendar or butterfly
                   violations
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from volsurf.surface.arbitrage import check_surface
from volsurf.surface.grid import SurfaceGrid

VOL_PTS = 100.0


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int = 1):
    """DM test on daily losses. Negative statistic = model a is more accurate."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    d_mean = d.mean()
    lags = max(horizon - 1, int(np.floor(n ** (1 / 3))))
    dc = d - d_mean
    var = dc @ dc / n
    for lag in range(1, lags + 1):
        cov = dc[lag:] @ dc[:-lag] / n
        var += 2 * (1 - lag / (lags + 1)) * cov
    stat = d_mean / np.sqrt(max(var, 1e-20) / n)
    # Harvey, Leybourne and Newbold small-sample correction
    stat *= np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)


def evaluate_forecasts(
    forecasts: dict[str, np.ndarray],
    realised: np.ndarray,
    today: np.ndarray,
    grid: SurfaceGrid,
    horizon: int = 1,
    reference: str = "persistence",
) -> pd.DataFrame:
    """One row per model. All arrays are implied vols, shape (N, T, M)."""
    T, M = grid.shape
    atm_col = int(np.argmin(np.abs(grid.x)))
    row_30d = int(np.argmin(np.abs(np.asarray(grid.tenors_days) - 30)))
    ref_err = forecasts[reference] - realised if reference in forecasts else today - realised
    ref_daily = (ref_err**2).mean(axis=(1, 2))
    true_move = realised[:, row_30d, atm_col] - today[:, row_30d, atm_col]

    rows = []
    for name, pred in forecasts.items():
        err = pred - realised
        daily = (err**2).mean(axis=(1, 2))
        pred_move = pred[:, row_30d, atm_col] - today[:, row_30d, atm_col]
        called = (np.abs(true_move) > 1e-6) & (np.abs(pred_move) > 1e-9)
        dir_acc = (
            np.mean(np.sign(pred_move[called]) == np.sign(true_move[called]))
            if called.any()
            else np.nan
        )
        if name == reference:
            dm_stat, dm_p = np.nan, np.nan
            dir_acc = np.nan
        else:
            dm_stat, dm_p = diebold_mariano(daily, ref_daily, horizon)
        w = pred**2 * grid.tau[None, :, None]
        arb_free = np.mean(
            [
                (r := check_surface(w[i], grid)).calendar_violations == 0
                and r.butterfly_violations == 0
                for i in range(len(w))
            ]
        )
        rows.append(
            {
                "model": name,
                "rmse": VOL_PTS * np.sqrt(np.mean(err**2)),
                "mae": VOL_PTS * np.mean(np.abs(err)),
                "rmse_atm_30d": VOL_PTS * np.sqrt(np.mean(err[:, row_30d, atm_col] ** 2)),
                "oos_r2": 1 - np.sum(err**2) / np.sum(ref_err**2),
                "dir_acc_atm": dir_acc,
                "dm_stat": dm_stat,
                "dm_p": dm_p,
                "arb_free_pct": 100 * arb_free,
            }
        )
    return pd.DataFrame(rows).set_index("model")


def error_by_cell(pred: np.ndarray, realised: np.ndarray) -> np.ndarray:
    """RMSE per grid point in vol points, shape (T, M)."""
    return VOL_PTS * np.sqrt(np.mean((pred - realised) ** 2, axis=0))


def error_by_regime(
    pred: np.ndarray, realised: np.ndarray, today: np.ndarray, grid: SurfaceGrid, q: float = 0.8
):
    """RMSE on calm vs stressed days (stressed = 30d ATM vol in its top quintile)."""
    atm_col = int(np.argmin(np.abs(grid.x)))
    row_30d = int(np.argmin(np.abs(np.asarray(grid.tenors_days) - 30)))
    level = today[:, row_30d, atm_col]
    stressed = level >= np.quantile(level, q)
    err = (pred - realised) ** 2
    return {
        "calm": VOL_PTS * np.sqrt(err[~stressed].mean()),
        "stressed": VOL_PTS * np.sqrt(err[stressed].mean()),
    }
