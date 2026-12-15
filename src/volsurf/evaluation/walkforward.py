"""Walk-forward backtest.

One train/test split is not enough here. With a 21-day target, a 15% test
block holds only about 20 independent observations, so the result depends on
which market regime happens to fall into it.

Instead we roll forward through time. For each fold:

    |---------------- train ----------------|-- val --|== test ==|
                                                       fold start

* train  : every date before the validation block (expanding window)
* val    : the year before the fold, used only for early stopping
* test   : the next unseen block

Gaps of `horizon` days are left between blocks so no target overlaps the next
block. Every model, baselines included, is refitted on each fold with exactly
the same data. Test forecasts from all folds are pooled and scored together.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from volsurf.evaluation.metrics import error_by_cell, error_by_regime, evaluate_forecasts
from volsurf.models.baselines import PCAFactorVAR, Persistence
from volsurf.surface.build import SurfaceHistory
from volsurf.training.dataset import Split
from volsurf.training.trainer import TrainConfig, predict_changes, train


def walk_forward_splits(
    n_dates: int,
    lookback: int,
    horizon: int,
    n_folds: int = 4,
    test_share: float = 0.4,
    val_days: int = 252,
) -> list[Split]:
    first = lookback - 1
    last = n_dates - 1 - horizon
    n = last - first + 1
    start = first + int(round(n * (1 - test_share)))
    edges = np.linspace(start, last + 1, n_folds + 1).round().astype(int)
    splits = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        val_start = a - val_days
        train = np.arange(first, val_start - horizon)
        val = np.arange(val_start, a - horizon)
        test = np.arange(a, b)
        splits.append(Split(train, val, test))
    return splits


def run_walk_forward(
    hist: SurfaceHistory,
    configs: dict[str, TrainConfig],
    horizon: int,
    n_folds: int = 4,
    test_share: float = 0.4,
    extra_forecasts=None,
    verbose: bool = True,
):
    """Return (pooled test indices, dict of forecasts (N, T, M), per-fold table).

    `extra_forecasts(idx, horizon)` can add more forecasts (e.g. a simulator
    oracle) for the same test dates.
    """
    iv = hist.iv
    exo = None  # the PCA baseline uses the surfaces only (spot features hurt out of sample)
    lookback = max([c.lookback for c in configs.values()] + [2])
    splits = walk_forward_splits(len(hist), lookback, horizon, n_folds, test_share)

    pooled: dict[str, list[np.ndarray]] = {}
    fold_rows = []
    for f, sp in enumerate(splits):
        if verbose:
            d0 = pd.Timestamp(hist.dates[sp.test[0]]).date()
            d1 = pd.Timestamp(hist.dates[sp.test[-1]]).date()
            print(f"fold {f + 1}/{len(splits)}: train {len(sp.train)}, test {d0} .. {d1}")
        fc = {"persistence": Persistence().predict(iv, sp.test)}
        pca = PCAFactorVAR(n_factors=5, lags=2, horizon=horizon)
        pca.fit(iv, sp.train, exo, val_idx=sp.val)
        fc["pca_var"] = pca.predict(iv, sp.test, exo)
        for name, cfg in configs.items():
            cfg = replace(cfg, horizon=horizon)
            res = train(hist, cfg, verbose=False, split=sp)
            xs, xe, today = res.windows.inputs(sp.test)
            d = predict_changes(res.model, torch.from_numpy(xs), torch.from_numpy(xe))
            fc[name] = today + d * res.windows.norm.dy_std
            if verbose:
                print(f"  {name}: best epoch {res.best_epoch}")
        if extra_forecasts is not None:
            fc.update(extra_forecasts(sp.test, horizon))

        realised = iv[sp.test + horizon]
        ref = ((fc["persistence"] - realised) ** 2).sum()
        for name, pred in fc.items():
            pooled.setdefault(name, []).append(pred)
            fold_rows.append(
                {
                    "fold": f + 1,
                    "model": name,
                    "oos_r2": 1 - ((pred - realised) ** 2).sum() / ref,
                }
            )

    test_idx = np.concatenate([sp.test for sp in splits])
    forecasts = {k: np.concatenate(v) for k, v in pooled.items()}
    folds = pd.DataFrame(fold_rows).pivot(index="model", columns="fold", values="oos_r2")
    folds.columns = [f"fold {c}" for c in folds.columns]
    return test_idx, forecasts, folds


def write_backtest_report(hist, test_idx, forecasts, folds, horizon, out_dir):
    from volsurf.evaluation.report import _markdown
    from volsurf.viz import plots

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid = hist.grid
    realised = hist.iv[test_idx + horizon]
    today = hist.iv[test_idx]
    table = evaluate_forecasts(forecasts, realised, today, grid, horizon)
    regimes = pd.DataFrame(
        {n: error_by_regime(f, realised, today, grid) for n, f in forecasts.items()}
    ).T
    table = table.join(regimes.add_prefix("rmse_")).join(folds)
    table.to_csv(out / "metrics.csv")
    np.savez_compressed(
        out / "forecasts.npz",
        dates=hist.dates[test_idx].astype("int64"),
        realised=realised,
        **forecasts,
    )

    md = _markdown(table, hist, test_idx, horizon, explained=None)
    fold_md = ["", "Out-of-sample R² vs persistence in each walk-forward fold:", ""]
    fold_md.append("| model | " + " | ".join(folds.columns) + " |")
    fold_md.append("|---|" + "---:|" * len(folds.columns))
    for name in table.index:
        fold_md.append(f"| {name} | " + " | ".join(f"{v:+.3f}" for v in folds.loc[name]) + " |")
    (out / "metrics.md").write_text(md + "\n".join(fold_md) + "\n")

    plots.plot_error_heatmaps(
        {n: error_by_cell(f, realised) for n, f in forecasts.items() if n != "oracle"},
        grid,
        out / "error_heatmaps.png",
    )
    plots.plot_forecast_path(
        hist.dates[test_idx + horizon],
        realised,
        {n: f for n, f in forecasts.items() if n in ("persistence", "pca_var", "lstm", "mlp")},
        grid,
        out / "forecast_path.png",
    )
    return table
