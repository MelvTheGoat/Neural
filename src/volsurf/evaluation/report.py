"""Compare every model on the same out-of-sample test days and write a report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from volsurf.evaluation.metrics import error_by_cell, error_by_regime, evaluate_forecasts
from volsurf.models.baselines import PCAFactorVAR, Persistence
from volsurf.surface.build import SurfaceHistory
from volsurf.training.dataset import SurfaceWindows, chronological_split
from volsurf.training.trainer import load_checkpoint, predict_changes
from volsurf.viz import plots


def neural_forecast(run_dir: str | Path, hist: SurfaceHistory, idx: np.ndarray) -> np.ndarray:
    """Forecast surfaces (implied vols) for sample dates `idx` with a saved model."""
    model, cfg, norm, grid = load_checkpoint(Path(run_dir) / "model.pt")
    if grid != hist.grid:
        raise ValueError(f"{run_dir} was trained on a different grid")
    win = SurfaceWindows(hist, cfg.lookback, cfg.horizon, cfg.use_exo)
    win.norm = norm
    x_surf, x_exo, today = win.inputs(idx)
    d = predict_changes(model, torch.from_numpy(x_surf), torch.from_numpy(x_exo))
    return today + d * norm.dy_std, cfg


def build_report(
    hist: SurfaceHistory,
    run_dirs: list[str | Path],
    out_dir: str | Path,
    horizon: int = 1,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    iv = hist.iv
    grid = hist.grid

    # Common test days: intersection of every model's own test split.
    lookbacks = [20]
    cfgs = {}
    for rd in run_dirs:
        _, cfg, _, _ = load_checkpoint(Path(rd) / "model.pt")
        if cfg.horizon != horizon:
            raise ValueError(f"{rd} has horizon {cfg.horizon}, report uses {horizon}")
        cfgs[Path(rd).name] = cfg
        lookbacks.append(cfg.lookback)
    max_lb = max(lookbacks)
    split = chronological_split(len(hist), max_lb, horizon, val_frac, test_frac)
    test = split.test
    train_for_baseline = split.train

    exo = None  # the PCA baseline uses the surfaces only (spot features hurt out of sample)
    forecasts = {"persistence": Persistence().predict(iv, test)}
    pca = PCAFactorVAR(n_factors=5, lags=2, horizon=horizon)
    pca.fit(iv, train_for_baseline, exo, val_idx=split.val)
    forecasts["pca_var"] = pca.predict(iv, test, exo)
    for rd in run_dirs:
        name = cfgs[Path(rd).name].model
        forecasts[name], _ = neural_forecast(rd, hist, test)

    realised = iv[test + horizon]
    today = iv[test]
    table = evaluate_forecasts(forecasts, realised, today, grid, horizon)
    regimes = pd.DataFrame(
        {name: error_by_regime(f, realised, today, grid) for name, f in forecasts.items()}
    ).T
    table = table.join(regimes.add_prefix("rmse_"))

    table.to_csv(out / "metrics.csv")
    (out / "metrics.md").write_text(_markdown(table, hist, test, horizon, pca.explained_))

    plots.plot_error_heatmaps(
        {n: error_by_cell(f, realised) for n, f in forecasts.items()},
        grid,
        out / "error_heatmaps.png",
    )
    plots.plot_forecast_path(
        hist.dates[test + horizon], realised, forecasts, grid, out / "forecast_path.png"
    )
    histories = {}
    for rd in run_dirs:
        hp = Path(rd) / "history.json"
        if hp.exists():
            histories[cfgs[Path(rd).name].model] = json.loads(hp.read_text())
    if histories:
        plots.plot_training_curves(histories, out / "training_curves.png")
    return table


def _markdown(table: pd.DataFrame, hist, test, horizon, explained) -> str:
    start = pd.Timestamp(hist.dates[test[0]]).date()
    end = pd.Timestamp(hist.dates[test[-1] + horizon]).date()
    cols = {
        "rmse": "RMSE",
        "mae": "MAE",
        "rmse_atm_30d": "RMSE 30d ATM",
        "rmse_calm": "RMSE calm",
        "rmse_stressed": "RMSE stressed",
        "oos_r2": "R² vs persistence",
        "dir_acc_atm": "Direction hit rate",
        "dm_stat": "DM stat",
        "dm_p": "DM p-value",
        "arb_free_pct": "Arbitrage-free %",
    }
    t = table[list(cols)].rename(columns=cols).copy()
    lines = [
        f"Test period {start} to {end} ({len(test)} days), horizon {horizon} day(s).",
        "Errors in implied vol points."
        + ("" if explained is None else f" PCA explains {100 * explained:.2f}% of variance."),
        "",
        "| model | " + " | ".join(t.columns) + " |",
        "|---|" + "---:|" * len(t.columns),
    ]
    for name, row in t.iterrows():
        cells = []
        for c, v in row.items():
            if pd.isna(v):
                cells.append("–")
            elif c == "Direction hit rate":
                cells.append(f"{100 * v:.1f}%")
            elif c in ("R² vs persistence",):
                cells.append(f"{v:+.3f}")
            elif c == "DM p-value":
                cells.append(f"{v:.3g}")
            elif c == "Arbitrage-free %":
                cells.append(f"{v:.1f}")
            else:
                cells.append(f"{v:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
