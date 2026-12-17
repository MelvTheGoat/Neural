"""Measure the error the surface construction adds on simulated data.

python scripts/construction_report.py data/chain.csv.gz data/surfaces.npz reports

The simulator knows the true surface, so we can compare it with the surface the
pipeline rebuilt from noisy quotes. Writes reports/construction.md.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from volsurf.data.simulator import MarketConfig, true_surface
from volsurf.surface.build import SurfaceHistory


def main(chain="data/chain.csv.gz", surfaces="data/surfaces.npz", out="reports"):
    chain_path = Path(chain)
    stem = chain_path.name.split(".")[0]
    state = pd.read_csv(chain_path.with_name(stem + "_state.csv"), index_col=0, parse_dates=True)
    cfg = MarketConfig(**json.loads(chain_path.with_name(stem + "_config.json").read_text()))
    hist = SurfaceHistory.load(surfaces)
    state = state.loc[pd.to_datetime(hist.dates)]
    grid = hist.grid

    truth = np.sqrt(true_surface(state, cfg, grid) / grid.tau[None, :, None])
    err = 100 * np.abs(hist.iv - truth)  # vol points
    cell = err.mean(axis=0)
    ti, xi = np.unravel_index(np.argmax(cell), cell.shape)
    m = hist.meta

    quotes = pd.read_csv(chain, usecols=["date", "expiry"])
    per_day = quotes.groupby("date").agg(n=("expiry", "size"), exp=("expiry", "nunique"))

    lines = [
        "Surface construction on simulated data (errors in vol points).",
        "",
        "| | |",
        "|---|---|",
        f"| Days | {len(hist):,} |",
        f"| Listed quotes per day | {per_day['n'].mean():,.0f} |",
        f"| Listed expiries per day | {per_day['exp'].mean():.0f} |",
        f"| Usable OTM quotes per day after cleaning | {m['n_quotes'].mean():,.0f} |",
        f"| SVI fit error vs market quotes | {100 * m['fit_rmse_mean'].mean():.3f} |",
        f"| Error vs the true surface, median | {np.median(err):.3f} |",
        f"| Error vs the true surface, mean | {err.mean():.3f} |",
        f"| Days with calendar arbitrage | {int((m['calendar_violations'] > 0).sum())} |",
        f"| Days with butterfly arbitrage | {int((m['butterfly_violations'] > 0).sum())} |",
        f"| Largest mean error | {cell[ti, xi]:.3f} at tenor "
        f"{grid.tenor_labels()[ti]}, x = {grid.x[xi]:+.1f} |",
        f"| Mean error in the far call wing (x = {grid.x[xi]:+.1f}, all tenors) | "
        f"{cell[:, xi].mean():.3f} |",
        "",
        "Mean error by grid point (rows = tenor, columns = moneyness x):",
        "",
        "| tenor | " + " | ".join(f"{x:+.1f}" for x in grid.x) + " |",
        "|---|" + "---:|" * len(grid.x),
    ]
    for label, row in zip(grid.tenor_labels(), cell, strict=True):
        lines.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    text = "\n".join(lines) + "\n"
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "construction.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
