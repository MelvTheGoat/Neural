"""Regenerate the charts in docs/images/ from the surfaces and backtest reports.

python scripts/readme_figures.py data/surfaces.npz data/chain.csv.gz reports docs/images

Simulated days are labelled by their position in the simulation, never by a
calendar date, so no chart reads like a claim about real markets.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from volsurf.data.loaders import load_chain
from volsurf.surface.build import SurfaceHistory
from volsurf.surface.prep import PrepConfig, prepare_day
from volsurf.viz import plots


def main(
    surfaces="data/surfaces.npz", chain="data/chain.csv.gz", reports="reports", out="docs/images"
):
    out = Path(out)
    hist = SurfaceHistory.load(surfaces)
    iv, grid = hist.iv, hist.grid
    tenors = list(grid.tenors_days)
    j0 = int(np.argmin(np.abs(grid.x)))
    atm = iv[:, tenors.index(30), j0]
    slope = iv[:, tenors.index(365), j0] - atm

    # calm: an ordinary quiet day (25th percentile of 30d ATM vol, upward term structure);
    # stressed: the highest 30d ATM vol
    calm_pool = np.where(slope > 0)[0]
    target = np.quantile(atm, 0.25)
    calm = int(calm_pool[np.argmin(np.abs(atm[calm_pool] - target))])
    stressed = int(np.argmax(atm))

    def label(i):
        return f"simulated day {i + 1:,}"

    plots.plot_surface_3d(
        iv[calm], grid, f"Calm day ({label(calm)}): upward term structure", out / "surface_calm.png"
    )
    plots.plot_surface_3d(
        iv[stressed],
        grid,
        f"Stressed day ({label(stressed)}): inverted term structure",
        out / "surface_stressed.png",
    )

    day = pd.Timestamp(hist.dates[calm])
    quotes = load_chain(chain)
    quotes = prepare_day(quotes[quotes["date"] == day], PrepConfig())
    plots.plot_smiles(
        iv[calm],
        grid,
        f"Fitted surface vs market quotes ({label(calm)})",
        out / "smiles.png",
        quotes,
    )
    plots.plot_history(hist.dates, iv, grid, out / "history.png", hist.meta["spot"].to_numpy())

    shutil.copy(Path(reports) / "summary.png", out / "results_r2.png")
    shutil.copy(Path(reports) / "h21" / "forecast_path.png", out / "forecast_path_21d.png")
    print(f"charts written to {out}/ (calm = {label(calm)}, stressed = {label(stressed)})")


if __name__ == "__main__":
    main(*sys.argv[1:])
