"""Turn a long option chain history into a daily history of gridded surfaces.

For every quote date: clean quotes -> forwards -> implied vols -> SVI fit per
expiry -> fixed grid. Days are split into contiguous blocks and processed in
parallel. Inside a block, each expiry's fit is warm-started from the previous
day's fit of the same expiry, which is faster and keeps parameters stable.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from volsurf.surface.arbitrage import check_surface
from volsurf.surface.grid import SurfaceGrid, surface_on_grid, total_variance_to_vol
from volsurf.surface.prep import PrepConfig, prepare_day
from volsurf.surface.svi import fit_svi


@dataclass
class BuildConfig:
    prep: PrepConfig = field(default_factory=PrepConfig)
    max_fit_rmse: float = 0.03  # drop expiries the SVI cannot fit within 3 vol points
    min_slices: int = 3  # skip days with fewer good expiries than this


@dataclass
class SurfaceHistory:
    """Daily surfaces on a fixed grid.

    dates  (N,)       quote dates
    w      (N, T, M)  total implied variance
    meta   DataFrame  one row per date with spot, fit quality, arbitrage counts
    """

    grid: SurfaceGrid
    dates: np.ndarray
    w: np.ndarray
    meta: pd.DataFrame

    @property
    def iv(self) -> np.ndarray:
        return total_variance_to_vol(self.w, self.grid)

    def __len__(self) -> int:
        return len(self.dates)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            dates=self.dates.astype("datetime64[D]").astype("int64"),
            w=self.w,
            tenors=np.asarray(self.grid.tenors_days),
            moneyness=np.asarray(self.grid.moneyness),
            meta=json.dumps(self.meta.to_dict(orient="list"), default=float),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> SurfaceHistory:
        z = np.load(path, allow_pickle=False)
        grid = SurfaceGrid(
            tenors_days=tuple(int(t) for t in z["tenors"]),
            moneyness=tuple(float(x) for x in z["moneyness"]),
        )
        dates = z["dates"].astype("datetime64[D]")
        meta = pd.DataFrame(json.loads(str(z["meta"])))
        return cls(grid, dates, z["w"], meta)


def _process_block(args):
    days, grid, cfg = args
    prev = {}
    rows, surfaces = [], []
    for date, day in days:
        quotes = prepare_day(day, cfg.prep)
        fits, rmses = [], []
        if not quotes.empty:
            for expiry, g in quotes.groupby("expiry"):
                fit = fit_svi(
                    g["k"].to_numpy(),
                    g["iv"].to_numpy(),
                    float(g["tau"].iloc[0]),
                    (g["iv_ask"] - g["iv_bid"]).to_numpy(),
                    init=prev.get(expiry),
                )
                prev[expiry] = fit.params
                if fit.rmse_vol <= cfg.max_fit_rmse:
                    fits.append(fit)
                    rmses.append(fit.rmse_vol)
        if len(fits) < cfg.min_slices:
            continue
        w = surface_on_grid(fits, grid)
        rep = check_surface(w, grid)
        surfaces.append(w)
        rows.append(
            {
                "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "spot": float(day["underlying_price"].iloc[0]),
                "n_quotes": int(len(quotes)),
                "n_slices": len(fits),
                "fit_rmse_mean": float(np.mean(rmses)),
                "fit_rmse_max": float(np.max(rmses)),
                "max_tau": float(max(f.tau for f in fits)),
                "calendar_violations": rep.calendar_violations,
                "butterfly_violations": rep.butterfly_violations,
            }
        )
    return rows, surfaces


def build_surfaces(
    chain: pd.DataFrame,
    grid: SurfaceGrid | None = None,
    cfg: BuildConfig | None = None,
    n_jobs: int = 1,
    progress: bool = False,
) -> SurfaceHistory:
    grid = grid or SurfaceGrid()
    cfg = cfg or BuildConfig()
    days = list(chain.groupby("date", sort=True))
    n_blocks = max(1, min(len(days), n_jobs * 4))
    blocks = [list(b) for b in np.array_split(np.arange(len(days)), n_blocks)]
    jobs = [([days[i] for i in b], grid, cfg) for b in blocks if len(b)]

    results = []
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            for i, res in enumerate(pool.map(_process_block, jobs)):
                results.append(res)
                if progress:
                    print(f"  block {i + 1}/{len(jobs)} done", flush=True)
    else:
        for i, job in enumerate(jobs):
            results.append(_process_block(job))
            if progress:
                print(f"  block {i + 1}/{len(jobs)} done", flush=True)

    rows = [r for res in results for r in res[0]]
    surfaces = [s for res in results for s in res[1]]
    if not rows:
        raise RuntimeError("no usable surfaces were built")
    meta = pd.DataFrame(rows)
    dates = pd.to_datetime(meta["date"]).to_numpy().astype("datetime64[D]")
    return SurfaceHistory(grid, dates, np.stack(surfaces), meta)


def config_to_dict(cfg: BuildConfig) -> dict:
    return asdict(cfg)
