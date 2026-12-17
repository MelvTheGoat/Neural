"""Collect real option chains every trading day and summarise them.

Three pieces, used by the scheduled GitHub Actions in `.github/workflows/`:

* `should_fetch` decides whether a scheduled run should fetch at all. GitHub's
  cron runs in UTC and New York moves its clocks, so the fetch workflow is
  scheduled twice and this guard lets only the run inside the last hour of
  trading through.
* `check_snapshot` refuses a chain that looks broken (too few quotes, no
  expiries, mostly zero bids, or the wrong date). A silent empty file would be
  worse than a failed run.
* `live_summary` builds surfaces from every snapshot collected so far and writes
  `summary.md` plus two charts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NEW_YORK = ZoneInfo("America/New_York")
WINDOW_START = time(15, 0)
WINDOW_END = time(16, 0)


def snapshot_path(out_dir: str | Path, ticker: str, day) -> Path:
    """Where `save_snapshot` writes the chain for `day` (same naming)."""
    return Path(out_dir) / f"{ticker.upper()}_{pd.Timestamp(day).strftime('%Y-%m-%d')}.csv.gz"


def should_fetch(
    now: datetime, out_dir: str | Path, ticker: str = "SPY", ignore_time: bool = False
) -> tuple[bool, str]:
    """Return (fetch?, reason). `now` must be timezone-aware."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    ny = now.astimezone(NEW_YORK)
    path = snapshot_path(out_dir, ticker, ny.date())
    if path.exists():
        return False, f"{path.name} already exists"
    if not ignore_time:
        if ny.weekday() >= 5:
            return False, f"{ny:%A} in New York, the market is closed"
        if not (WINDOW_START <= ny.time() < WINDOW_END):
            return False, f"{ny:%H:%M} in New York is outside the 15:00-16:00 window"
    return True, f"fetching for {ny.date()}"


@dataclass
class SnapshotRules:
    min_quotes: int = 2000
    min_expiries: int = 8
    max_zero_bid_share: float = 0.5


def check_snapshot(
    chain: pd.DataFrame, expected_date=None, rules: SnapshotRules | None = None
) -> list[str]:
    """Problems that should stop a snapshot from being saved (empty list = fine)."""
    rules = rules or SnapshotRules()
    problems = []
    n = len(chain)
    if n < rules.min_quotes:
        problems.append(f"only {n} quotes (need at least {rules.min_quotes})")
    n_exp = chain["expiry"].nunique() if n else 0
    if n_exp < rules.min_expiries:
        problems.append(f"only {n_exp} expiries (need at least {rules.min_expiries})")
    if n:
        zero_bid = float((chain["bid"].fillna(0) <= 0).mean())
        if zero_bid > rules.max_zero_bid_share:
            problems.append(
                f"{zero_bid:.0%} of quotes have no bid (limit {rules.max_zero_bid_share:.0%})"
            )
        if expected_date is not None:
            days = pd.to_datetime(chain["date"]).dt.date.unique()
            want = pd.Timestamp(expected_date).date()
            if len(days) != 1 or days[0] != want:
                got = ", ".join(map(str, days))
                problems.append(f"quote date {got} is not {want} (market holiday or stale data)")
    return problems


# ---------------------------------------------------------------- summary

ATM_TENOR = 30  # days
LONG_TENOR = 365
SKEW_X = -0.3
LOOKBACK = 20


def surface_numbers(iv: np.ndarray, grid) -> pd.DataFrame:
    """30-day ATM vol, 1-month skew and term slope for each day, in vol points."""
    tenors = list(grid.tenors_days)
    x = np.round(grid.x, 6)
    i1m, i1y = tenors.index(ATM_TENOR), tenors.index(LONG_TENOR)
    j0, js = int(np.argmin(np.abs(x))), int(np.argmin(np.abs(x - SKEW_X)))
    return pd.DataFrame(
        {
            "atm_30d": 100 * iv[:, i1m, j0],
            "skew_1m": 100 * (iv[:, i1m, js] - iv[:, i1m, j0]),
            "term_slope": 100 * (iv[:, i1y, j0] - iv[:, i1m, j0]),
        }
    )


def _change(series: pd.Series, days: int = 5) -> str:
    if len(series) <= days:
        return "n/a (fewer than 6 days)"
    return f"{series.iloc[-1] - series.iloc[-1 - days]:+.2f}"


def forecast_test(hist, run_dirs, horizon: int) -> pd.DataFrame:
    """Persistence vs saved models on every real day that has a full window and a target."""
    from volsurf.evaluation.report import neural_forecast

    iv = hist.iv
    idx = np.arange(LOOKBACK - 1, len(hist) - horizon)
    real = iv[idx + horizon]
    base_err = ((iv[idx] - real) ** 2).mean()
    rows = [{"model": "persistence", "rmse": 100 * np.sqrt(base_err), "r2": 0.0}]
    for rd in run_dirs:
        pred, cfg = neural_forecast(rd, hist, idx)
        if cfg.horizon != horizon:
            raise ValueError(f"{rd} has horizon {cfg.horizon}, summary uses {horizon}")
        err = ((pred - real) ** 2).mean()
        rows.append({"model": cfg.model, "rmse": 100 * np.sqrt(err), "r2": 1 - err / base_err})
    out = pd.DataFrame(rows).set_index("model")
    out.attrs["n_days"] = len(idx)
    return out


def live_summary(
    source: str | Path,
    out_dir: str | Path,
    run_dirs: list[str] | None = None,
    horizon: int = 5,
    ticker: str = "SPY",
    jobs: int = 1,
) -> str:
    from volsurf.data.loaders import load_chain
    from volsurf.surface.build import build_surfaces

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(source).glob(f"{ticker.upper()}_*.csv.gz"))
    if not files:
        text = f"# Live {ticker} data\n\nNo snapshots collected yet.\n"
        (out / "summary.md").write_text(text)
        return text

    chain = load_chain(Path(source) / f"{ticker.upper()}_*.csv.gz")
    hist = build_surfaces(chain, n_jobs=jobs)
    m = hist.meta
    nums = surface_numbers(hist.iv, hist.grid)
    n = len(hist)
    first, last = pd.Timestamp(hist.dates[0]).date(), pd.Timestamp(hist.dates[-1]).date()

    lines = [
        f"# Live {ticker} data",
        "",
        "Real option chains from Yahoo Finance, saved every trading day about 30 minutes "
        "before the close.",
        "",
        "## Collection",
        "",
        "| | |",
        "|---|---|",
        f"| Snapshots saved | {len(files)} |",
        f"| Days with a usable surface | {n} |",
        f"| Date range | {first} to {last} |",
        f"| Quotes per day after cleaning | {m['n_quotes'].mean():,.0f} on average, "
        f"{int(m['n_quotes'].iloc[-1]):,} on the latest day |",
        f"| SVI fit error vs quotes | {100 * m['fit_rmse_mean'].mean():.3f} vol points "
        "on average |",
        f"| Days with calendar arbitrage | {int((m['calendar_violations'] > 0).sum())} of {n} |",
        f"| Days with butterfly arbitrage | {int((m['butterfly_violations'] > 0).sum())} of {n} |",
        "",
        f"## Market on {last}",
        "",
        "Vol points. Change is over the last 5 trading days collected.",
        "",
        "| | Latest | 5-day change |",
        "|---|---:|---:|",
        f"| 30-day ATM vol | {nums['atm_30d'].iloc[-1]:.2f} | {_change(nums['atm_30d'])} |",
        f"| Skew (1 month, vol at x = -0.3 minus ATM) | {nums['skew_1m'].iloc[-1]:.2f} | "
        f"{_change(nums['skew_1m'])} |",
        f"| Term slope (1-year ATM minus 1-month ATM) | {nums['term_slope'].iloc[-1]:.2f} | "
        f"{_change(nums['term_slope'])} |",
        "",
        "## Forecast test on real data",
        "",
    ]
    need = LOOKBACK + horizon
    if n < need:
        lines.append(f"{need - n} more trading days needed for the first real-data forecast test.")
    elif not run_dirs:
        lines.append("Enough days collected, but no trained models were given (`--runs`).")
    else:
        table = forecast_test(hist, run_dirs, horizon)
        lines += [
            f"{horizon}-day-ahead forecasts on {table.attrs['n_days']} real days. The models "
            "were trained on simulated data only and have never seen these days.",
            "",
            "| model | RMSE (vol pts) | R² vs persistence |",
            "|---|---:|---:|",
        ]
        lines += [f"| {k} | {r.rmse:.3f} | {r.r2:+.3f} |" for k, r in table.iterrows()]
        if table.attrs["n_days"] < 60:
            lines += ["", "Too few days to say anything yet. Read this as a running count."]
    lines += [
        "",
        "![latest surface](surface_latest.png)",
        "",
        "![30-day ATM vol](atm_history.png)",
        "",
    ]
    text = "\n".join(lines)
    (out / "summary.md").write_text(text)
    nums.assign(date=pd.to_datetime(hist.dates)).set_index("date").round(4).to_csv(
        out / "daily_numbers.csv"
    )

    from volsurf.viz.plots import plot_atm_history, plot_surface_3d

    title = f"{ticker} implied volatility surface {last}"
    plot_surface_3d(hist.iv[-1], hist.grid, title, out / "surface_latest.png")
    atm = nums["atm_30d"].to_numpy()
    plot_atm_history(pd.to_datetime(hist.dates), atm, ticker, out / "atm_history.png")
    return text
