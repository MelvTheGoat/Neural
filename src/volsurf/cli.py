"""Command line interface.

volsurf simulate  --days 2000 --out data/synthetic_chain.csv.gz
volsurf fetch     --ticker SPY --out data/live
volsurf build     --source data/synthetic_chain.csv.gz --out data/surfaces.npz
volsurf train     --surfaces data/surfaces.npz --config configs/convlstm.yaml --out runs/convlstm
volsurf evaluate  --surfaces data/surfaces.npz --runs runs/mlp runs/lstm runs/convlstm
volsurf forecast  --surfaces data/surfaces.npz --run runs/convlstm
volsurf plot      --surfaces data/surfaces.npz --out reports/figures
volsurf live-fetch   --ticker SPY --out data/live
volsurf live-summary --source data/live --out reports/live
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd


def _load_yaml(path):
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def cmd_simulate(a):
    from volsurf.data.simulator import MarketConfig, simulate_chain

    cfg = MarketConfig(n_days=a.days, seed=a.seed, start=a.start)
    print(f"simulating {a.days} trading days ...")
    chain, state = simulate_chain(cfg)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    chain.to_csv(out, index=False)
    stem = out.name.split(".")[0]
    state.to_csv(out.with_name(stem + "_state.csv"), index_label="date")
    out.with_name(stem + "_config.json").write_text(json.dumps(asdict(cfg), indent=1))
    print(f"wrote {len(chain):,} quotes to {out}")


def cmd_fetch(a):
    from volsurf.data.yahoo import fetch_chain, save_snapshot

    chain = fetch_chain(a.ticker, max_expiries=a.max_expiries)
    path = save_snapshot(chain, a.out, a.ticker)
    print(f"saved {len(chain):,} quotes for {a.ticker} to {path}")


def cmd_build(a):
    from volsurf.data.loaders import load_chain
    from volsurf.surface.build import build_surfaces

    print(f"loading {a.source} ...")
    chain = load_chain(a.source, a.format)
    print(f"{len(chain):,} quotes over {chain['date'].nunique()} days, building surfaces ...")
    hist = build_surfaces(chain, n_jobs=a.jobs, progress=True)
    hist.save(a.out)
    m = hist.meta
    print(
        f"wrote {len(hist)} surfaces to {a.out}\n"
        f"  mean SVI fit error {100 * m['fit_rmse_mean'].mean():.3f} vol pts, "
        f"days with calendar arbitrage {(m['calendar_violations'] > 0).mean():.1%}, "
        f"with butterfly arbitrage {(m['butterfly_violations'] > 0).mean():.1%}"
    )


def cmd_train(a):
    from volsurf.surface.build import SurfaceHistory
    from volsurf.training.trainer import TrainConfig, train

    params = _load_yaml(a.config) if a.config else {}
    for key in ("model", "epochs", "horizon", "lookback", "seed"):
        val = getattr(a, key)
        if val is not None:
            params[key] = val
    if a.all_data:
        params["test_frac"] = 0.0  # production model: train + validation only
    cfg = TrainConfig(**params)
    hist = SurfaceHistory.load(a.surfaces)
    out = a.out or f"runs/{cfg.model}"
    train(hist, cfg, out)
    print(f"saved model to {out}/model.pt")


def cmd_evaluate(a):
    from volsurf.evaluation.report import build_report
    from volsurf.surface.build import SurfaceHistory

    hist = SurfaceHistory.load(a.surfaces)
    table = build_report(hist, a.runs, a.out, horizon=a.horizon)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(table)
    print(f"\nreport written to {a.out}/")


def cmd_backtest(a):
    from volsurf.evaluation.walkforward import run_walk_forward, write_backtest_report
    from volsurf.surface.build import SurfaceHistory
    from volsurf.training.trainer import TrainConfig

    hist = SurfaceHistory.load(a.surfaces)
    configs = {}
    for path in a.configs:
        params = _load_yaml(path)
        params["horizon"] = a.horizon
        if a.seeds is not None:
            params["n_seeds"] = a.seeds
        cfg = TrainConfig(**params)
        configs[cfg.model] = cfg

    extra = None
    if a.sim_state:
        from volsurf.data.simulator import MarketConfig, oracle_forecast

        state = pd.read_csv(a.sim_state, index_col=0, parse_dates=True)
        state = state.loc[pd.to_datetime(hist.dates)]
        cfg_path = Path(a.sim_state.replace("_state.csv", "_config.json"))
        sim_cfg = MarketConfig(**json.loads(cfg_path.read_text()))

        def extra(idx, horizon):
            return {
                "oracle": oracle_forecast(
                    state.iloc[idx], sim_cfg, hist.grid, hist.iv[idx], horizon
                )
            }

    test_idx, forecasts, folds = run_walk_forward(
        hist, configs, a.horizon, a.folds, a.test_share, extra_forecasts=extra
    )
    table = write_backtest_report(hist, test_idx, forecasts, folds, a.horizon, a.out)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(table[["rmse", "oos_r2", "dm_p", "dir_acc_atm", "arb_free_pct"]])
    print(f"\nreport written to {a.out}/")


def cmd_forecast(a):
    from volsurf.evaluation.report import neural_forecast
    from volsurf.surface.build import SurfaceHistory

    hist = SurfaceHistory.load(a.surfaces)
    last = np.array([len(hist) - 1])
    pred, cfg = neural_forecast(a.run, hist, last)
    grid = hist.grid
    today = hist.iv[-1]
    date = pd.Timestamp(hist.dates[-1]).date()
    cols = [f"{x:+.1f}" for x in grid.x]
    fmt = lambda arr: pd.DataFrame(100 * arr, index=grid.tenor_labels(), columns=cols).round(2)  # noqa: E731
    with pd.option_context("display.width", 200):
        print(f"surface on {date} (implied vol %, rows = tenor, cols = moneyness):")
        print(fmt(today))
        print(f"\n{cfg.model} forecast {cfg.horizon} day(s) ahead, change in vol points:")
        print(fmt(pred[0] - today))
    if a.out:
        from volsurf.viz.plots import plot_surface_3d

        plot_surface_3d(pred[0], grid, f"{cfg.model} forecast from {date}", a.out)
        print(f"chart saved to {a.out}")


def cmd_plot(a):
    from volsurf.surface.build import SurfaceHistory
    from volsurf.viz import plots

    hist = SurfaceHistory.load(a.surfaces)
    out = Path(a.out)
    i = len(hist) - 1 if a.date is None else int(np.searchsorted(hist.dates, np.datetime64(a.date)))
    date = pd.Timestamp(hist.dates[i]).date()
    plots.plot_surface_3d(
        hist.iv[i], hist.grid, f"Implied volatility surface {date}", out / "surface_3d.png"
    )
    plots.plot_smiles(hist.iv[i], hist.grid, f"Smiles by tenor {date}", out / "smiles.png")
    plots.plot_history(
        hist.dates, hist.iv, hist.grid, out / "history.png", hist.meta["spot"].to_numpy()
    )
    try:
        plots.plot_surface_html(
            hist.iv[i], hist.grid, f"Implied volatility surface {date}", out / "surface_3d.html"
        )
    except ImportError:
        pass
    print(f"charts written to {out}/")


def cmd_live_fetch(a):
    """Guarded daily fetch for the scheduled workflow: skip, save, or fail loudly."""
    from datetime import datetime, timezone

    from volsurf.data.yahoo import fetch_chain, save_snapshot
    from volsurf.live import NEW_YORK, SnapshotRules, check_snapshot, should_fetch

    now = datetime.fromisoformat(a.now) if a.now else datetime.now(timezone.utc)
    go, reason = should_fetch(now, a.out, a.ticker, ignore_time=a.ignore_time)
    print(reason)
    if not go:
        return
    chain = fetch_chain(a.ticker)
    today = now.astimezone(NEW_YORK).date()
    quote_day = pd.Timestamp(chain["date"].iloc[0]).date()
    if quote_day != today:
        # Yahoo's latest session is an earlier day: a market holiday. Nothing to save.
        print(f"latest session is {quote_day}, not {today} (market holiday?), nothing saved")
        return
    rules = SnapshotRules(a.min_quotes, a.min_expiries, a.max_zero_bid)
    problems = check_snapshot(chain, today, rules)
    if problems:
        raise SystemExit("snapshot rejected, nothing saved:\n  " + "\n  ".join(problems))
    path = save_snapshot(chain, a.out, a.ticker)
    size_kb = path.stat().st_size / 1024
    print(
        f"saved {len(chain):,} quotes, {chain['expiry'].nunique()} expiries to {path} "
        f"({size_kb:.0f} KB)"
    )
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a") as f:
            f.write(f"saved={path}\n")


def cmd_live_summary(a):
    from volsurf.live import live_summary

    print(live_summary(a.source, a.out, a.runs, a.horizon, a.ticker, a.jobs))


def main(argv=None):
    p = argparse.ArgumentParser(prog="volsurf", description="Neural volatility surface forecaster")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="generate a synthetic option chain history")
    s.add_argument("--days", type=int, default=2000)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--start", default="2010-01-04")
    s.add_argument("--out", default="data/synthetic_chain.csv.gz")
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("fetch", help="save today's option chain from Yahoo Finance")
    s.add_argument("--ticker", default="SPY")
    s.add_argument("--max-expiries", type=int, default=None)
    s.add_argument("--out", default="data/live")
    s.set_defaults(func=cmd_fetch)

    s = sub.add_parser("build", help="fit daily surfaces from option chain files")
    s.add_argument("--source", required=True, help="file, folder or glob")
    s.add_argument("--format", default="auto", choices=["auto", "standard", "optionsdx", "cboe"])
    s.add_argument("--out", default="data/surfaces.npz")
    s.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    s.set_defaults(func=cmd_build)

    s = sub.add_parser("train", help="train a neural forecaster")
    s.add_argument("--surfaces", default="data/surfaces.npz")
    s.add_argument("--config", default=None)
    s.add_argument("--model", default=None, choices=["mlp", "lstm", "convlstm"])
    s.add_argument("--epochs", type=int, default=None)
    s.add_argument("--horizon", type=int, default=None)
    s.add_argument("--lookback", type=int, default=None)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--all-data", action="store_true", help="no test block (for live use)")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("evaluate", help="compare models with baselines on the test period")
    s.add_argument("--surfaces", default="data/surfaces.npz")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--horizon", type=int, default=1)
    s.add_argument("--out", default="reports")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("backtest", help="walk-forward backtest of all models")
    s.add_argument("--surfaces", default="data/surfaces.npz")
    s.add_argument("--configs", nargs="+", required=True, help="YAML files, one per model")
    s.add_argument("--horizon", type=int, default=1)
    s.add_argument("--folds", type=int, default=4)
    s.add_argument("--test-share", type=float, default=0.4)
    s.add_argument("--seeds", type=int, default=None, help="ensemble size per model")
    s.add_argument("--sim-state", default=None, help="simulator state CSV, adds the oracle")
    s.add_argument("--out", default="reports/backtest")
    s.set_defaults(func=cmd_backtest)

    s = sub.add_parser("forecast", help="forecast the next surface from the latest data")
    s.add_argument("--surfaces", default="data/surfaces.npz")
    s.add_argument("--run", required=True)
    s.add_argument("--out", default=None, help="optional PNG path for a 3D chart")
    s.set_defaults(func=cmd_forecast)

    s = sub.add_parser("plot", help="draw the surface and its history")
    s.add_argument("--surfaces", default="data/surfaces.npz")
    s.add_argument("--date", default=None)
    s.add_argument("--out", default="reports/figures")
    s.set_defaults(func=cmd_plot)

    s = sub.add_parser("live-fetch", help="guarded daily fetch used by the scheduled workflow")
    s.add_argument("--ticker", default="SPY")
    s.add_argument("--out", default="data/live")
    s.add_argument("--ignore-time", action="store_true", help="skip the trading-hours check")
    s.add_argument("--now", default=None, help="ISO time with offset, for testing")
    s.add_argument("--min-quotes", type=int, default=2000)
    s.add_argument("--min-expiries", type=int, default=8)
    s.add_argument("--max-zero-bid", type=float, default=0.5)
    s.set_defaults(func=cmd_live_fetch)

    s = sub.add_parser("live-summary", help="summarise the real snapshots collected so far")
    s.add_argument("--source", default="data/live")
    s.add_argument("--out", default="reports/live")
    s.add_argument("--runs", nargs="*", default=None, help="trained models to test on real days")
    s.add_argument("--horizon", type=int, default=5)
    s.add_argument("--ticker", default="SPY")
    s.add_argument("--jobs", type=int, default=1)
    s.set_defaults(func=cmd_live_summary)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
