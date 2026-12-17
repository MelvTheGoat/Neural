"""Collect reports/h*/metrics.csv into one markdown table across horizons.

python scripts/summarize.py reports
"""

import sys
from pathlib import Path

import pandas as pd


def main(root="reports"):
    root = Path(root)
    frames = []
    for f in sorted(root.glob("h*/metrics.csv"), key=lambda p: int(p.parent.name[1:])):
        df = pd.read_csv(f, index_col=0)
        df["horizon"] = int(f.parent.name[1:])
        frames.append(df)
    if not frames:
        raise SystemExit(f"no reports found under {root}/h*/")
    all_ = pd.concat(frames)

    lines = [
        "| horizon | model | RMSE (vol pts) | R² vs persistence | DM p-value | hit rate |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for (h, model), row in all_.reset_index().set_index(["horizon", "model"]).iterrows():
        dm = "–" if pd.isna(row["dm_p"]) else f"{row['dm_p']:.3g}"
        hit = "–" if pd.isna(row["dir_acc_atm"]) else f"{100 * row['dir_acc_atm']:.1f}%"
        lines.append(
            f"| {h}d | {model} | {row['rmse']:.3f} | {row['oos_r2']:+.3f} | {dm} | {hit} |"
        )
    text = "\n".join(lines) + "\n"
    (root / "summary.md").write_text(text)
    (root / "README.md").write_text(
        "# Backtest reports\n\n"
        "Everything in `h1/`, `h5/`, `h21/` and `summary.md` comes from the built-in market "
        "simulator. Dates in these files are the simulator's own calendar, not real market "
        "history. Real SPY data is collected separately in `live/`.\n"
    )
    print(text)

    from volsurf.viz.plots import plot_r2_summary

    plot_r2_summary(all_.reset_index(), root / "summary.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
