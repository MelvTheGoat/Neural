"""Matplotlib charts (PNG) and an optional interactive Plotly 3D surface (HTML)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from volsurf.surface.grid import SurfaceGrid  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)

MODEL_COLORS = {
    "persistence": "#7f7f7f",
    "pca_var": "#bcbd22",
    "mlp": "#1f77b4",
    "lstm": "#ff7f0e",
    "convlstm": "#d62728",
}


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_surface_3d(iv: np.ndarray, grid: SurfaceGrid, title: str, path):
    """3D implied vol surface: time to expiry x moneyness."""
    X, Y = np.meshgrid(grid.x, grid.tau)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    Z = 100 * iv
    surf = ax.plot_surface(
        X, Y, Z, cmap="viridis", edgecolor="k", linewidth=0.15, alpha=0.95, rstride=1, cstride=1
    )
    pad = 0.05 * (Z.max() - Z.min() + 1e-9)
    ax.set_zlim(Z.min() - pad, Z.max() + pad)
    ax.set_xlabel("moneyness  ln(K/F) / sqrt(T)")
    ax.set_ylabel("time to expiry (years)")
    ax.set_zlabel("implied vol (%)")
    ax.view_init(elev=28, azim=-60)
    fig.colorbar(surf, shrink=0.6, pad=0.1, label="implied vol (%)")
    ax.set_title(title)
    return _save(fig, path)


def plot_surface_html(iv: np.ndarray, grid: SurfaceGrid, title: str, path):
    import plotly.graph_objects as go

    fig = go.Figure(
        go.Surface(
            x=grid.x,
            y=grid.tau,
            z=100 * iv,
            colorscale="Viridis",
            colorbar={"title": "IV (%)"},
        )
    )
    fig.update_layout(
        title=title,
        scene={
            "xaxis_title": "moneyness ln(K/F)/sqrt(T)",
            "yaxis_title": "time to expiry (y)",
            "zaxis_title": "implied vol (%)",
        },
        template="plotly_dark",
        width=900,
        height=700,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path, include_plotlyjs="cdn")
    return path


def plot_smiles(iv: np.ndarray, grid: SurfaceGrid, title: str, path, quotes: pd.DataFrame = None):
    """One smile per tenor; optionally overlay the market quotes used for the fit."""
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.get_cmap("viridis")
    labels = grid.tenor_labels()
    for i in range(grid.shape[0]):
        ax.plot(grid.x, 100 * iv[i], color=cmap(i / (grid.shape[0] - 1)), label=labels[i])
    if quotes is not None and len(quotes):
        x = quotes["k"] / np.sqrt(quotes["tau"])
        ax.scatter(x, 100 * quotes["iv"], s=4, color="k", alpha=0.25, label="market quotes")
        ax.set_xlim(grid.x.min() - 0.05, grid.x.max() + 0.05)
    ax.set_xlabel("moneyness  ln(K/F) / sqrt(T)")
    ax.set_ylabel("implied vol (%)")
    ax.set_title(title)
    ax.legend(ncol=2, fontsize=8)
    return _save(fig, path)


def plot_history(dates, iv_hist: np.ndarray, grid: SurfaceGrid, path, spot=None):
    """30d ATM vol, 25-delta-ish skew and term structure slope through time."""
    atm = int(np.argmin(np.abs(grid.x)))
    down = int(np.argmin(np.abs(grid.x + 0.3)))
    r30 = int(np.argmin(np.abs(np.asarray(grid.tenors_days) - 30)))
    r1y = int(np.argmin(np.abs(np.asarray(grid.tenors_days) - 365)))
    dates = pd.to_datetime(dates)

    n_rows = 4 if spot is not None else 3
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 2.2 * n_rows), sharex=True)
    i = 0
    if spot is not None:
        axes[0].plot(dates, spot, color="k", lw=0.8)
        axes[0].set_ylabel("spot")
        i = 1
    axes[i].plot(dates, 100 * iv_hist[:, r30, atm], lw=0.8)
    axes[i].set_ylabel("30d ATM vol (%)")
    axes[i + 1].plot(dates, 100 * (iv_hist[:, r30, down] - iv_hist[:, r30, atm]), lw=0.8, c="C1")
    axes[i + 1].set_ylabel("30d skew (pts)")
    axes[i + 2].plot(dates, 100 * (iv_hist[:, r1y, atm] - iv_hist[:, r30, atm]), lw=0.8, c="C2")
    axes[i + 2].axhline(0, color="k", lw=0.5)
    axes[i + 2].set_ylabel("1y - 30d ATM (pts)")
    fig.suptitle("Volatility surface history")
    fig.tight_layout()
    return _save(fig, path)


def plot_atm_history(dates, atm_vol: np.ndarray, ticker: str, path):
    """30-day ATM vol (in vol points) over every collected day."""
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(pd.to_datetime(dates), atm_vol, marker="o", ms=3, lw=1)
    ax.set_ylabel("30d ATM vol (%)")
    ax.set_title(f"{ticker} 30-day ATM implied vol, real data")
    fig.autofmt_xdate()
    fig.tight_layout()
    return _save(fig, path)


def plot_error_heatmaps(errors: dict[str, np.ndarray], grid: SurfaceGrid, path):
    """RMSE per grid point (vol points) for each model, same colour scale."""
    names = list(errors)
    vmax = max(e.max() for e in errors.values())
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.6), squeeze=False)
    for ax, name in zip(axes[0], names, strict=True):
        im = ax.imshow(errors[name], cmap="magma", vmin=0, vmax=vmax, aspect="auto", origin="lower")
        ax.set_title(name)
        ax.set_xticks(range(len(grid.x)), [f"{x:g}" for x in grid.x], rotation=90, fontsize=7)
        ax.set_yticks(range(grid.shape[0]), grid.tenor_labels(), fontsize=7)
        ax.set_xlabel("moneyness")
        ax.grid(False)
    axes[0][0].set_ylabel("tenor")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="RMSE (vol pts)")
    return _save(fig, path)


def plot_forecast_path(dates, realised, forecasts: dict[str, np.ndarray], grid: SurfaceGrid, path):
    """Realised vs forecast 30d ATM vol on the test period."""
    atm = int(np.argmin(np.abs(grid.x)))
    r30 = int(np.argmin(np.abs(np.asarray(grid.tenors_days) - 30)))
    dates = pd.to_datetime(dates)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dates, 100 * realised[:, r30, atm], color="k", lw=1.4, label="realised")
    for name, pred in forecasts.items():
        ax.plot(
            dates,
            100 * pred[:, r30, atm],
            lw=0.9,
            alpha=0.85,
            color=MODEL_COLORS.get(name),
            label=name,
        )
    ax.set_ylabel("30d ATM implied vol (%)")
    ax.set_title("Out-of-sample forecasts (test period)")
    ax.legend(ncol=3, fontsize=8)
    return _save(fig, path)


def plot_training_curves(histories: dict[str, list[dict]], path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, hist in histories.items():
        ep = [h["epoch"] for h in hist]
        c = MODEL_COLORS.get(name)
        ax.plot(ep, [h["train_mse"] for h in hist], color=c, lw=0.8, ls="--")
        ax.plot(ep, [h["val_mse"] for h in hist], color=c, lw=1.4, label=name)
    ax.axhline(1.0, color="k", lw=0.6, ls=":", label="persistence level")
    ax.set_xlabel("epoch")
    ax.set_ylabel("normalised MSE (dashed = train)")
    ax.legend()
    return _save(fig, path)


def plot_r2_summary(table: pd.DataFrame, path):
    """Grouped bars: out-of-sample R² vs persistence per horizon and model.

    table: columns horizon, model, oos_r2 (one row per pair).
    """
    models = [m for m in ("pca_var", "mlp", "lstm", "convlstm") if m in set(table["model"])]
    horizons = sorted(table["horizon"].unique())
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for j, m in enumerate(models):
        vals = [
            100 * table[(table.horizon == h) & (table.model == m)]["oos_r2"].iloc[0]
            for h in horizons
        ]
        x = np.arange(len(horizons)) + (j - (len(models) - 1) / 2) * width
        ax.bar(x, vals, width * 0.92, color=MODEL_COLORS.get(m), label=m)
    if "oracle" in set(table["model"]):
        for i, h in enumerate(horizons):
            v = 100 * table[(table.horizon == h) & (table.model == "oracle")]["oos_r2"].iloc[0]
            ax.hlines(v, i - 0.45, i + 0.45, color="k", lw=2, ls="--")
        ax.plot([], [], color="k", lw=2, ls="--", label="oracle (ceiling)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(horizons)), [f"{h}-day" for h in horizons])
    ax.set_ylabel("R² vs persistence (%)")
    ax.set_title("Walk-forward out-of-sample R² (higher is better, 0 = 'no change')")
    ax.legend(ncol=3, fontsize=8, loc="lower left")
    return _save(fig, path)
