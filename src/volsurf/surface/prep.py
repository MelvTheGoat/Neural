"""From raw quotes to clean implied vols.

For each quote date and expiry we:

1. Filter bad quotes: no bid, crossed or very wide markets, almost-expired
   options.
2. Back out the forward F and discount factor D from put-call parity. For a
   pair of call and put at the same strike, C - P = D * (F - K). That is a
   straight line in K, so a least squares fit over near-the-money strikes
   gives slope -D and intercept D * F. This way we do not need to know the
   rate or the dividend yield.
3. Keep out-of-the-money options only (puts below F, calls above). They are
   the liquid side and their prices are pure time value.
   One expiry alone gives a noisy D, so we then fit one smooth curve
   -ln D(tau) = r1 * tau + r2 * tau^2 across all expiries of the day and
   re-derive each forward from it: F = median(K + (C - P) / D) near the money.
4. Invert mid, bid and ask prices to implied vols with Black-76.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volsurf.pricing import implied_vol_black76


@dataclass
class PrepConfig:
    min_days: int = 5
    max_days: int = 1100
    max_rel_spread: float = 0.6  # (ask - bid) / mid
    min_bid: float = 0.0  # strictly above this
    min_quotes: int = 6  # per expiry, after filtering
    parity_strikes: int = 20  # strikes closest to ATM used for the parity fit


def filter_quotes(chain: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    df = chain.copy()
    df["days"] = (df["expiry"] - df["date"]).dt.days
    df["tau"] = df["days"] / 365.0
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    rel_spread = (df["ask"] - df["bid"]) / df["mid"]
    keep = (
        (df["bid"] > cfg.min_bid)
        & (df["ask"] >= df["bid"])
        & (rel_spread <= cfg.max_rel_spread)
        & df["days"].between(cfg.min_days, cfg.max_days)
        & (df["strike"] > 0)
    )
    return df[keep]


def implied_forward(strikes, call_mid, put_mid, n_use: int = 12):
    """Fit C - P = D*F - D*K near the money. Returns (F, D) or (nan, nan)."""
    diff = call_mid - put_mid
    if len(strikes) < 2:
        return np.nan, np.nan
    order = np.argsort(np.abs(diff))[:n_use]
    K, y = strikes[order], diff[order]
    if len(K) >= 3 and np.ptp(K) > 0:
        slope, intercept = np.polyfit(K, y, 1)
        D = -slope
        if 0.5 < D <= 1.05:
            return intercept / D, D
    # Not enough strikes for a stable line: use the strike where C ~= P and D = 1.
    i = order[0]
    return strikes[i] + diff[i], 1.0


def _parity_pairs(g: pd.DataFrame):
    calls = g[g["option_type"] == "C"].set_index("strike")
    puts = g[g["option_type"] == "P"].set_index("strike")
    common = np.sort(calls.index.intersection(puts.index).to_numpy())
    return calls, puts, common


def smooth_discount(tau: np.ndarray, D: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Fit -ln D = r1*tau + r2*tau^2 by weighted least squares."""
    ok = np.isfinite(D) & (D > 0)
    if ok.sum() < 2:
        return D
    X = np.column_stack([tau[ok], tau[ok] ** 2])
    y = -np.log(D[ok])
    w = np.sqrt(weight[ok])
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    if ok.sum() < 4:
        coef = np.array([np.sum(w**2 * y * tau[ok]) / np.sum(w**2 * tau[ok] ** 2), 0.0])
    return np.exp(-(coef[0] * tau + coef[1] * tau**2))


def forward_given_discount(strikes, call_mid, put_mid, D, n_use: int = 12) -> float:
    diff = call_mid - put_mid
    order = np.argsort(np.abs(diff))[:n_use]
    return float(np.median(strikes[order] + diff[order] / D))


def prepare_slice(g: pd.DataFrame, cfg: PrepConfig, F: float, D: float) -> pd.DataFrame | None:
    calls = g[g["option_type"] == "C"].set_index("strike")
    puts = g[g["option_type"] == "P"].set_index("strike")
    if not np.isfinite(F) or F <= 0:
        return None

    otm = pd.concat([puts[puts.index < F], calls[calls.index >= F]]).reset_index()
    if len(otm) < cfg.min_quotes:
        return None

    tau = otm["tau"].to_numpy()
    K = otm["strike"].to_numpy()
    is_call = (otm["option_type"] == "C").to_numpy()
    otm["forward"] = F
    otm["discount"] = D
    otm["k"] = np.log(K / F)
    otm["iv"] = implied_vol_black76(otm["mid"].to_numpy(), F, K, tau, D, is_call)
    otm["iv_bid"] = implied_vol_black76(otm["bid"].to_numpy(), F, K, tau, D, is_call)
    otm["iv_ask"] = implied_vol_black76(otm["ask"].to_numpy(), F, K, tau, D, is_call)
    otm = otm[np.isfinite(otm["iv"])]
    if len(otm) < cfg.min_quotes:
        return None
    return otm


def prepare_day(day: pd.DataFrame, cfg: PrepConfig | None = None) -> pd.DataFrame:
    """Clean quotes for one date. Returns one row per usable OTM option."""
    cfg = cfg or PrepConfig()
    day = filter_quotes(day, cfg)
    slices = [g for _, g in day.groupby("expiry", sort=True)]

    # pass 1: raw forward and discount per expiry
    raw = []
    for g in slices:
        calls, puts, common = _parity_pairs(g)
        if len(common) < 2:
            raw.append((np.nan, np.nan, 0.0))
            continue
        c = calls.loc[common, "mid"].to_numpy()
        p = puts.loc[common, "mid"].to_numpy()
        F, D = implied_forward(common, c, p, cfg.parity_strikes)
        raw.append((F, D, float(len(common))))
    if not slices:
        return pd.DataFrame()
    tau = np.array([g["tau"].iloc[0] for g in slices])
    D_raw = np.array([r[1] for r in raw])
    n_pairs = np.array([r[2] for r in raw])

    # pass 2: smooth discount curve, then forwards consistent with it
    D_fit = smooth_discount(tau, D_raw, weight=n_pairs * tau**2)
    parts = []
    for g, D in zip(slices, D_fit, strict=True):
        calls, puts, common = _parity_pairs(g)
        if len(common) < 2:
            continue
        F = forward_given_discount(
            common,
            calls.loc[common, "mid"].to_numpy(),
            puts.loc[common, "mid"].to_numpy(),
            D,
            cfg.parity_strikes,
        )
        parts.append(prepare_slice(g, cfg, F, D))
    parts = [p for p in parts if p is not None]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    cols = [
        "date",
        "expiry",
        "days",
        "tau",
        "strike",
        "option_type",
        "forward",
        "discount",
        "k",
        "mid",
        "iv",
        "iv_bid",
        "iv_ask",
        "volume",
        "open_interest",
        "underlying_price",
    ]
    return out[cols]
