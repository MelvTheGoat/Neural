"""Live option chain snapshots from Yahoo Finance (via yfinance).

Yahoo only gives the chain as it is right now, not history. To build your own
history, run `volsurf fetch` once a day (for example with cron) and the
snapshots will be appended to a folder of daily files.

    # every weekday 15 minutes before the US close
    45 15 * * 1-5  volsurf fetch --ticker SPY --out data/live
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from volsurf.data.schema import validate_chain


def fetch_chain(ticker: str, max_expiries: int | None = None, pause: float = 0.3) -> pd.DataFrame:
    """Download every listed expiry for `ticker` and return it in the standard schema."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("install the live extra: pip install 'volsurf[live]'") from exc

    tk = yf.Ticker(ticker)
    expiries = list(tk.options)
    if not expiries:
        raise RuntimeError(f"Yahoo returned no expiries for {ticker} (rate limit or bad ticker)")
    if max_expiries:
        expiries = expiries[:max_expiries]

    hist = tk.history(period="5d")
    if hist.empty:
        raise RuntimeError(f"could not get a spot price for {ticker}")
    spot = float(hist["Close"].iloc[-1])
    today = pd.Timestamp(hist.index[-1]).tz_localize(None).normalize()

    frames = []
    for exp in expiries:
        chain = tk.option_chain(exp)
        for opt_type, table in (("C", chain.calls), ("P", chain.puts)):
            if table.empty:
                continue
            frames.append(
                pd.DataFrame(
                    {
                        "date": today,
                        "expiry": pd.Timestamp(exp),
                        "strike": table["strike"].to_numpy(),
                        "option_type": opt_type,
                        "bid": table["bid"].to_numpy(),
                        "ask": table["ask"].to_numpy(),
                        "volume": table.get("volume"),
                        "open_interest": table.get("openInterest"),
                        "underlying_price": spot,
                    }
                )
            )
        time.sleep(pause)

    return validate_chain(pd.concat(frames, ignore_index=True))


def save_snapshot(chain: pd.DataFrame, out_dir: str | Path, ticker: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    day = pd.Timestamp(chain["date"].iloc[0]).strftime("%Y-%m-%d")
    path = out_dir / f"{ticker.upper()}_{day}.csv.gz"
    chain.to_csv(path, index=False)
    return path
