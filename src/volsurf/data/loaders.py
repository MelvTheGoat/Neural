"""Load historical option chains from files.

Supported formats
-----------------
standard   our own schema (see `volsurf.data.schema`), CSV or Parquet
optionsdx  end-of-day files from optionsdx.com (one row per strike with call
           and put side by side, column names in square brackets)
cboe       Cboe DataShop "Option EOD Summary" files (bid_1545 / ask_1545 ...)

`load_chain` accepts a file, a folder, or a glob pattern and stacks everything.
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

from volsurf.data.schema import validate_chain


def _read_any(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith((".txt", ".txt.gz")):
        return pd.read_csv(path, sep=None, engine="python", skipinitialspace=True)
    return pd.read_csv(path, skipinitialspace=True)


def _expand(source: str | Path) -> list[Path]:
    p = Path(source)
    if p.is_dir():
        files = sorted(
            f
            for f in p.rglob("*")
            if f.is_file() and f.name.lower().endswith((".csv", ".csv.gz", ".txt", ".parquet"))
        )
    elif p.exists():
        files = [p]
    else:
        files = sorted(Path(f) for f in glob.glob(str(source)))
    if not files:
        raise FileNotFoundError(f"no data files found at {source}")
    return files


def from_optionsdx(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=lambda c: c.strip().strip("[]").strip().upper())
    base = {
        "date": pd.to_datetime(df["QUOTE_DATE"].astype(str).str.strip()),
        "expiry": pd.to_datetime(df["EXPIRE_DATE"].astype(str).str.strip()),
        "strike": df["STRIKE"],
        "underlying_price": df["UNDERLYING_LAST"],
    }
    calls = pd.DataFrame(
        {
            **base,
            "option_type": "C",
            "bid": df["C_BID"],
            "ask": df["C_ASK"],
            "volume": df.get("C_VOLUME"),
        }
    )
    puts = pd.DataFrame(
        {
            **base,
            "option_type": "P",
            "bid": df["P_BID"],
            "ask": df["P_ASK"],
            "volume": df.get("P_VOLUME"),
        }
    )
    return pd.concat([calls, puts], ignore_index=True)


def from_cboe(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=str.lower)
    spot_col = next(
        c
        for c in ("active_underlying_price_1545", "underlying_bid_1545", "underlying_close")
        if c in df.columns
    )
    spot = df[spot_col]
    if spot_col == "underlying_bid_1545" and "underlying_ask_1545" in df.columns:
        spot = 0.5 * (df["underlying_bid_1545"] + df["underlying_ask_1545"])
    return pd.DataFrame(
        {
            "date": df["quote_date"],
            "expiry": df["expiration"],
            "strike": df["strike"],
            "option_type": df["option_type"],
            "bid": df.get("bid_1545", df.get("bid_eod")),
            "ask": df.get("ask_1545", df.get("ask_eod")),
            "volume": df.get("trade_volume"),
            "open_interest": df.get("open_interest"),
            "underlying_price": spot,
        }
    )


def detect_format(df: pd.DataFrame) -> str:
    cols = {c.strip().strip("[]").strip().upper() for c in df.columns}
    if {"QUOTE_DATE", "EXPIRE_DATE", "C_BID", "P_BID"} <= cols:
        return "optionsdx"
    if {"QUOTE_DATE", "EXPIRATION", "OPTION_TYPE"} <= cols:
        return "cboe"
    if {"DATE", "EXPIRY", "STRIKE", "OPTION_TYPE"} <= cols:
        return "standard"
    raise ValueError(f"unknown option chain format with columns {sorted(cols)[:12]}...")


CONVERTERS = {"optionsdx": from_optionsdx, "cboe": from_cboe, "standard": lambda d: d}


def load_chain(source: str | Path, fmt: str = "auto") -> pd.DataFrame:
    frames = []
    for path in _expand(source):
        raw = _read_any(path)
        kind = detect_format(raw) if fmt == "auto" else fmt
        frames.append(CONVERTERS[kind](raw))
    return validate_chain(pd.concat(frames, ignore_index=True))
