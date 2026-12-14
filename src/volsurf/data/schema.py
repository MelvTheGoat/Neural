"""The one table format every data source is converted into.

One row = one option quote on one day.

column            type        meaning
----------------  ----------  ---------------------------------------------
date              datetime    quote date
expiry            datetime    expiry date
strike            float       strike price
option_type       str         "C" for call, "P" for put
bid, ask          float       quoted prices
volume            float       contracts traded that day (can be NaN)
open_interest     float       open contracts (can be NaN)
underlying_price  float       spot price of the underlying at quote time
"""

from __future__ import annotations

import pandas as pd

CHAIN_COLUMNS = [
    "date",
    "expiry",
    "strike",
    "option_type",
    "bid",
    "ask",
    "volume",
    "open_interest",
    "underlying_price",
]

REQUIRED = ["date", "expiry", "strike", "option_type", "bid", "ask", "underlying_price"]


def validate_chain(df: pd.DataFrame) -> pd.DataFrame:
    """Check columns and types, and return a clean copy in the standard order."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"option chain is missing columns: {missing}")

    out = df.copy()
    for col in ("volume", "open_interest"):
        if col not in out.columns:
            out[col] = float("nan")

    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["expiry"] = pd.to_datetime(out["expiry"]).dt.normalize()
    out["option_type"] = out["option_type"].astype(str).str.upper().str[0]
    bad_type = ~out["option_type"].isin(["C", "P"])
    if bad_type.any():
        raise ValueError("option_type must be 'C' or 'P'")
    for col in ("strike", "bid", "ask", "volume", "open_interest", "underlying_price"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    out = out[out["expiry"] > out["date"]]
    return (
        out[CHAIN_COLUMNS]
        .sort_values(["date", "expiry", "option_type", "strike"])
        .reset_index(drop=True)
    )
