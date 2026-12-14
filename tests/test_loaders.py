import pandas as pd

from volsurf.data.loaders import detect_format, load_chain


def test_optionsdx_round_trip(tmp_path):
    raw = pd.DataFrame(
        {
            "[QUOTE_DATE]": [" 2023-01-03", " 2023-01-03"],
            " [UNDERLYING_LAST]": [3824.1, 3824.1],
            " [EXPIRE_DATE]": [" 2023-02-17", " 2023-02-17"],
            " [C_BID]": [120.5, 80.0],
            " [C_ASK]": [121.5, 81.0],
            " [C_VOLUME]": [10, 20],
            " [STRIKE]": [3800, 3850],
            " [P_BID]": [95.0, 120.0],
            " [P_ASK]": [96.0, 121.0],
            " [P_VOLUME]": [5, 6],
        }
    )
    path = tmp_path / "spx_eod_202301.txt"
    raw.to_csv(path, index=False)
    assert detect_format(raw) == "optionsdx"
    chain = load_chain(path)
    assert len(chain) == 4
    assert set(chain["option_type"]) == {"C", "P"}
    assert chain["underlying_price"].iloc[0] == 3824.1


def test_cboe_format(tmp_path):
    raw = pd.DataFrame(
        {
            "underlying_symbol": ["^SPX"] * 2,
            "quote_date": ["2023-01-03"] * 2,
            "root": ["SPX"] * 2,
            "expiration": ["2023-02-17"] * 2,
            "strike": [3800, 3800],
            "option_type": ["C", "P"],
            "trade_volume": [10, 12],
            "bid_1545": [120.0, 95.0],
            "ask_1545": [121.0, 96.0],
            "underlying_bid_1545": [3823.0, 3823.0],
            "underlying_ask_1545": [3825.0, 3825.0],
            "open_interest": [1000, 2000],
        }
    )
    path = tmp_path / "cboe.csv"
    raw.to_csv(path, index=False)
    chain = load_chain(path)
    assert len(chain) == 2
    assert chain["underlying_price"].iloc[0] == 3824.0


def test_folder_of_standard_files(tmp_path):
    from volsurf.data.simulator import MarketConfig, simulate_chain

    chain, _ = simulate_chain(MarketConfig(n_days=3))
    for day, part in chain.groupby("date"):
        part.to_csv(tmp_path / f"X_{day:%Y-%m-%d}.csv.gz", index=False)
    loaded = load_chain(tmp_path)
    assert len(loaded) == len(chain)
    assert loaded["date"].nunique() == 3
