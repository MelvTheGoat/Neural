from datetime import datetime, timezone

import pandas as pd
import pytest

from volsurf.cli import main
from volsurf.data.simulator import MarketConfig, simulate_chain
from volsurf.data.yahoo import save_snapshot
from volsurf.live import SnapshotRules, check_snapshot, live_summary, should_fetch, snapshot_path


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


# ------------------------------------------------------------ the guard


def test_guard_fetches_inside_the_window_in_winter_and_summer(tmp_path):
    # 20:30 UTC = 15:30 New York in winter (EST)
    assert should_fetch(utc(2026, 12, 17, 20, 30), tmp_path)[0]
    # 19:30 UTC = 15:30 New York in summer (EDT)
    assert should_fetch(utc(2026, 7, 15, 19, 30), tmp_path)[0]


def test_guard_skips_the_other_scheduled_run(tmp_path):
    # winter 19:30 UTC = 14:30 New York, summer 20:30 UTC = 16:30 New York
    assert not should_fetch(utc(2026, 12, 17, 19, 30), tmp_path)[0]
    assert not should_fetch(utc(2026, 7, 15, 20, 30), tmp_path)[0]


def test_guard_skips_weekends(tmp_path):
    go, reason = should_fetch(utc(2026, 12, 19, 20, 30), tmp_path)  # a Saturday
    assert not go
    assert "Saturday" in reason


def test_guard_skips_when_todays_snapshot_exists(tmp_path):
    snapshot_path(tmp_path, "SPY", "2026-12-17").write_text("x")
    go, reason = should_fetch(utc(2026, 12, 17, 20, 30), tmp_path)
    assert not go
    assert "already exists" in reason
    # even a manual run with the time check off does not fetch twice
    assert not should_fetch(utc(2026, 12, 17, 20, 30), tmp_path, ignore_time=True)[0]


def test_guard_manual_run_can_skip_the_time_check(tmp_path):
    assert should_fetch(utc(2026, 12, 19, 3, 0), tmp_path, ignore_time=True)[0]


def test_guard_needs_a_timezone(tmp_path):
    with pytest.raises(ValueError):
        should_fetch(datetime(2026, 12, 17, 20, 30), tmp_path)


def test_live_fetch_command_skips_without_network(tmp_path, capsys):
    # outside the window the command must return before touching Yahoo
    main(["live-fetch", "--out", str(tmp_path), "--now", "2026-12-19T20:30:00+00:00"])
    assert "market is closed" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


# --------------------------------------------------- the snapshot check


def _chain(n_exp=10, per_exp=300, bid=1.0, date="2026-12-17"):
    rows = []
    for e in range(n_exp):
        expiry = pd.Timestamp(date) + pd.Timedelta(days=7 * (e + 1))
        for i in range(per_exp):
            rows.append(
                {"date": pd.Timestamp(date), "expiry": expiry, "strike": 400 + i, "bid": bid}
            )
    return pd.DataFrame(rows)


def test_snapshot_check_passes_a_normal_chain():
    assert check_snapshot(_chain(), "2026-12-17") == []


def test_snapshot_check_rejects_an_empty_or_thin_chain():
    assert check_snapshot(_chain(n_exp=0))
    problems = check_snapshot(_chain(n_exp=3, per_exp=100))
    assert any("quotes" in p for p in problems)
    assert any("expiries" in p for p in problems)


def test_snapshot_check_rejects_mostly_zero_bids():
    problems = check_snapshot(_chain(bid=0.0))
    assert any("no bid" in p for p in problems)


def test_snapshot_check_rejects_the_wrong_date():
    problems = check_snapshot(_chain(date="2026-12-16"), "2026-12-17")
    assert any("2026-12-16" in p for p in problems)


def test_snapshot_rules_are_adjustable():
    rules = SnapshotRules(min_quotes=100, min_expiries=2)
    assert check_snapshot(_chain(n_exp=3, per_exp=100), rules=rules) == []


# ---------------------------------------------------------- the summary


def test_live_summary_from_saved_snapshots(tmp_path):
    chain, _ = simulate_chain(MarketConfig(n_days=6, seed=3))
    src = tmp_path / "live"
    for _, day in chain.groupby("date"):
        save_snapshot(day, src, "SPY")
    text = live_summary(src, tmp_path / "out")

    assert "| Days with a usable surface | 6 |" in text
    assert "19 more trading days needed" in text
    assert "n/a" not in text.split("## Market")[1].split("## Forecast")[0]  # 6 days: changes exist
    for name in ("summary.md", "surface_latest.png", "atm_history.png", "daily_numbers.csv"):
        assert (tmp_path / "out" / name).exists()


def test_live_summary_with_no_snapshots(tmp_path):
    text = live_summary(tmp_path / "empty", tmp_path / "out")
    assert "No snapshots collected yet" in text
