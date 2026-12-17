import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autocall.backtest.backtest import _merge_runs, _runs, calendar_gap_impact, irr, observation_positions, run_backtest, summarize
from autocall.backtest.history import (
    BASKET_PROCESSED_FILE,
    DECREMENT_RATE,
    HISTORY_SOURCES,
    SPLICE_TOLERANCE,
    SX5E_DIVIDEND_POINTS_FILE,
    SX5E_PROCESSED_FILE,
    SX5T_PROCESSED_FILE,
    YAHOO_DIR,
    build_sx5e_history,
    clean_basket,
    decrement_series,
    dividend_coverage,
    drop_non_trading_days,
    drop_stock_non_trading_days,
    launches_on_continuous_series,
    load_basket_history,
    load_stock_history,
    load_sx5e_gross_return_history,
    read_dividend_points,
    series_gaps,
    six_extra_holiday,
    easter_sunday,
    load_sx5e_history,
    load_sx5t_history,
    overlap_validation,
    read_processed_basket,
    read_processed_history,
    read_stoxx_file,
    read_yahoo_chart,
    splice_sources,
    tail_calendar_gaps,
    target_closing_days,
)
from autocall.analysis.config import BASKET
from autocall.data.store import recorded_revisions
from autocall.product import AutocallSpec
from autocall.results import METRICS  # follows AUTOCALL_RESULTS_DIR: the staged metrics in the refresh gate

ROOT = Path(__file__).resolve().parents[1]
LEGACY_BASKET_JSON = tuple(f"data/raw/yahoo/{t}.json" for t in BASKET)
SX5E_YAHOO_SYMBOL = "^STOXX50E"


def skip_if_revised_after(tickers, snapshot_last) -> None:
    """Skip when build_checks.json records a Yahoo revision of one of `tickers`, made after the frozen JSON snapshot
    (last bar `snapshot_last`) and touching a date on or before it: exact equality no longer holds.
    """
    last = pd.Timestamp(snapshot_last).date()
    found = [r for t in tickers for r in recorded_revisions(t, recorded_after=last, revised_on_or_before=last)]
    if found:
        lines = "; ".join(f"{r['ticker']} {r['kind']} recorded {r['recorded_on']} ({r['rows_revised']} rows from {r['first_revised_date']})" for r in found)
        pytest.skip(f"Yahoo revision recorded after the legacy snapshot ({last}) touches legacy dates: {lines}")
BASE = AutocallSpec()  # 5y, annual, trigger 100%, coupon barrier 80%, memory, protection 60%
COUPON = 0.08


def weekdays(start: str, end: str, drop: tuple[str, ...] = ()) -> pd.DatetimeIndex:
    idx = pd.bdate_range(start, end)
    return idx.difference(pd.DatetimeIndex(pd.to_datetime(list(drop))))


def test_steady_rise_is_called_at_year_one():
    idx = weekdays("2000-01-03", "2010-12-31")
    prices = pd.Series(100.0 * 1.0003 ** np.arange(len(idx)), index=idx)
    df = run_backtest(prices, BASE, COUPON, "2000-01-03")
    assert len(df) > 1000
    assert df["called"].all() and (df["end_obs"] == 1).all()
    assert not df["capital_loss"].any() and (df["loss_amount"] == 0).all()
    assert (df["final_perf"] > 1.0).all()
    assert df["coupons_paid"].to_numpy() == pytest.approx(COUPON)
    days = (df["end_date"] - df["launch_date"]).dt.days.to_numpy()
    assert df["irr"].to_numpy() == pytest.approx((1 + COUPON) ** (365.0 / days) - 1, abs=1e-10)
    s = summarize(df, BASE)
    assert s["coupon_independent"]["end_probability"] == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert s["coupon_independent"]["called_at_first_callable_date"] == 1.0
    assert s["coupon_independent"]["loss_launch_periods"] == []
    assert s["coupon_independent"]["expected_life_years"] == 1.0


def test_crash_without_recovery_loses_the_final_performance():
    idx = weekdays("2005-01-03", "2016-12-30")
    prices = pd.Series(np.where(idx < "2010-01-01", 100.0, 40.0), index=idx)
    df = run_backtest(prices, BASE, COUPON, "2009-01-01", "2009-12-31")
    assert len(df) == len(weekdays("2009-01-01", "2009-12-31"))
    assert not df["called"].any() and (df["end_obs"] == 5).all()
    assert df["capital_loss"].all()
    assert df["final_perf"].to_numpy() == pytest.approx(0.4)
    assert df["loss_amount"].to_numpy() == pytest.approx(df["final_perf"].rsub(1.0).to_numpy())
    assert df["loss_amount"].to_numpy() == pytest.approx(0.6)
    assert (df["coupons_paid"] == 0).all()  # 40% is below the coupon barrier at every observation
    years = (df["end_date"] - df["launch_date"]).dt.days.to_numpy() / 365.0
    assert df["irr"].to_numpy() == pytest.approx(0.4 ** (1 / years) - 1, abs=1e-10)
    assert df["life_years"].to_numpy() == pytest.approx(years)


def test_loss_periods_are_contiguous_runs_of_launch_dates():
    idx = weekdays("2005-01-03", "2016-12-30")
    prices = pd.Series(np.where(idx < "2010-01-01", 100.0, 40.0), index=idx)
    df = run_backtest(prices, BASE, COUPON, "2005-01-03")
    s = summarize(df, BASE)["coupon_independent"]
    first, last = weekdays("2009-01-01", "2009-12-31")[[0, -1]]
    assert len(s["loss_launch_periods"]) == 1
    run = s["loss_launch_periods"][0]
    assert (run["start"], run["end"]) == (first.date().isoformat(), last.date().isoformat())
    assert run["count"] == len(weekdays("2009-01-01", "2009-12-31"))
    assert s["n_capital_loss_launches"] == run["count"]
    assert s["loss_given_loss_mean"] == pytest.approx(0.6) and s["loss_given_loss_worst"] == pytest.approx(0.6)
    assert s["p_matured_capital_loss"] == pytest.approx(run["count"] / len(df))


def test_run_helpers():
    dates = pd.DatetimeIndex(pd.to_datetime([f"2020-01-{d:02d}" for d in range(1, 9)]))
    flags = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=bool)
    losses = np.array([0, 0.1, 0.3, 0, 0.2, 0, 0, 0.5])
    runs = _runs(flags, dates, losses)
    assert [(r["start"], r["end"], r["count"]) for r in runs] == [
        ("2020-01-02", "2020-01-03", 2),
        ("2020-01-05", "2020-01-05", 1),
        ("2020-01-08", "2020-01-08", 1),
    ]
    assert runs[0]["worst_loss"] == pytest.approx(0.3)
    merged = _merge_runs(runs, max_gap_days=2)  # gaps are 2 and 3 calendar days
    assert [(r["start"], r["end"], r["count"], r["n_runs"]) for r in merged] == [
        ("2020-01-02", "2020-01-05", 3, 2),
        ("2020-01-08", "2020-01-08", 1, 1),
    ]
    assert merged[0]["worst_loss"] == pytest.approx(0.3)


def test_memory_coupons_are_paid_when_the_note_is_called():
    idx = weekdays("2010-01-01", "2017-12-29")
    level = {2010: 100.0, 2011: 70.0, 2012: 105.0}
    prices = pd.Series([level.get(d.year, 105.0) for d in idx], index=idx)
    df = run_backtest(prices, BASE, COUPON, "2010-01-04", "2010-01-04")
    row = df.iloc[0]
    assert row["end_obs"] == 2 and row["called"]  # 70% at year 1: no coupon, no call; 105% at year 2: called
    assert row["coupons_paid"] == pytest.approx(2 * COUPON)  # year-1 coupon recovered through memory
    days = (row["end_date"] - row["launch_date"]).days
    assert row["irr"] == pytest.approx((1 + 2 * COUPON) ** (365.0 / days) - 1, abs=1e-10)
    no_memory = run_backtest(prices, BASE.with_(memory=False), COUPON, "2010-01-04", "2010-01-04").iloc[0]
    assert no_memory["coupons_paid"] == pytest.approx(COUPON)


def obs_dates(trading: pd.DatetimeIndex, launch: str, spec: AutocallSpec = BASE) -> list[str]:
    pos = observation_positions(trading, pd.DatetimeIndex([launch]), spec)
    return [trading[p].date().isoformat() if p < len(trading) else "after-data" for p in pos[0]]


def test_observation_is_first_trading_date_on_or_after_the_anniversary():
    holiday = "2011-04-22"  # Friday, removed from the calendar
    trading = weekdays("2010-01-01", "2017-12-29", drop=(holiday,))
    # anniversary is itself a trading day
    assert obs_dates(trading, "2010-05-12")[0] == "2011-05-12"
    # anniversary on a Saturday -> Monday
    assert obs_dates(trading, "2010-03-19")[0] == "2011-03-21"
    # anniversary on a removed holiday (Friday) -> Monday
    assert obs_dates(trading, "2010-04-22")[0] == "2011-04-25"
    # every year of the schedule follows the same rule: 2012-04-22 is a Sunday, 2013-04-22 a Monday
    assert obs_dates(trading, "2010-04-22") == ["2011-04-25", "2012-04-23", "2013-04-22", "2014-04-22", "2015-04-22"]


def test_leap_day_launch_anniversaries():
    trading = weekdays("2016-01-01", "2022-12-30")
    # 29 Feb 2016 (Monday): clipped to 28 Feb in common years, 29 Feb 2020 is a Saturday
    assert obs_dates(trading, "2016-02-29") == ["2017-02-28", "2018-02-28", "2019-02-28", "2020-03-02", "2021-03-01"]
    # a 28 Feb launch never moves to 29 Feb
    assert obs_dates(trading, "2016-02-28")[3] == "2020-02-28"


def test_semi_annual_anniversaries_are_clipped_from_the_launch_date():
    spec = AutocallSpec(maturity_years=1, obs_per_year=2)
    trading = weekdays("2010-01-01", "2012-12-31")
    # 31 Aug + 6 months = 28 Feb (not cumulative clipping), + 12 months = 31 Aug
    assert obs_dates(trading, "2010-08-31", spec) == ["2011-02-28", "2011-08-31"]
    with pytest.raises(ValueError):
        observation_positions(trading, pd.DatetimeIndex(["2010-08-31"]), AutocallSpec(obs_per_year=5))


def test_in_flight_launches_are_excluded_and_counted():
    idx = weekdays("2010-01-01", "2015-12-31")
    prices = pd.Series(100.0 * 1.0003 ** np.arange(len(idx)), index=idx)  # recent launches would all be "called" already
    df = run_backtest(prices, BASE, COUPON, "2010-01-04")
    # 2010-12-31 (Fri) matures on Thu 2015-12-31; 2011-01-03 (Mon) would mature on Sun 2016-01-03 -> 2016-01-04, beyond the data
    assert df["launch_date"].iloc[-1] == pd.Timestamp("2010-12-31")
    assert df["maturity_date"].max() <= idx[-1]
    n_window = len(weekdays("2010-01-04", "2015-12-31"))
    assert len(df) + df.attrs["n_excluded_in_flight"] == n_window == df.attrs["n_candidate_launches"]
    assert df.attrs["first_excluded_launch"] == "2011-01-03"
    s = summarize(df, BASE)["launches"]
    assert s["n_excluded_in_flight"] == df.attrs["n_excluded_in_flight"]
    assert s["last_launch"] == "2010-12-31"
    # span of data used = first launch to last scheduled maturity; the effective number of windows divides it by the maturity
    assert s["data_span_years"] == pytest.approx((pd.Timestamp("2015-12-31") - pd.Timestamp("2010-01-04")).days / 365.0)
    assert s["effective_independent_windows"] == pytest.approx(s["data_span_years"] / 5.0)


def test_launch_end_limits_the_window_and_short_history_is_an_error():
    idx = weekdays("2010-01-01", "2019-12-31")
    prices = pd.Series(100.0 * 1.0003 ** np.arange(len(idx)), index=idx)
    df = run_backtest(prices, BASE, COUPON, "2010-01-04", "2010-12-31")
    assert df["launch_date"].iloc[-1] == pd.Timestamp("2010-12-31") and df.attrs["n_excluded_in_flight"] == 0
    with pytest.raises(ValueError):
        run_backtest(prices.iloc[:500], BASE, COUPON, "2010-01-04")


def test_irr_on_known_schedules():
    assert irr([1, 2, 3], [0.08, 0.08, 1.08]) == pytest.approx(0.08, abs=1e-12)  # par bond
    assert irr([2.0], [1.21]) == pytest.approx(0.10, abs=1e-12)  # zero coupon, annual compounding
    assert irr([5.0], [0.5]) == pytest.approx(0.5 ** 0.2 - 1, abs=1e-12)
    assert irr([1.0], [1.1], price=1.1) == pytest.approx(0.0, abs=1e-12)
    assert irr([1.0, 2.0], [0.0, 0.0]) == -1.0
    # 100% back without coupon: exactly zero, never a root-finder -1e-17 counted as a negative IRR
    assert irr([1.0, 2.0, 5.0], [0.0, 0.0, 1.0]) == 0.0
    assert irr([5.0], [1.0 - 1e-9]) < 0.0 < irr([5.0], [1.0 + 1e-9])
    with pytest.raises(ValueError):
        irr([1.0], [-0.1])
    with pytest.raises(ValueError):
        irr([0.0], [1.0])
    # solves the defining equation for an irregular schedule
    t, cf = np.array([0.5, 1.7, 3.2]), np.array([0.05, 0.05, 1.05])
    r = irr(t, cf)
    assert np.sum(cf * (1 + r) ** (-t)) == pytest.approx(1.0, abs=1e-12)


def test_worst_of_uses_the_minimum_performance():
    idx = weekdays("2005-01-03", "2016-12-30")
    rng = np.random.default_rng(7)
    a = pd.Series(100 * np.exp(np.cumsum(rng.normal(2e-4, 0.01, len(idx)))), index=idx)
    b = pd.Series(100 * np.exp(np.cumsum(rng.normal(-1e-4, 0.01, len(idx)))), index=idx)
    both = pd.DataFrame({"A": a, "B": b})
    df = run_backtest(both, BASE, COUPON, "2005-01-03")
    only_a = run_backtest(a, BASE, COUPON, "2005-01-03")
    assert len(df) == len(only_a)
    ratio_a = a.loc[pd.DatetimeIndex(df["end_date"])].to_numpy() / a.loc[pd.DatetimeIndex(df["launch_date"])].to_numpy()
    ratio_b = b.loc[pd.DatetimeIndex(df["end_date"])].to_numpy() / b.loc[pd.DatetimeIndex(df["launch_date"])].to_numpy()
    assert df["final_perf"].to_numpy() == pytest.approx(np.minimum(ratio_a, ratio_b))
    # worst-of performance <= performance of A at every date: it is called no earlier and loses whenever A loses
    assert (df["end_obs"].to_numpy() >= only_a["end_obs"].to_numpy()).all()
    assert (df["capital_loss"].to_numpy() >= only_a["capital_loss"].to_numpy()).all()
    assert df["capital_loss"].sum() > only_a["capital_loss"].sum()


def test_worst_of_equals_single_asset_when_one_asset_dominates_downward():
    idx = weekdays("2005-01-03", "2016-12-30")
    low = pd.Series(np.where(idx < "2010-01-01", 100.0, 40.0), index=idx)
    high = pd.Series(100.0 * 1.0003 ** np.arange(len(idx)), index=idx)
    mixed = run_backtest(pd.DataFrame({"low": low, "high": high}), BASE, COUPON, "2009-01-01", "2009-12-31")
    single = run_backtest(low, BASE, COUPON, "2009-01-01", "2009-12-31")
    for col in ("end_obs", "final_perf", "loss_amount", "coupons_paid", "irr"):
        assert mixed[col].to_numpy() == pytest.approx(single[col].to_numpy())


def test_worst_of_uses_common_dates_only():
    idx = weekdays("2010-01-01", "2017-12-29")
    a = pd.Series(100.0, index=idx)
    b = pd.Series(100.0, index=idx.delete(100))  # one date missing in B
    df = run_backtest(pd.DataFrame({"A": a, "B": b}), BASE, COUPON, "2010-01-04")
    assert idx[100] not in set(df["launch_date"]) | set(df["end_date"])


def yahoo_json(path, tz, stamps, closes):
    path.write_text(
        json.dumps({"chart": {"result": [{"meta": {"exchangeTimezoneName": tz}, "timestamp": stamps, "indicators": {"quote": [{"close": closes}]}}]}})
    )


def test_easter_and_target_closing_days():
    assert easter_sunday(2016).isoformat() == "2016-03-27"
    assert easter_sunday(2000).isoformat() == "2000-04-23"
    assert easter_sunday(2011).isoformat() == "2011-04-24"
    assert easter_sunday(2024).isoformat() == "2024-03-31"
    closing = {d.date().isoformat() for d in target_closing_days([2016])}
    assert closing == {"2016-01-01", "2016-03-25", "2016-03-28", "2016-05-01", "2016-12-25", "2016-12-26"}


def test_read_stoxx_file_handles_header_and_row_format_change(tmp_path):
    path = tmp_path / "f.txt"
    path.write_text(
        "Price Indices - EURO Currency\n"
        "Date    ;Blue-Chip;Blue-Chip;Broad\n"
        "        ;  SX5P   ;  SX5E   ;SXXP\n"
        "31.12.2001;3554.32;  3651.51;   287.69\n"
        "02.01.2002;3627.81;  3755.56;   293.69;\n"
        "03.01.2002;3699.09;  3833.09;   299.09;\n"
    )
    s = read_stoxx_file(path)
    assert s.index.tolist() == pd.to_datetime(["2001-12-31", "2002-01-02", "2002-01-03"]).tolist()
    assert s.tolist() == [3651.51, 3755.56, 3833.09]
    with pytest.raises(ValueError):
        read_stoxx_file(path, column="NOPE")


def test_non_trading_day_rule():
    raw = pd.Series(
        {
            "2015-04-30": 3600.0,
            "2015-05-01": 3615.0,  # 1 May: dropped whatever the value
            "2015-05-04": 3620.0,
            "2015-05-05": 3620.0,  # stale repeat: dropped
            "2015-05-06": 3630.0,
            "2016-03-24": 2986.73,
            "2016-03-25": 0.0,  # Good Friday placeholder
            "2016-03-28": 0.0,  # Easter Monday placeholder
            "2016-03-29": 3004.87,
            "2016-03-30": 0.0,  # zero outside any closing day: non-positive placeholder
            "2016-12-24": 3100.0,  # Saturday
            "2016-12-30": 3101.0,
        }
    )
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.index))
    clean, counts = drop_non_trading_days(raw)
    assert [d.date().isoformat() for d in clean.index] == [
        "2015-04-30", "2015-05-04", "2015-05-06", "2016-03-24", "2016-03-29", "2016-12-30",
    ]
    assert counts["dropped_weekend"] == 1 and counts["dropped_target_closing_day"] == 3 and counts["dropped_stale_repeat"] == 1
    assert counts["dropped_non_positive"] == 1
    assert counts["rows_in_file"] == 12 and counts["rows_kept"] == 6


def test_yahoo_dates_are_local_trading_dates_and_null_closes_are_skipped(tmp_path):
    path = tmp_path / "y.json"
    stamps = [
        1578236400,  # 2020-01-05 15:00 UTC = Monday 2020-01-06 00:00 in Tokyo (UTC date is the Sunday)
        1578322800,  # 2020-01-06 15:00 UTC = 2020-01-07 00:00 Tokyo
        1578409200,  # 2020-01-07 15:00 UTC = 2020-01-08 00:00 Tokyo
    ]
    yahoo_json(path, "Asia/Tokyo", stamps, [100.123456, None, 102.0])
    s = read_yahoo_chart(path)
    assert [d.date().isoformat() for d in s.index] == ["2020-01-06", "2020-01-08"]
    assert s.tolist() == pytest.approx([100.123456, 102.0])
    assert read_yahoo_chart(path, decimals=2).iloc[0] == 100.12


def session_stamp(day: str, tz: str) -> int:
    """UTC timestamp of the 09:00 local session open on `day`."""
    return int(pd.Timestamp(f"{day} 09:00", tz=tz).timestamp())


def test_yahoo_summer_and_winter_sessions_map_to_the_same_local_date(tmp_path):
    path = tmp_path / "y.json"
    winter, summer = session_stamp("2019-01-02", "Europe/Paris"), session_stamp("2019-07-01", "Europe/Paris")
    assert (winter % 86400) // 3600 == 8 and (summer % 86400) // 3600 == 7  # 08:00 and 07:00 UTC
    yahoo_json(path, "Europe/Paris", [winter, summer], [10.0, 11.0])
    s = read_yahoo_chart(path)
    assert [d.date().isoformat() for d in s.index] == ["2019-01-02", "2019-07-01"]


def test_splice_takes_the_official_file_then_yahoo_and_reports_the_overlap(tmp_path):
    stoxx = tmp_path / "s.txt"
    stoxx.write_text(
        "Price Indices - EURO Currency\n"
        "Date    ;Blue-Chip;Blue-Chip\n"
        "        ;  SX5P   ;  SX5E   \n"
        "28.09.2016;1.0;3000.00;\n"
        "29.09.2016;1.0;3010.00;\n"
        "30.09.2016;1.0;3002.24;\n"
        "03.10.2016;1.0;2998.50;\n"
        "04.10.2016;1.0;3029.50;\n"
    )
    days = ["2016-09-28", "2016-09-29", "2016-09-30", "2016-10-03", "2016-10-04", "2016-10-05", "2016-10-06"]
    closes = [3000.0, 3010.0, 3004.50, 2998.50, 3029.50, 3040.123456, 3050.0]  # 30 Sep: Yahoo 0.075% above the file
    yahoo = tmp_path / "y.json"
    yahoo_json(yahoo, "Europe/Zurich", [session_stamp(d, "Europe/Zurich") for d in days], closes)
    series, val = build_sx5e_history(stoxx, yahoo)
    assert [d.date().isoformat() for d in series.index] == days
    assert series["2016-09-30"] == 3002.24  # official file wins on the overlap
    assert series["2016-10-05"] == 3040.12  # Yahoo after the last file date, rounded to two decimals
    assert val["n_common_days"] == 5
    assert val["max_relative_difference"] == pytest.approx(abs(3002.24 / 3004.50 - 1))
    assert val["date_of_max_relative_difference"] == "2016-09-30"
    assert val["n_days_above_tolerance"] == 1 and val["dates_above_tolerance"] == ["2016-09-30"]
    assert val["n_yahoo_only_days_in_overlap"] == 0 and val["n_stoxx_only_days_in_overlap"] == 0
    assert val["join_return_last_stoxx_to_first_yahoo"] == pytest.approx(3040.12 / 3029.50 - 1)


def _series(values: dict[str, float]) -> pd.Series:
    s = pd.Series(values, dtype=float)
    s.index = pd.DatetimeIndex(pd.to_datetime(s.index), name="date")
    return s


def test_splice_sources_orders_by_authority_and_never_interleaves():
    official = _series({"2016-09-28": 3000.0, "2016-09-29": 3010.0, "2016-10-04": 3029.5})
    yahoo = _series({"2016-09-30": 3004.5, "2016-10-03": 2998.5, "2016-10-05": 3040.12, "2016-10-06": 3050.0})
    topup = _series({"2016-10-05": 3040.0, "2016-10-06": 3051.0, "2016-10-07": 3060.0})
    out = splice_sources([("stoxx_file", official), ("yahoo", yahoo), ("stoxx_3m", topup)])
    assert out.index.name == "date" and list(out.columns) == ["close", "source"]
    assert [d.date().isoformat() for d in out.index] == ["2016-09-28", "2016-09-29", "2016-10-04", "2016-10-05", "2016-10-06", "2016-10-07"]
    assert out["source"].tolist() == ["stoxx_file", "stoxx_file", "stoxx_file", "yahoo", "yahoo", "stoxx_3m"]
    assert out["close"].tolist() == [3000.0, 3010.0, 3029.5, 3040.12, 3050.0, 3060.0]  # 30 Sep / 3 Oct of Yahoo are inside the official span: dropped
    assert splice_sources([("yahoo", yahoo), ("stoxx_3m", topup)])["source"].tolist() == ["yahoo"] * 4 + ["stoxx_3m"]
    assert splice_sources([("a", official), ("b", official.iloc[:1])])["source"].tolist() == ["a"] * 3  # nothing new: no rows
    with pytest.raises(ValueError):
        splice_sources([])


def test_overlap_validation_is_generic_in_the_source_names():
    yahoo = _series({"2026-07-24": 6280.94, "2026-07-27": 6300.0, "2026-07-28": 6310.0, "2026-07-29": 6320.0})
    topup = _series({"2026-07-27": 6300.0, "2026-07-28": 6316.2, "2026-07-30": 6330.0})  # 28 Jul: 0.098% apart; 29 Jul missing; 30 Jul after Yahoo
    val = overlap_validation(yahoo, topup, "yahoo", "stoxx_3m")
    assert val["yahoo_first_date"] == "2026-07-24" and val["stoxx_3m_last_date"] == "2026-07-30"
    assert val["overlap_first_date"] == "2026-07-27" and val["overlap_last_date"] == "2026-07-28" and val["n_common_days"] == 2
    assert val["max_relative_difference"] == pytest.approx(abs(6310.0 / 6316.2 - 1))
    assert val["date_of_max_relative_difference"] == "2026-07-28" and val["dates_above_tolerance"] == ["2026-07-28"]
    assert val["n_yahoo_only_days_in_overlap"] == 1 and val["n_stoxx_3m_only_days_in_overlap"] == 0  # 29 Jul is Yahoo-only within the overlap window
    assert val["join_return_last_yahoo_to_first_stoxx_3m"] == pytest.approx(6330.0 / 6320.0 - 1)
    assert val["yahoo_only_days_in_overlap_by_holiday"] == {"other": 1}
    gaps = tail_calendar_gaps(_series({"2016-12-23": 1.0, "2016-12-27": 2.0, "2016-12-29": 3.0}))
    assert [d.date().isoformat() for d in gaps] == ["2016-12-28"]  # 26 Dec is a TARGET closing day, not a gap


def _write_history_csv(path, rows: list[tuple[str, float, str]]) -> None:
    path.write_text("date,close,source\n" + "".join(f"{d},{c},{s}\n" for d, c, s in rows))


GOOD_ROWS = [("2016-09-28", 3000.0, "stoxx_file"), ("2016-09-29", 3010.0, "stoxx_file"), ("2016-09-30", 3002.24, "stoxx_file"), ("2016-10-03", 2998.5, "yahoo"), ("2016-10-04", 3029.5, "yahoo"), ("2016-10-05", 3040.12, "stoxx_3m")]


def test_load_sx5e_history_reads_the_processed_csv(tmp_path):
    csv = tmp_path / "sx5e_history.csv"
    _write_history_csv(csv, GOOD_ROWS)
    s = load_sx5e_history(csv)
    assert s.name == "SX5E" and s.index.name == "date" and s.index.is_monotonic_increasing
    assert [d.date().isoformat() for d in s.index] == [r[0] for r in GOOD_ROWS]
    assert s.tolist() == [r[1] for r in GOOD_ROWS] and s.dtype == float
    assert s.attrs["history_source"] == "processed" and s.attrs["history_file"] == str(csv)
    assert s.attrs["source_counts"] == {"stoxx_3m": 1, "stoxx_file": 3, "yahoo": 2}
    frame = read_processed_history(csv)
    assert list(frame.columns) == ["close", "source"] and frame["source"].tolist()[-1] == "stoxx_3m"
    # SX5T: any non-empty label, gaps allowed, no raw fallback
    t = tmp_path / "sx5t_history.csv"
    _write_history_csv(t, [("2016-09-28", 6000.0, "yahoo_sx5t"), ("2016-10-05", 6100.0, "stoxx_3m")])
    assert load_sx5t_history(t).name == "SX5T" and load_sx5t_history(t).tolist() == [6000.0, 6100.0]
    with pytest.raises(FileNotFoundError, match="autocall.data"):
        load_sx5t_history(tmp_path / "absent.csv")
    assert set(HISTORY_SOURCES) == {"stoxx_file", "stoxx_3m", "yahoo"} and SX5E_PROCESSED_FILE.name == "sx5e_history.csv"


@pytest.mark.parametrize(
    "rows, message",
    [
        ([("2016-09-29", 3010.0, "yahoo"), ("2016-09-28", 3000.0, "yahoo")], "not sorted"),
        ([("2016-09-28", 3000.0, "yahoo"), ("2016-09-28", 3000.0, "yahoo")], "duplicated"),
        ([("2016-09-28", 3000.0, "yahoo"), ("2016-10-01", 3000.0, "yahoo")], "weekends"),
        ([("2016-12-23", 3000.0, "yahoo"), ("2016-12-26", 3000.0, "yahoo")], "TARGET closing days"),
        ([("2016-09-28", 0.0, "yahoo")], "non-positive"),
        ([("2016-09-28", "", "yahoo")], "non-positive"),
        ([("2016-09-28", 3000.0, "bloomberg")], "unknown source"),
        ([("28.09.2016", 3000.0, "yahoo")], "ISO"),
        ([], "no data rows"),
    ],
)
def test_processed_csv_contract_violations_raise(tmp_path, rows, message):
    csv = tmp_path / "sx5e_history.csv"
    _write_history_csv(csv, rows)
    with pytest.raises(ValueError, match=message):
        load_sx5e_history(csv)


def test_processed_csv_with_a_wrong_header_raises(tmp_path):
    csv = tmp_path / "sx5e_history.csv"
    csv.write_text("Date,Close\n2016-09-28,3000.0\n")
    with pytest.raises(ValueError, match="missing column"):
        read_processed_history(csv)


def test_load_sx5e_history_falls_back_to_the_raw_files_when_the_csv_is_absent(tmp_path):
    stoxx = tmp_path / "s.txt"
    stoxx.write_text("Price Indices - EURO Currency\nDate    ;Blue-Chip;Blue-Chip\n        ;  SX5P   ;  SX5E   \n03.10.2016;1.0;2998.50;\n04.10.2016;1.0;3029.50;\n")
    yahoo = tmp_path / "y.json"
    days = ["2016-10-04", "2016-10-05", "2016-10-06"]
    yahoo_json(yahoo, "Europe/Zurich", [session_stamp(d, "Europe/Zurich") for d in days], [3029.5, 3040.123456, 3050.0])
    s = load_sx5e_history(tmp_path / "absent.csv", stoxx, yahoo)
    assert s.attrs["history_source"] == "raw" and s.name == "SX5E"
    assert [d.date().isoformat() for d in s.index] == ["2016-10-03", "2016-10-04", "2016-10-05", "2016-10-06"]
    assert s.tolist() == [2998.5, 3029.5, 3040.12, 3050.0]
    built, val = build_sx5e_history(stoxx, yahoo)
    assert built.equals(s) and val["n_days_spliced"] == 4 and val["n_yahoo_tail_days"] == 2
    assert {"stoxx_calendar_cleaning", "yahoo_exchange", "join_return_last_stoxx_to_first_yahoo", "stoxx_only_days_in_overlap_by_holiday"} <= set(val)


@pytest.mark.raw_data("data/raw/stoxx/hbrbcpe.txt", "data/raw/yahoo/STOXX50E.json")
@pytest.mark.skipif(not SX5E_PROCESSED_FILE.exists(), reason=f"{SX5E_PROCESSED_FILE.name} absent: run `uv run python scripts/fetch_data.py build --series sx5e`")
def test_processed_sx5e_history_reproduces_the_raw_splice():
    """The processed CSV and the raw splice agree on every common day within SPLICE_TOLERANCE.

    Skipped once a later Yahoo revision of ^STOXX50E touching those dates is recorded.
    """
    processed = load_sx5e_history()
    raw = build_sx5e_history()[0]
    skip_if_revised_after([SX5E_YAHOO_SYMBOL], raw.index[-1])
    assert processed.attrs["history_source"] == "processed"
    assert raw.index.isin(processed.index).all()  # the processed file never lacks a raw day
    rel = (processed.reindex(raw.index).to_numpy() / raw.to_numpy() - 1.0)
    assert np.abs(rel).max() <= SPLICE_TOLERANCE, raw.index[np.abs(rel) > SPLICE_TOLERANCE]
    assert processed.index[-1] >= raw.index[-1]


@pytest.mark.raw_data("data/raw/stoxx/hbrbcpe.txt", "data/raw/yahoo/STOXX50E.json")
def test_real_sx5e_history_is_a_clean_daily_series():
    s = build_sx5e_history()[0]
    assert s.index.is_monotonic_increasing and not s.index.has_duplicates
    assert (s > 0).all() and not s.isna().any()
    assert pd.Timestamp("2000-01-03") in s.index
    assert not s.index.isin(target_closing_days(range(s.index.year.min(), s.index.year.max() + 1))).any()
    assert (s.index.day_of_week < 5).all()
    assert s["2016-10-04"] == 3029.50  # last official value; Yahoo takes over the day after
    assert s.index[s.index > "2016-10-04"][0] == pd.Timestamp("2016-10-05")


def test_matured_between_barriers_is_full_redemption_and_irr_uses_actual_dates():
    idx = weekdays("2010-01-01", "2016-12-30")
    level = {2010: 100.0, 2011: 85.0, 2012: 90.0, 2013: 70.0, 2014: 75.0, 2015: 65.0, 2016: 65.0}
    prices = pd.Series([level[d.year] for d in idx], index=idx)
    df = run_backtest(prices, BASE, COUPON, "2010-01-04", "2010-01-04")
    row = df.iloc[0]
    # 85%, 90%: coupon, no call; 70%, 75%: nothing; maturity 65% >= 60%: 100% back, no coupon (memory lost)
    assert row["end_obs"] == 5 and not row["called"] and not row["capital_loss"]
    assert row["loss_amount"] == 0.0 and row["final_perf"] == pytest.approx(0.65)
    assert row["coupons_paid"] == pytest.approx(2 * COUPON)
    assert row["end_date"] == pd.Timestamp("2015-01-05")  # 2015-01-04 is a Sunday
    t = np.array([(pd.Timestamp(d) - pd.Timestamp("2010-01-04")).days / 365.0 for d in ("2011-01-04", "2012-01-04", "2015-01-05")])
    cf = np.array([COUPON, COUPON, 1.0])
    assert np.sum(cf * (1 + row["irr"]) ** (-t)) == pytest.approx(1.0, abs=1e-12)
    ci = summarize(df, BASE)["coupon_independent"]
    assert ci["p_matured_full_redemption"] == 1.0 and ci["p_matured_capital_loss"] == 0.0 and ci["p_called"] == 0.0


def test_stock_calendar_drops_target_days_and_basket_drops_carried_forward_rows():
    raw = pd.Series(
        {"2000-04-20": 10.0, "2000-04-21": 10.0, "2000-04-24": 10.0, "2000-04-25": 10.5, "2000-04-29": 10.6, "2000-05-01": 10.6, "2000-05-02": 10.7}
    )
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.index))
    clean, counts = drop_stock_non_trading_days(raw)  # Good Friday, Easter Monday, a Saturday, 1 May
    assert [d.date().isoformat() for d in clean.index] == ["2000-04-20", "2000-04-25", "2000-05-02"]
    assert counts["dropped_target_closing_day"] == 3 and counts["dropped_weekend"] == 1 and counts["rows_kept"] == 3

    idx = pd.DatetimeIndex(pd.to_datetime(["2001-12-27", "2001-12-28", "2001-12-31", "2002-01-02", "2002-01-03"]))
    basket = pd.DataFrame({"A": [1.0, 1.1, 1.1, 1.2, 1.2], "B": [2.0, 2.0, 2.0, 2.1, 2.2]}, index=idx)
    out, c = clean_basket(basket)
    # 31 Dec: both repeat their close -> dropped; 28 Dec and 3 Jan: one asset unchanged only -> kept
    assert [d.date().isoformat() for d in out.index] == ["2001-12-27", "2001-12-28", "2002-01-02", "2002-01-03"]
    assert c["dropped_all_assets_unchanged"] == 1 and c["dates_dropped_all_assets_unchanged"] == ["2001-12-31"]


def test_load_basket_history_applies_both_rules(tmp_path):
    days = ["2019-12-23", "2019-12-24", "2019-12-25", "2019-12-26", "2019-12-27"]
    stamps = [session_stamp(d, "Europe/Paris") for d in days]
    yahoo_json(tmp_path / "A.json", "Europe/Paris", stamps, [10.0, 10.1, 10.1, 10.1, 10.2])
    yahoo_json(tmp_path / "B.json", "Europe/Paris", stamps, [20.0, 20.1, 20.1, 20.1, 20.1])
    frame, counts = load_basket_history(["A", "B"], directory=tmp_path)
    assert [d.date().isoformat() for d in frame.index] == ["2019-12-23", "2019-12-24", "2019-12-27"]
    assert counts["per_stock"]["A"]["dropped_target_closing_day"] == 2 and counts["basket"]["dropped_all_assets_unchanged"] == 0


def test_calendar_gap_impact_counts_delays_in_reference_trading_days():
    missing = pd.DatetimeIndex(pd.to_datetime(["2012-12-31", "2013-01-02"]))
    trading = weekdays("2010-12-01", "2016-12-30", drop=("2012-12-31", "2013-01-01", "2013-01-02"))
    impact = calendar_gap_impact(trading, missing, pd.DatetimeIndex(["2010-12-31"]), BASE)
    # year-2 anniversary 2012-12-31 is observed on 2013-01-03 instead: two reference trading days late
    assert impact["n_observations"] == 5 and impact["n_observations_moved"] == 1
    assert impact["max_delay_reference_trading_days"] == 2 and impact["n_launches_with_a_moved_observation"] == 1
    assert impact["n_launch_dates_missing"] == 0


def test_six_extra_holidays():
    labels = [six_extra_holiday(pd.Timestamp(d)) for d in ("2024-01-02", "2024-05-09", "2024-05-20", "2024-08-01", "2024-12-24", "2024-12-31", "2024-06-03")]
    assert labels == ["2 Jan", "Ascension", "Whit Monday", "1 Aug", "24 Dec", "31 Dec", "other"]


@pytest.mark.skipif(not BASKET_PROCESSED_FILE.exists(), reason=f"{BASKET_PROCESSED_FILE.name} absent: run `uv run python scripts/fetch_data.py build --series basket`")
def test_real_basket_history_has_no_closed_or_carried_forward_days():
    """Runs on the committed processed file (a fresh clone included)."""
    frame, counts = load_basket_history(["TTE.PA", "MC.PA", "SAN.PA"])
    idx = frame.index
    assert idx.is_monotonic_increasing and not idx.has_duplicates and (idx.day_of_week < 5).all()
    assert not idx.isin(target_closing_days(range(idx.year.min(), idx.year.max() + 1))).any()
    assert not (frame.diff() == 0).all(axis=1).iloc[1:].any()
    assert pd.Timestamp("2001-12-31") not in idx and pd.Timestamp("2000-05-01") not in idx
    assert pd.Timestamp("2000-01-03") in idx


def basket_csv(path, rows: list[tuple[str, str, float, str]], header: str = "date,ticker,close,source") -> None:
    path.write_text(header + "\n" + "".join(f"{d},{t},{c!r},{src}\n" for d, t, c, src in rows))


def processed_rows(bars: dict[str, list[tuple[str, float]]]) -> list[tuple[str, str, float, str]]:
    """Long rows sorted by (date, ticker), as autocall.data.build writes them."""
    return sorted((d, t, c, "yahoo") for t, b in bars.items() for d, c in b)


def test_processed_basket_gives_the_same_frame_and_counts_as_the_legacy_json(tmp_path):
    days = ["2019-12-23", "2019-12-24", "2019-12-25", "2019-12-26", "2019-12-27", "2019-12-30", "2019-12-31"]
    bars = {"A": list(zip(days, [10.0, 10.1, 10.1, 10.1, 10.2, 10.2, 10.3])), "B": list(zip(days, [20.0, 20.1, 20.1, 20.1, 20.1, 20.1, 20.4]))}
    for t, b in bars.items():
        yahoo_json(tmp_path / f"{t}.json", "Europe/Paris", [session_stamp(d, "Europe/Paris") for d, _ in b], [c for _, c in b])
    path = tmp_path / "basket_closes.csv"
    basket_csv(path, processed_rows(bars))
    legacy, legacy_counts = load_basket_history(["A", "B"], directory=tmp_path)
    frame, counts = load_basket_history(["A", "B"], processed_path=path)
    pd.testing.assert_frame_equal(frame, legacy, check_exact=True)
    assert counts == legacy_counts and counts["basket"]["dates_dropped_all_assets_unchanged"] == ["2019-12-30"]
    assert load_stock_history("B", processed_path=path).equals(load_stock_history("B", directory=tmp_path))


def test_missing_processed_basket_or_ticker_names_the_fetch_and_build_commands(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        load_basket_history(["A"], processed_path=tmp_path / "absent.csv")
    assert "fetch_data.py fetch --source yahoo" in str(exc.value) and "fetch_data.py build --series basket" in str(exc.value)
    path = tmp_path / "basket_closes.csv"
    basket_csv(path, [("2026-10-23", "A", 1.0, "yahoo")])
    with pytest.raises(ValueError, match="no rows for ticker 'B'.*build --series basket"):
        load_basket_history(["A", "B"], processed_path=path)


@pytest.mark.parametrize(
    "rows, header, message",
    [
        ([("2026-10-23", "A", 1.0, "yahoo"), ("2026-10-22", "A", 1.0, "yahoo")], None, "not sorted"),
        ([("2026-10-23", "B", 1.0, "yahoo"), ("2026-10-23", "A", 1.0, "yahoo")], None, "not sorted"),
        ([("2026-10-23", "A", 1.0, "yahoo"), ("2026-10-23", "A", 1.5, "yahoo")], None, "duplicated"),
        ([("2026-10-23", "A", 0.0, "yahoo")], None, "non-positive"),
        ([("2026-10-23", "A", float("nan"), "yahoo")], None, "non-positive"),
        ([("2026-10-23", "A", 1.0, "bloomberg")], None, "unknown source"),
        ([("23.10.2026", "A", 1.0, "yahoo")], None, "ISO"),
        ([("2026-10-23", "", 1.0, "yahoo")], None, "empty ticker"),
        ([("2026-10-23", "A", 1.0, "yahoo")], "date,symbol,close,source", "missing column"),
    ],
)
def test_processed_basket_contract_breach_raises_and_never_falls_back(tmp_path, rows, header, message):
    path = tmp_path / "basket_closes.csv"
    basket_csv(path, rows, header or "date,ticker,close,source")
    with pytest.raises(ValueError, match=message):
        read_processed_basket(path)
    yahoo_json(tmp_path / "A.json", "Europe/Paris", [session_stamp("2026-10-23", "Europe/Paris")], [1.0])  # a raw file is there: never used
    with pytest.raises(ValueError, match=message):
        load_basket_history(["A"], processed_path=path)


@pytest.mark.raw_data(*LEGACY_BASKET_JSON)
def test_real_processed_basket_reproduces_the_legacy_json_basket():
    """Up to the last date of the frozen JSON files, the processed file gives the frame the backtest ran on.

    Skipped once a later Yahoo revision of a basket ticker touching those dates is recorded in build_checks.json.
    """
    legacy, legacy_counts = load_basket_history(list(BASKET), directory=YAHOO_DIR)
    skip_if_revised_after(BASKET, legacy.index[-1])
    frame, counts = load_basket_history(list(BASKET))
    pd.testing.assert_frame_equal(frame.loc[: legacy.index[-1]], legacy, check_exact=True)
    if frame.index[-1] == legacy.index[-1]:  # no newer session fetched yet: the counts are those of the frozen JSON run too
        assert counts == legacy_counts


def _run_backtest_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_backtest
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    return run_backtest


def test_run_backtest_splice_validation_names_the_fetch_command_when_raw_is_missing(tmp_path):
    rb = _run_backtest_module()
    with pytest.raises(FileNotFoundError, match="fetch_data.py fetch --source stoxx"):
        rb.splice_validation(stoxx_path=tmp_path / "hbrbcpe.txt", raw_root=tmp_path)
    (tmp_path / "hbrbcpe.txt").write_text("")
    with pytest.raises(FileNotFoundError, match="fetch_data.py fetch --source yahoo"):
        rb.splice_validation(stoxx_path=tmp_path / "hbrbcpe.txt", raw_root=tmp_path)


def test_run_backtest_calendar_gaps_are_measured_on_the_series_used():
    """An official 3-month-file close on a SIX holiday that Yahoo lacks is in the series used: not counted as a gap."""
    rb = _run_backtest_module()
    yahoo_days = weekdays("2026-12-21", "2027-01-05", drop=("2026-12-24", "2026-12-25", "2026-12-31", "2027-01-01"))
    yahoo_only = pd.Series(1.0, index=yahoo_days)
    gaps, by_holiday = rb.used_calendar_gaps(yahoo_only, "2026-12-18")
    assert [d.date().isoformat() for d in gaps] == ["2026-12-24", "2026-12-31"] and by_holiday == {"24 Dec": 1, "31 Dec": 1}
    with_official = pd.concat([yahoo_only, pd.Series(1.0, index=pd.DatetimeIndex(["2026-12-24"]))]).sort_index()
    gaps, by_holiday = rb.used_calendar_gaps(with_official, "2026-12-18")
    assert [d.date().isoformat() for d in gaps] == ["2026-12-31"] and by_holiday == {"31 Dec": 1}
    assert len(rb.used_calendar_gaps(with_official, "2026-12-31")[0]) == 0  # only the dates after the frozen file count


@pytest.mark.raw_data("data/raw/stoxx/hbrbcpe.txt", "data/raw/yahoo/STOXX50E.json")
def test_run_backtest_splice_validation_matches_the_raw_splice():
    """The archive-based validation of scripts/run_backtest.py reproduces build_sx5e_history's on the same data."""
    rb = _run_backtest_module()
    _, reference = build_sx5e_history()
    skip_if_revised_after([SX5E_YAHOO_SYMBOL], reference["yahoo_last_date"])
    new = rb.splice_validation()
    if new["yahoo_last_date"] != reference["yahoo_last_date"]:
        pytest.skip(f"the newest Yahoo archive ends {new['yahoo_last_date']}, the legacy chart JSON {reference['yahoo_last_date']}: tails differ by construction")
    assert set(new) - set(reference) == {"yahoo_file"} and not set(reference) - set(new)
    for k, v in reference.items():
        assert new[k] == v or (isinstance(v, float) and math.isnan(v) and math.isnan(new[k])), k


def test_run_backtest_resolve_coupon_refuses_a_pricing_json_of_another_valuation_date(tmp_path, monkeypatch):
    """A coupon read from pricing.json must have been quoted on the snapshot of this run (as run_risk.py and the historical-terms script require)."""
    rb = _run_backtest_module()
    monkeypatch.setattr(rb, "METRICS", tmp_path)
    assert rb.resolve_coupon(None, "2026-10-23")[1].startswith("placeholder")  # no pricing.json
    (tmp_path / "pricing.json").write_text(json.dumps({"valuation_date": "2026-10-16", "coupon_quoted": 0.067, "coupon_solved": 0.0671}))
    with pytest.raises(SystemExit, match="market of 2026-10-16, the market snapshot is of 2026-10-23"):
        rb.resolve_coupon(None, "2026-10-23")
    assert rb.resolve_coupon(None, "2026-10-16") == (0.067, "results/metrics/pricing.json: coupon_quoted")
    assert rb.resolve_coupon(None, None) == (0.067, "results/metrics/pricing.json: coupon_quoted")  # no snapshot: nothing to compare
    assert rb.resolve_coupon(0.05, "2026-10-23") == (0.05, "command line (--coupon)")  # an explicit coupon is not checked
    (tmp_path / "pricing.json").write_text(json.dumps({"coupon_quoted": 0.067}))
    with pytest.raises(SystemExit, match="market of None"):
        rb.resolve_coupon(None, "2026-10-23")


def test_run_backtest_scenario_records_its_launch_window():
    """The full-history scenario is the same note launched from another start date: the start is recorded and moves the launch count."""
    rb = _run_backtest_module()
    idx = weekdays("1990-01-01", "2010-12-31")
    prices = pd.Series(100.0 * 1.0001 ** np.arange(len(idx)), index=idx)
    late, df_late = rb.run_scenario(prices, BASE, COUPON, "late", None, launch_start="2000-01-03")
    full, df_full = rb.run_scenario(prices, BASE, COUPON, "full", None, launch_start=idx[0].date().isoformat())
    assert late["launch_start"] == "2000-01-03" and full["launch_start"] == "1990-01-01"
    assert df_full["launch_date"].min() == idx[0] and df_late["launch_date"].min() == pd.Timestamp("2000-01-03")
    assert full["launches"]["n_launches"] > late["launches"]["n_launches"]
    assert rb.SX5E_LIVE_LAUNCH == "1998-02-26"


def test_saved_backtest_carries_the_full_history_scenario():
    path = METRICS / "backtest.json"
    if not path.exists():
        pytest.skip("results/metrics/backtest.json not written yet: run scripts/run_backtest.py")
    sc = json.loads(path.read_text())["scenarios"]
    rb = _run_backtest_module()
    assert sc["sx5e_base"]["launch_start"] == rb.LAUNCH_START == sc["worst_of_tte_mc_san"]["launch_start"]
    full = sc["sx5e_base_full_history"]
    assert full["launch_start"] < rb.LAUNCH_START and full["launches"]["n_launches"] > sc["sx5e_base"]["launches"]["n_launches"]


def synthetic_chain_inputs(net_days: int = 300, gross_days: int = 400, seed: int = 5):
    """SX5E price (net and gross spans), SX5T net return on the net span and cumulative dividend points on the gross span."""
    idx = pd.bdate_range("2001-01-01", periods=net_days + gross_days)
    rng = np.random.default_rng(seed)
    price = pd.Series(3000.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(idx)))), index=idx).round(2)
    first_gross = idx[net_days]
    sx5t = pd.Series(1000.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, net_days))), index=idx[:net_days]).round(2)
    daily = np.zeros(gross_days)
    daily[[10, 11, 100, 250]] = [3.0, 0.5, 20.0, 4.0]  # ex-dividend points on four days
    points = pd.Series(np.cumsum(daily), index=idx[net_days:], name="dividend_points")
    return price, sx5t, points, first_gross


def test_read_dividend_points_enforces_the_cumulative_contract(tmp_path):
    path = tmp_path / "points.csv"
    path.write_text("date,dividend_points\n2015-12-18,0.0\n2015-12-21,2.6\n2015-12-22,2.6\n")
    pts = read_dividend_points(path)
    assert list(pts.to_numpy()) == [0.0, 2.6, 2.6] and pts.index[0] == pd.Timestamp("2015-12-18")
    bad = {
        "date,dividend_points\n2015-12-18,0.5\n2015-12-21,2.6\n": "base value 0.00",
        "date,dividend_points\n2015-12-18,0.0\n2015-12-21,2.6\n2015-12-22,2.5\n": "decrease",
        "date,dividend_points\n2015-12-18,0.0\n2015-12-18,0.0\n": "duplicated",
        "date,dividend_points\n2015-12-21,0.0\n2015-12-18,0.0\n": "not sorted",
        "date,dividend_points\n2015-12-18,0.0\n2015-12-21,\n": "non-numeric",
        "date,close\n2015-12-18,0.0\n": "expected header",
        "date,dividend_points\n18.12.2015,0.0\n": "ISO",
    }
    for text, message in bad.items():
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            read_dividend_points(path)
    with pytest.raises(FileNotFoundError, match="no raw fallback"):
        read_dividend_points(tmp_path / "absent.csv")


def test_dividend_coverage_lists_missing_rows_and_trailing_dates():
    dates = pd.bdate_range("2020-01-01", "2020-01-14")
    points = pd.Series(0.0, index=dates.delete([3, 6]))  # two trading dates without a row
    points = points[points.index <= "2020-01-10"]  # and the file stops before the last trading dates
    c = dividend_coverage(points, dates)
    assert c["trading_dates_without_row"] == [dates[3].date().isoformat(), dates[6].date().isoformat()]
    assert c["trading_dates_after_last_row"] == [d.date().isoformat() for d in dates[dates > "2020-01-10"]]
    assert c["first_row"] == "2020-01-01" and c["last_row"] == "2020-01-10" and c["n_rows"] == len(points)
    clean = dividend_coverage(pd.Series(0.0, index=dates), dates)
    assert clean["trading_dates_without_row"] == [] and clean["trading_dates_after_last_row"] == []


def test_gross_return_chain_is_net_before_the_switch_and_price_plus_dividends_after_it():
    price, sx5t, points, first_gross = synthetic_chain_inputs()
    gr = load_sx5e_gross_return_history(sx5e=price, sx5t=sx5t, dividend_points=points)
    last_net = sx5t.index[-1]
    pd.testing.assert_series_equal(gr[gr.index <= last_net], sx5t, check_freq=False, check_names=False)  # the net segment is SX5T itself
    assert gr.index[gr.index > last_net][0] == first_gross and gr.index[-1] == price.index[-1]
    cum = points.to_numpy()
    first = gr.loc[first_gross]
    assert first == pytest.approx(sx5t.iloc[-1] * price.loc[first_gross] / price.loc[last_net], rel=1e-14)  # the first row of the file is the base: no dividend that day
    k = 10  # ex-dividend day: GR_t = GR_{t-1} (S_t + d_t) / S_{t-1}
    t, prev = points.index[k], points.index[k - 1]
    d = cum[k] - cum[k - 1]
    assert d == 3.0
    assert gr.loc[t] / gr.loc[prev] == pytest.approx((price.loc[t] + d) / price.loc[prev], rel=1e-14)
    after = points.index[k + 5]
    window = price.loc[prev:after]  # independent product of the daily growth factors (S_j + d_j) / S_{j-1}
    daily = np.diff(points.loc[prev:after].to_numpy())
    expected = np.prod((window.to_numpy()[1:] + daily) / window.to_numpy()[:-1])
    assert gr.loc[after] / gr.loc[prev] == pytest.approx(expected, rel=1e-13)
    sw = gr.attrs["net_gross_switch"]
    assert sw["last_net_date"] == last_net.date().isoformat() and sw["first_gross_date"] == first_gross.date().isoformat()
    assert sw["level_continuous_at_switch"] is True and sw["return_basis_continuous_at_switch"] is False
    assert gr.attrs["dividend_coverage"]["total_points"] == pytest.approx(cum[-1]) and gr.attrs["chain_end"] == price.index[-1].date().isoformat()
    assert gr.attrs["chain_check"] is None  # no SX5T row after the switch in this input


def test_gross_return_chain_credits_a_holiday_row_to_the_next_trading_date_and_ignores_rows_after_the_end():
    price, sx5t, points, first_gross = synthetic_chain_inputs()
    holiday = pd.Timestamp("2002-06-23")  # a Sunday: a row only the dividend file carries
    assert holiday > first_gross and holiday not in price.index
    pts = points.copy()
    pts.loc[holiday] = pts[pts.index < holiday].iloc[-1] + 5.0  # an ex-date on a day the price file lacks
    pts = pts.sort_index()
    pts[pts.index > holiday] += 5.0
    gr = load_sx5e_gross_return_history(sx5e=price, sx5t=sx5t, dividend_points=pts)
    nxt = price.index[price.index > holiday][0]
    prev = price.index[price.index < holiday][-1]
    d_next = (pts.loc[nxt] - pts[pts.index < holiday].iloc[-1])  # the 5 holiday points plus whatever the next day paid
    assert d_next >= 5.0
    assert gr.loc[nxt] / gr.loc[prev] == pytest.approx((price.loc[nxt] + d_next) / price.loc[prev], rel=1e-14)
    # rows dated after the last price date are not used
    ahead = pts.copy()
    ahead.loc[price.index[-1] + pd.Timedelta(days=3)] = ahead.iloc[-1] + 50.0
    gr2 = load_sx5e_gross_return_history(sx5e=price, sx5t=sx5t, dividend_points=ahead)
    pd.testing.assert_series_equal(gr2, gr)
    assert gr2.attrs["dividend_coverage"]["n_rows_after_chain_end_ignored"] == 1 and gr2.index[-1] == price.index[-1]
    capped = load_sx5e_gross_return_history(sx5e=price, sx5t=sx5t, dividend_points=pts, last_date=price.index[-20])
    assert capped.index[-1] == price.index[-20]


def test_gross_return_chain_refuses_a_hole_in_the_dividend_file_an_implausible_dividend_and_an_unanchored_switch():
    price, sx5t, points, first_gross = synthetic_chain_inputs()
    with pytest.raises(ValueError, match="lack a row"):
        load_sx5e_gross_return_history(sx5e=price, sx5t=sx5t, dividend_points=points.drop(points.index[50]))
    huge = points.copy()
    huge[huge.index >= huge.index[60]] += 1000.0  # a 1000-point dividend in one day on a 3,000-point index
    with pytest.raises(ValueError, match="implausible"):
        load_sx5e_gross_return_history(sx5e=price, sx5t=sx5t, dividend_points=huge)
    with pytest.raises(ValueError, match="no SX5T close before"):
        load_sx5e_gross_return_history(sx5e=price, sx5t=sx5t.iloc[0:0], dividend_points=points)
    with pytest.raises(ValueError, match="cannot be anchored"):
        load_sx5e_gross_return_history(sx5e=price.drop(sx5t.index[-1]), sx5t=sx5t, dividend_points=points)


def test_gross_return_chain_check_compares_with_the_official_net_index_after_the_gap():
    price, sx5t, points, first_gross = synthetic_chain_inputs()
    # an official rolling-file window: SX5T net on the last 200 gross-segment dates, one third of the dividends withheld
    win = price.index[-200:]  # holds the 4-point dividend of day 250 of the gross span
    cum = points.reindex(points.index.union(win)).ffill().reindex(win)
    net_growth = (price.reindex(win) + (cum - cum.iloc[0]) * (2.0 / 3.0)) / price.loc[win[0]]
    rolling = pd.Series(5000.0 * net_growth.to_numpy(), index=win)
    gr = load_sx5e_gross_return_history(sx5e=price, sx5t=pd.concat([sx5t, rolling]), dividend_points=points)
    chk = gr.attrs["chain_check"]
    assert chk["window"] == [win[0].date().isoformat(), win[-1].date().isoformat()] and chk["n_dates"] == 200
    assert chk["gross_over_net_growth_minus_1"] > 0.0  # gross is above net when a dividend is paid in the window
    assert chk["dividend_points_in_window"] == pytest.approx(cum.iloc[-1] - cum.iloc[0])
    assert chk["chained_gross_return_growth"] == pytest.approx(gr.loc[win[-1]] / gr.loc[win[0]])


def test_decrement_over_gross_return_is_exp_minus_rate_t_to_1e12_on_synthetic_and_real_chains():
    price, sx5t, points, _ = synthetic_chain_inputs()
    gr = load_sx5e_gross_return_history(sx5e=price, sx5t=sx5t, dividend_points=points)
    dec = decrement_series(gr)
    t = (gr.index - gr.index[0]).days.to_numpy() / 365.0
    np.testing.assert_allclose(dec.to_numpy() / gr.to_numpy(), np.exp(-DECREMENT_RATE * t), rtol=0, atol=1e-12)
    assert dec.attrs["decrement_rate"] == DECREMENT_RATE and "ACT/365" in dec.attrs["day_count"]
    assert (dec.index == gr.index).all() and dec.iloc[0] == gr.iloc[0]
    half = decrement_series(gr, 0.10)
    np.testing.assert_allclose((half / gr).to_numpy(), np.exp(-0.10 * t), atol=1e-12)
    if SX5E_PROCESSED_FILE.exists() and SX5T_PROCESSED_FILE.exists() and SX5E_DIVIDEND_POINTS_FILE.exists():
        real = load_sx5e_gross_return_history()
        d = decrement_series(real)
        tr = (real.index - real.index[0]).days.to_numpy() / 365.0
        np.testing.assert_allclose(d.to_numpy() / real.to_numpy(), np.exp(-0.05 * tr), rtol=0, atol=1e-12)


@pytest.mark.skipif(not (SX5E_PROCESSED_FILE.exists() and SX5T_PROCESSED_FILE.exists() and SX5E_DIVIDEND_POINTS_FILE.exists()), reason="processed SX5E, SX5T and dividend points files absent")
def test_real_gross_return_chain_is_continuous_and_bridges_the_sx5t_gap():
    chain = load_sx5e_gross_return_history()
    sx5t = load_sx5t_history()
    raw_gaps = series_gaps(sx5t.index)
    assert len(raw_gaps) == 1 and raw_gaps["before"].iloc[0] == pd.Timestamp("2015-12-17") and raw_gaps["calendar_days"].iloc[0] > 3000  # the free SX5T source alone
    assert len(series_gaps(chain.index)) == 0  # the chained series has no gap
    sw = chain.attrs["net_gross_switch"]
    assert sw["last_net_date"] == "2015-12-17" and sw["first_gross_date"] == "2015-12-18"
    cov = chain.attrs["dividend_coverage"]
    assert cov["trading_dates_without_row"] == [] and cov["trading_dates_after_last_row"] == [] and cov["base_value"] == 0.0
    assert chain.index[-1] == load_sx5e_history().index[-1]
    # the level is continuous at the switch: the first gross day moves like the price index (the first row of the file is the base)
    sx5e = load_sx5e_history()
    assert chain.loc["2015-12-18"] / chain.loc["2015-12-17"] == pytest.approx(sx5e.loc["2015-12-18"] / sx5e.loc["2015-12-17"], rel=1e-12)
    # no launch crosses a discontinuity on the chain, whereas run_backtest on the free SX5T alone observes across its gap without a warning
    common = chain.index.intersection(sx5e.index)
    base = AutocallSpec()
    df = run_backtest(chain.reindex(common), base, 0.067, common[0])
    assert launches_on_continuous_series(df["launch_date"], df["maturity_date"], series_gaps(common)).all()
    raw = run_backtest(sx5t, base, 0.067, sx5t.index[0])
    crossing = ~launches_on_continuous_series(raw["launch_date"], raw["maturity_date"], raw_gaps)
    assert crossing.any() and raw.loc[crossing, "maturity_date"].min() >= pd.Timestamp("2026-07-24")  # the observation date jumps to the first close after the gap


def test_series_gaps_and_launch_continuity_on_a_series_with_a_hole():
    idx = weekdays("2000-01-03", "2012-12-31").difference(weekdays("2005-03-01", "2005-05-31"))  # a three-month hole
    px = pd.Series(100.0 * 1.0002 ** np.arange(len(idx)), index=idx)
    gaps = series_gaps(idx)
    assert len(gaps) == 1 and gaps["before"].iloc[0] == pd.Timestamp("2005-02-28") and gaps["after"].iloc[0] == pd.Timestamp("2005-06-01")
    assert gaps["calendar_days"].iloc[0] == 93
    assert len(series_gaps(idx, max_gap_days=100)) == 0 and len(series_gaps(weekdays("2000-01-03", "2000-03-01"))) == 0  # a weekend or a holiday is no gap
    df = run_backtest(px, BASE, COUPON, "2000-01-03")
    ok = launches_on_continuous_series(df["launch_date"], df["maturity_date"], gaps)
    before, after = gaps["before"].iloc[0], gaps["after"].iloc[0]
    crossing = (df["launch_date"] <= before) & (df["maturity_date"] >= after)
    assert (~ok == crossing.to_numpy()).all() and crossing.any() and ok.any()
    assert df.loc[~ok, "launch_date"].min() == pd.Timestamp("2000-03-01")  # the first launch whose fifth anniversary falls in the hole
    assert ok[df["launch_date"] == pd.Timestamp("2000-02-29")].all()  # its anniversary (28 Feb 2005) is the last date before the hole: kept
    assert df.loc[ok & (df["launch_date"] >= after), "launch_date"].min() == pd.Timestamp("2005-06-01")  # a launch on the first date after the gap is kept
    # no hole: nothing excluded; an empty gap table is accepted
    empty = series_gaps(weekdays("2000-01-03", "2001-01-03"))
    assert launches_on_continuous_series(df["launch_date"], df["maturity_date"], empty).all()


def test_run_backtest_keep_continuous_drops_launches_across_a_gap_and_keeps_the_table_attributes():
    rb = _run_backtest_module()
    idx = weekdays("2000-01-03", "2012-12-31").difference(weekdays("2005-03-01", "2005-05-31"))
    px = pd.Series(100.0 * 1.0002 ** np.arange(len(idx)), index=idx)
    gaps = series_gaps(idx)
    plain, df_plain = rb.run_scenario(px, BASE, COUPON, "plain", None, launch_start="2000-01-03")
    kept, df_kept = rb.run_scenario(px, BASE, COUPON, "kept", None, launch_start="2000-01-03", exclude_gaps=gaps)
    assert kept["launches"]["n_launches"] < plain["launches"]["n_launches"]
    assert df_kept.attrs["n_excluded_discontinuity"] == plain["launches"]["n_launches"] - kept["launches"]["n_launches"] > 0
    assert df_kept.attrs["coupon_rate"] == COUPON and df_kept.attrs["n_excluded_in_flight"] == df_plain.attrs["n_excluded_in_flight"]
    assert rb.keep_continuous(df_plain, None) is df_plain and rb.keep_continuous(df_plain, gaps.iloc[0:0]) is df_plain
    assert not np.isin(df_kept["launch_date"], df_plain.loc[(df_plain["launch_date"] <= gaps["before"].iloc[0]) & (df_plain["maturity_date"] >= gaps["after"].iloc[0]), "launch_date"]).any()


def _patch_chain_sources(monkeypatch, rb, sx5t, points):
    """Make scripts/run_backtest.py read a synthetic SX5T and dividend-points pair instead of the processed files."""
    import autocall.backtest.history as history

    real = history.load_sx5e_gross_return_history
    monkeypatch.setattr(rb, "load_sx5t_history", lambda: sx5t)
    monkeypatch.setattr(rb, "load_sx5e_gross_return_history", lambda sx5e: real(sx5e=sx5e, sx5t=sx5t, dividend_points=points))


def test_decrement_scenario_flags_the_switch_and_runs_the_three_backtests_on_the_same_launches(monkeypatch):
    rb = _run_backtest_module()
    price, sx5t, points, first_gross = synthetic_chain_inputs(net_days=1500, gross_days=1500)
    _patch_chain_sources(monkeypatch, rb, sx5t, points)
    sc, frames = rb.decrement_scenario(price, BASE, COUPON)
    assert sc["computed"] is True and set(frames) == {"price_index", "gross_return", "decrement"}
    for df in frames.values():
        np.testing.assert_array_equal(df["launch_date"].to_numpy(), frames["decrement"]["launch_date"].to_numpy())
    sw = sc["net_gross_switch"]
    n = sw["n_launches_by_window"]
    assert sw["flag"] is True and sw["last_net_date"] == sx5t.index[-1].date().isoformat() and sw["first_gross_date"] == first_gross.date().isoformat()
    assert n["net_only"] > 0 and n["crossing_the_switch"] > 0 and n["gross_only"] > 0
    assert sum(n.values()) == sc["launches"]["n_launches"] == len(frames["decrement"])
    assert sum(g["n_launches"] for g in sc["by_window_basis"].values()) == sc["launches"]["n_launches"]
    d = frames["decrement"]
    assert (d.loc[d["launch_date"] >= first_gross, "launch_date"] >= first_gross).all()
    net = d["maturity_date"] <= sx5t.index[-1]
    assert net.sum() == n["net_only"] and sc["by_window_basis"]["net_only"]["window"].startswith("last scheduled observation on or before")
    assert sc["index"]["synthetic"] is True and sc["index"]["decrement_rate"] == 0.05 and "ACT/365" in sc["index"]["day_count"]
    assert sc["index"]["max_abs_decrement_over_gross_return_minus_exp_check"] < 1e-12
    assert sc["continuity"]["n_gaps_on_the_chained_series"] == 0 and sc["continuity"]["n_launches_excluded_discontinuity"] == 0
    assert sc["price_index_same_launches"]["n_launches"] == sc["decrement_same_launches"]["n_launches"] == sc["launches"]["n_launches"]
    # the decrement subtracts 5% a year from the gross return: fewer calls at the first observation, more losses
    diff = sc["decrement_minus_price_index"]
    assert sc["decrement_same_launches"]["p_matured_capital_loss"] == sc["coupon_independent"]["p_matured_capital_loss"]
    assert set(diff) == set(rb.COMPARED) and "irr_by_coupon" in sc and "ISXE50D5" in sc["index"]["official_index"]
    texts = rb.decrement_assumptions(sc)
    assert len(texts) == 3 and "SYNTHETIC" in texts[0] and "ACT/365" in texts[0] and sc["net_gross_switch"]["last_net_date"] in texts[1]
    json.dumps(sc, default=float)


def test_decrement_scenario_excludes_launches_across_a_hole_of_the_chained_series(monkeypatch):
    rb = _run_backtest_module()
    price, sx5t, points, _ = synthetic_chain_inputs(net_days=1500, gross_days=1500)
    holed = sx5t.drop(sx5t.index[(sx5t.index >= sx5t.index[400]) & (sx5t.index <= sx5t.index[460])])  # about three months without SX5T
    _patch_chain_sources(monkeypatch, rb, holed, points)
    sc, frames = rb.decrement_scenario(price, BASE, COUPON)
    gaps = sc["continuity"]["gaps"]
    assert len(gaps) == 1 and gaps[0]["before"] == sx5t.index[399].date().isoformat() and gaps[0]["after"] == sx5t.index[461].date().isoformat()
    assert sc["continuity"]["n_launches_excluded_discontinuity"] > 0
    d = frames["decrement"]
    before, after = pd.Timestamp(gaps[0]["before"]), pd.Timestamp(gaps[0]["after"])
    assert not ((d["launch_date"] <= before) & (d["maturity_date"] >= after)).any()
    assert sc["launches"]["n_launches"] == len(d)


def test_decrement_scenario_is_not_computed_without_its_sources(monkeypatch):
    rb = _run_backtest_module()
    price, sx5t, points, _ = synthetic_chain_inputs()

    def missing(sx5e):
        raise FileNotFoundError("data/processed/sx5e_dividend_points.csv not found: the dividend points have no raw fallback")

    monkeypatch.setattr(rb, "load_sx5e_gross_return_history", missing)
    sc, frames = rb.decrement_scenario(price, BASE, COUPON)
    assert sc["computed"] is False and "no raw fallback" in sc["reason"] and frames == {}
    assert "launches" not in sc and "index" not in sc
    text = rb.decrement_assumptions(sc)
    assert len(text) == 1 and "not computed" in text[0] and "no raw fallback" in text[0]


def test_saved_backtest_carries_the_decrement_scenario():
    path = METRICS / "backtest.json"
    if not path.exists():
        pytest.skip("results/metrics/backtest.json not written yet: run scripts/run_backtest.py")
    d = json.loads(path.read_text())
    sc = d["scenarios"]["sx5e_decrement_5pct"]
    if sc.get("computed") is False:
        assert sc["reason"]
        return
    sw = sc["net_gross_switch"]
    n = sw["n_launches_by_window"]
    assert sw["flag"] is bool(n["crossing_the_switch"] or (n["net_only"] and n["gross_only"])) and sw["last_net_date"] == "2015-12-17"
    assert sw["flag"] is True and sum(n.values()) == sc["launches"]["n_launches"]  # the history holds launches on both sides of 2015-12-17
    assert sc["index"]["synthetic"] is True and sc["index"]["max_abs_decrement_over_gross_return_minus_exp_check"] < 1e-12
    assert sc["continuity"]["n_launches_excluded_discontinuity"] == 0 and sc["continuity"]["gaps"] == []
    base = d["scenarios"]["sx5e_base_full_history"]
    # the decrement loses ground on the price index at the first observation and loses capital more often
    assert sc["decrement_minus_price_index"]["p_matured_capital_loss"] > 0 > sc["decrement_minus_price_index"]["called_at_first_callable_date"]
    assert sc["price_index_same_launches"]["n_launches"] == sc["launches"]["n_launches"]
    assert sc["launch_start"] == base["launch_start"]
    assert "results/figures/backtest_decrement_vs_price.png" in d["figures"]

