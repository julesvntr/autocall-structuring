"""Dividends and carry: seasonal ForwardCurve option, FEXD schedule, implied repo, decrement index, per-contract bumps.

Synthetic inputs with known answers wherever possible. Tests on the processed files use the frozen valuation date 2026-10-23
and check consistency only. The test of results/metrics/dividends.json checks identities between its own keys.
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autocall.analysis.config import BASE_SPEC
from autocall.analysis.pricer import discount_factors, simulate_perf
from autocall.analysis.sensitivity import note_statistics
from autocall.market import dividends as dv
from autocall.market.curves import DiscountCurve, ForwardCurve, SeasonalCarry, _loglinear, implied_div_yield
from autocall.market.snapshot import MarketSnapshot
from autocall.product import mc_estimate
from autocall.results import DATA_PROCESSED, METRICS

FROZEN = date(2026, 10, 23)
SMALL_MC = {"n_paths": 20_000, "steps_per_year": 52, "seed": 7, "antithetic": True}


# Synthetic inputs


def synthetic_curves(spot: float = 6000.0) -> tuple[DiscountCurve, ForwardCurve]:
    """Pillars at a few expiries, rate 3% and dividend-plus-repo 2% with a kink, so log-linear is not a straight line."""
    t = np.array([0.0767, 0.25, 0.5753, 1.0, 1.6, 2.15, 3.16, 4.16, 5.16])
    r = 0.03 + 0.002 * np.sqrt(t)
    q = 0.02 + 0.01 * np.sin(3.0 * t) * np.exp(-t)
    return DiscountCurve(t, np.exp(-r * t)), ForwardCurve(spot, t, spot * np.exp((r - q) * t))


def synthetic_points(val: date = FROZEN) -> pd.Series:
    """Cumulative STOXX-like series from 2015-12-18: 100 points a year, 10 on 1 Mar, 70 on 2 May, 10 on 1 Jul, 10 on 2 Nov."""
    rows = {pd.Timestamp("2015-12-18"): 0.0}
    total = 0.0
    for y in range(2016, val.year + 1):
        for m, d, pts in ((3, 1, 10.0), (5, 2, 70.0), (7, 1, 10.0), (11, 2, 10.0)):
            day = date(y, m, d)
            if day <= val:
                total += pts
                rows[pd.Timestamp(day)] = total
    rows[pd.Timestamp(val)] = total
    s = pd.Series(rows, name="dividend_points").sort_index()
    s.index.name = "date"
    return s


def write_points(path: Path, points: pd.Series, extra: dict | None = None) -> Path:
    frame = pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in points.index], "dividend_points": points.to_numpy()})
    if extra:
        frame = pd.concat([frame, pd.DataFrame({"date": list(extra), "dividend_points": list(extra.values())})], ignore_index=True)
    frame.to_csv(path, index=False)
    return path


def synthetic_fexd(realised_2026: float) -> pd.DataFrame:
    rows = [
        ("2026-12-18", realised_2026 + 12.0),
        ("2027-03-19", 12.0),
        ("2027-06-18", 85.0),
        ("2027-09-17", 95.0),
        ("2027-12-17", 110.0),
        ("2028-12-15", 115.0),
        ("2029-12-21", 120.0),
    ]
    return pd.DataFrame({"maturity": pd.to_datetime([r[0] for r in rows]), "settle": [r[1] for r in rows]})


@pytest.fixture(scope="module")
def synthetic_schedule() -> dv.DividendSchedule:
    pts = synthetic_points()
    realised = float(pts.iloc[-1] - pts[pts.index <= pd.Timestamp("2025-12-19")].iloc[-1])
    return dv.build_schedule(FROZEN, 6000.0, synthetic_fexd(realised), pts)


# Seasonal ForwardCurve option


def test_default_forward_curve_is_the_log_linear_formula_bit_for_bit():
    disc, fwd = synthetic_curves()
    assert fwd.seasonal is None
    T = np.linspace(-1.0, 7.0, 2001)
    expected = fwd.spot * np.exp(_loglinear(fwd.times, np.log(fwd.fwds / fwd.spot), 0.0, T))
    assert np.array_equal(fwd(T), expected)
    assert np.array_equal(fwd.shifted(0.001)(T), fwd.spot * np.exp(_loglinear(fwd.times, np.log(fwd.fwds * np.exp(0.001 * fwd.times) / fwd.spot), 0.0, T)))


def test_clock_is_linear_between_knots_and_right_continuous_at_a_jump():
    c = SeasonalCarry(np.array([0.0, 1.0, 1.0, 2.0]), np.array([0.0, 0.5, 2.0, 3.0]))
    got = c.clock(np.array([-1.0, 0.0, 0.5, 1.0 - 1e-12, 1.0, 1.5, 2.0, 9.0]))
    assert got == pytest.approx([0.0, 0.0, 0.25, 0.5, 2.0, 2.5, 3.0, 3.0], abs=1e-11)
    with pytest.raises(ValueError):
        SeasonalCarry(np.array([0.0, 2.0, 1.0]), np.array([0.0, 1.0, 2.0]))


@pytest.mark.parametrize("scale", [None, "random"])
def test_seasonal_forward_reproduces_every_pillar_to_1e10(scale):
    disc, fwd = synthetic_curves()
    rng = np.random.default_rng(3)
    jumps = np.sort(rng.uniform(0.01, 6.0, 40))
    q = np.cumsum(rng.uniform(0.0, 0.004, jumps.size))
    times = np.concatenate([[0.0], np.repeat(jumps, 2)])
    values = np.concatenate([[0.0], np.column_stack([np.concatenate([[0.0], q[:-1]]), q]).ravel()])
    s = None if scale is None else rng.uniform(-2.0, 3.0, fwd.times.size)
    curve = ForwardCurve(fwd.spot, fwd.times, fwd.fwds, SeasonalCarry(times, values, s))
    assert np.max(np.abs(curve(fwd.times) / fwd(fwd.times) - 1.0)) <= 1e-10
    assert np.array_equal(curve(fwd.times), fwd(fwd.times))  # the correction is exactly 0.0 at a pillar
    T = np.linspace(-0.5, 0.0, 11)
    assert np.array_equal(curve(T), fwd(T))  # F(T <= 0) = spot
    beyond = np.linspace(fwd.times[-1] + 1e-6, 9.0, 50)
    assert np.array_equal(curve(beyond), fwd(beyond))  # log-linear extrapolation beyond the last pillar


@pytest.mark.parametrize("slope", [0.03, 1.0, 17.0])
def test_uniform_profile_reduces_to_log_linear(slope):
    disc, fwd = synthetic_curves()
    uniform = SeasonalCarry(np.array([0.0, 20.0]), slope * np.array([0.0, 20.0]), np.linspace(0.5, 2.0, fwd.times.size))
    curve = ForwardCurve(fwd.spot, fwd.times, fwd.fwds, uniform)
    T = np.linspace(0.0, 6.0, 5001)
    assert np.max(np.abs(curve(T) / fwd(T) - 1.0)) <= 1e-12


def test_seasonal_places_the_season_inside_the_interval():
    """One pillar interval, carry 2%: a clock that jumps at mid-interval moves the whole carry there (scale 1 = the clock is the carry)."""
    t = np.array([1.0, 2.0])
    fwd = ForwardCurve(100.0, t, 100.0 * np.exp(-0.02 * t))
    clock = SeasonalCarry(np.array([0.0, 0.5, 0.5, 1.5, 1.5]), np.array([0.0, 0.0, 0.02, 0.02, 0.04]))
    curve = ForwardCurve(100.0, t, fwd.fwds, clock)
    assert float(curve(0.49)) == pytest.approx(100.0, rel=1e-12)  # nothing paid before the ex-date
    assert float(curve(0.5)) == pytest.approx(100.0 * np.exp(-0.02), rel=1e-12)  # the drop on the ex-date
    assert float(curve(1.49)) == pytest.approx(100.0 * np.exp(-0.02), rel=1e-12)
    assert float(curve(1.5)) == pytest.approx(100.0 * np.exp(-0.04), rel=1e-12)
    assert float(curve(1.25)) == pytest.approx(100.0 * np.exp(-0.02), rel=1e-12)
    # inside the second interval the seasonal curve sits above the log-linear one before its ex-date and below it after
    assert float(curve(1.25)) > float(fwd(1.25))
    assert float(curve(1.75)) < float(fwd(1.75))


def test_shifted_seasonal_curve_is_exact_and_scale_length_is_checked():
    disc, fwd = synthetic_curves()
    clock = SeasonalCarry(np.array([0.0, 0.3, 0.3, 3.0]), np.array([0.0, 0.0, 0.01, 0.05]))
    curve = ForwardCurve(fwd.spot, fwd.times, fwd.fwds, clock)
    T = np.linspace(0.0, 6.0, 601)
    assert curve.shifted(-0.002)(T) == pytest.approx(curve(T) * np.exp(-0.002 * T), rel=1e-12)
    with pytest.raises(ValueError):
        ForwardCurve(fwd.spot, fwd.times, fwd.fwds, SeasonalCarry(clock.times, clock.values, np.ones(3)))


# Calendar and readers


def test_fexd_calendar():
    assert [dv.december_expiry(y) for y in (2015, 2025, 2026, 2027, 2029, 2035)] == [
        date(2015, 12, 18),
        date(2025, 12, 19),
        date(2026, 12, 18),
        date(2027, 12, 17),
        date(2029, 12, 21),
        date(2035, 12, 21),
    ]
    assert dv.third_friday(2027, 3) == date(2027, 3, 19)
    assert dv.shift_years(date(2028, 2, 29), -1) == date(2027, 2, 28)
    assert dv.pillar_dates(FROZEN, dv.year_fraction(FROZEN, [date(2027, 6, 18), date(2035, 12, 21)])) == [date(2027, 6, 18), date(2035, 12, 21)]


def test_points_reader_ignores_rows_after_the_valuation_date_and_refuses_a_stale_file(tmp_path):
    pts = synthetic_points()
    path = write_points(tmp_path / "sx5e_dividend_points.csv", pts, extra={"2026-10-26": float(pts.iloc[-1]) + 5.0, "2026-11-02": float(pts.iloc[-1]) + 9.0})
    cut, info = dv.dividend_points_until(FROZEN, path)
    assert cut.index[-1] == pd.Timestamp(FROZEN) and info["rows_after_valuation_date_ignored"] == 2
    assert float(cut.iloc[-1]) == float(pts.iloc[-1])
    with pytest.raises(ValueError, match="before the valuation date"):
        dv.dividend_points_until(FROZEN + timedelta(days=dv.MAX_POINTS_LAG_DAYS + 1), write_points(tmp_path / "p2.csv", pts))


def test_settlement_readers_use_the_valuation_date_only(tmp_path):
    fexd = tmp_path / "fexd_settlements.csv"
    pd.DataFrame(
        {"date": ["2026-10-22", "2026-10-23", "2026-10-23", "2026-10-26"], "maturity": ["2026-12-18", "2026-12-18", "2027-12-17", "2026-12-18"], "settle": [170.0, 172.3, 187.8, 999.0]}
    ).to_csv(fexd, index=False)
    rows, info = dv.fexd_on(FROZEN, fexd)
    assert rows["settle"].tolist() == [172.3, 187.8] and info["rows_after_valuation_date_ignored"] == 1
    with pytest.raises(ValueError, match="no settlement dated"):
        dv.fexd_on(date(2026, 10, 21), fexd)
    with pytest.raises(FileNotFoundError):
        dv.fexd_on(FROZEN, tmp_path / "missing.csv")


def test_fesx_check_compares_common_expiries_on_the_valuation_date_only(tmp_path):
    val = date(2026, 1, 2)
    t = dv.year_fraction(val, [date(2026, 3, 20), date(2026, 6, 19), date(2026, 9, 18)])
    fwd = ForwardCurve(5000.0, t, np.array([5010.0, 4990.0, 5005.0]))
    path = tmp_path / "fesx_settlements.csv"
    pd.DataFrame(
        {
            "date": ["2026-01-02", "2026-01-02", "2026-01-02", "2026-01-05"],
            "maturity": ["2026-03-20", "2026-06-19", "2026-12-18", "2026-03-20"],
            "settle": [5011.0, 4989.5, 5100.0, 9000.0],
        }
    ).to_csv(path, index=False)
    out = dv.fesx_minus_parity(val, fwd, path)
    assert out["by_expiry"] == pytest.approx({"2026-03-20": 1.0, "2026-06-19": -0.5})
    assert out["max_abs"] == pytest.approx(1.0) and out["n_common"] == 2 and out["inputs"]["rows_after_valuation_date_ignored"] == 1


# Historical season and schedule


def test_historical_season_and_quarterly_reading_on_a_known_profile():
    season = dv.HistoricalSeason.from_points(synthetic_points())
    assert season.years == tuple(range(2016, 2026))
    s = season.share_on(FROZEN, 2026)
    assert s["mean"] == pytest.approx(0.9) and s["sd"] == pytest.approx(0.0, abs=1e-12)
    q = dv.quarterly_reading(season, 2025)
    assert q["ytd_points"] == pytest.approx([10.0, 80.0, 90.0, 100.0])


def test_schedule_splits_the_years_and_reproduces_every_contract(synthetic_schedule):
    s = synthetic_schedule
    assert [y.year for y in s.years] == [2026, 2027, 2028, 2029]
    cur = s.year(2026)
    assert cur.realised == pytest.approx(90.0) and cur.unpaid == pytest.approx(12.0)
    assert cur.ex_dates == (date(2026, 11, 2),) and cur.points == pytest.approx([12.0])  # the remaining season, after the valuation date
    y27 = s.year(2027)
    assert y27.split == "fexd_quarterly"
    flows = dict(zip(y27.ex_dates, y27.points))
    assert flows == pytest.approx({date(2027, 3, 1): 12.0, date(2027, 5, 2): 73.0, date(2027, 7, 1): 10.0, date(2027, 11, 2): 15.0})
    y28 = s.year(2028)
    assert y28.split == "historical_profile"
    assert dict(zip(y28.ex_dates, y28.points)) == pytest.approx({date(2028, 3, 1): 11.5, date(2028, 5, 2): 80.5, date(2028, 7, 1): 11.5, date(2028, 11, 2): 11.5})
    for y in s.years:
        assert float(y.points.sum()) == pytest.approx(y.unpaid, rel=1e-12) and float(y.weights.sum()) == pytest.approx(1.0, rel=1e-12)
    assert np.all(np.diff(s.flow_times) > 0) and s.flow_times[0] > 0


def test_schedule_falls_back_on_inconsistent_quarterlies_and_refuses_a_settlement_below_the_realised_points():
    pts = synthetic_points()
    fx = synthetic_fexd(90.0)
    bad = fx.copy()
    bad.loc[bad["maturity"] == pd.Timestamp("2027-06-18"), "settle"] = 130.0  # above the December contract
    s = dv.build_schedule(FROZEN, 6000.0, bad, pts)
    assert s.year(2027).split == "historical_profile" and s.year(2027).notes
    rounding = fx.copy()
    rounding.loc[rounding["maturity"] == pd.Timestamp("2026-12-18"), "settle"] = 89.8
    assert dv.build_schedule(FROZEN, 6000.0, rounding, pts).year(2026).unpaid == 0.0
    below = fx.copy()
    below.loc[below["maturity"] == pd.Timestamp("2026-12-18"), "settle"] = 80.0
    with pytest.raises(ValueError, match="below"):
        dv.build_schedule(FROZEN, 6000.0, below, pts)
    gap = fx[fx["maturity"] != pd.Timestamp("2028-12-15")]
    with pytest.raises(ValueError, match="not consecutive"):
        dv.build_schedule(FROZEN, 6000.0, gap, pts)
    with pytest.raises(ValueError, match="cut at the valuation date"):
        dv.build_schedule(date(2026, 10, 20), 6000.0, fx, pts)


def test_q_div_is_the_cash_dividend_yield(synthetic_schedule):
    disc, _ = synthetic_curves()
    s = synthetic_schedule
    T = np.array([0.01, 0.2, 1.0, 2.5, 3.1])
    pv = np.array([sum(p * float(disc(t)) for t, p in zip(s.flow_times, s.flow_points) if t <= x) for x in T])
    assert s.q_cum(disc, T) == pytest.approx(-np.log(1.0 - pv / s.spot), rel=1e-12, abs=1e-15)
    end = s.end_time
    assert float(s.q_cum(disc, end + 2.0)) == pytest.approx(float(s.q_cum(disc, end)) + 2.0 * s.tail_yield(disc), rel=1e-12)


def test_dividends_split_is_discrete_dividends_with_linear_repo(synthetic_schedule):
    disc, fwd = synthetic_curves()
    s = synthetic_schedule
    curve = dv.seasonal_forward(fwd, disc, s, "dividends")
    T = np.linspace(0.01, float(fwd.times[-1]), 777)
    repo_cum = dv.implied_repo(disc, fwd, s, T) * T
    expected = fwd.spot * np.exp(-np.log(disc(T)) - repo_cum - s.q_cum(disc, T))
    assert curve(T) == pytest.approx(expected, rel=1e-12)
    whole = dv.seasonal_forward(fwd, disc, s, "whole_carry")
    assert np.max(np.abs(whole(fwd.times) / fwd(fwd.times) - 1.0)) <= 1e-10
    with pytest.raises(ValueError):
        dv.seasonal_forward(curve, disc, s)


def test_whole_carry_split_moves_the_parity_carry_with_the_clock(synthetic_schedule):
    disc, fwd = synthetic_curves()
    s = synthetic_schedule
    curve = dv.seasonal_forward(fwd, disc, s, "whole_carry")
    nodes = np.concatenate([[0.0], fwd.times])
    q_par = np.concatenate([[0.0], dv.parity_carry(disc, fwd, fwd.times)])
    clock = SeasonalCarry(*s.clock_knots(disc))
    for i in range(1, nodes.size):
        a, b = nodes[i - 1], nodes[i]
        dc = float(clock.clock(b) - clock.clock(a))
        if dc <= dv.CLOCK_EPS:
            continue
        T = np.linspace(a, b, 9)[1:-1]
        share = (clock.clock(T) - clock.clock(a)) / dc
        expected = np.log(fwd.spot) - np.log(disc(T)) - (q_par[i - 1] + share * (q_par[i] - q_par[i - 1]))
        assert np.log(curve(T)) == pytest.approx(expected, rel=1e-12)


def test_a_bump_of_one_year_moves_the_forward_only_after_its_ex_dates(synthetic_schedule):
    """+1 point on FEXD year Y changes F(T) only for T on or after the first ex-date of Y's flows."""
    disc, fwd = synthetic_curves()
    s = synthetic_schedule
    for year in (2026, 2027, 2028):
        bumped = s.bumped(year, 1.0)
        assert bumped.year(year).unpaid == pytest.approx(s.year(year).unpaid + 1.0)
        curve = dv.dividend_shift_forward(fwd, disc, s, bumped)
        y = s.year(year)
        first = float(dv.year_fraction(FROZEN, y.ex_dates[0]))
        last = float(dv.year_fraction(FROZEN, y.ex_dates[-1]))
        before = np.linspace(0.0, first - 1e-9, 400)
        after = np.linspace(last, float(fwd.times[-1]), 400)
        assert np.max(np.abs(curve(before) / fwd(before) - 1.0)) <= 1e-12
        assert np.all(curve(after) < fwd(after))
        dq = bumped.q_cum(disc, after) - s.q_cum(disc, after)
        assert curve(after) == pytest.approx(fwd(after) * np.exp(-dq), rel=1e-12)
        # first order: one point of dividends lowers the forward by about one point carried to T
        T = last + 0.01
        drop = float(fwd(T) - curve(T))
        pv_point = sum(w * float(disc(t)) for t, w in zip(dv.year_fraction(FROZEN, list(y.ex_dates)), y.weights))
        assert drop == pytest.approx(pv_point * float(fwd(T)) / (s.spot - float(s._pv_cumulative(disc)[1][np.searchsorted(s.flow_times, T, "right") - 1])), rel=1e-6)
    with pytest.raises(ValueError):
        s.bumped(2026, -100.0)


# Decrement index


@pytest.fixture(scope="module")
def frozen_market_and_schedule() -> tuple[MarketSnapshot, dv.DividendSchedule]:
    from autocall.market import load_market

    if not (DATA_PROCESSED / "market_20261023.json").exists():
        pytest.skip("processed snapshot of 2026-10-23 absent")
    market = load_market(FROZEN)
    try:
        pts, _ = dv.dividend_points_until(FROZEN)
        fx, _ = dv.fexd_on(FROZEN)
    except (OSError, ValueError) as exc:
        pytest.skip(f"processed dividend files unusable for {FROZEN}: {exc}")
    return market, dv.build_schedule(FROZEN, market.spot, fx, pts)


def test_processed_schedule_reads_nothing_after_the_valuation_date(frozen_market_and_schedule):
    _, s = frozen_market_and_schedule
    raw = pd.read_csv(dv.DIVIDEND_POINTS_FILE)
    raw["date"] = pd.to_datetime(raw["date"])
    upto = raw[raw["date"] <= pd.Timestamp(FROZEN)]
    base = upto[upto["date"] <= pd.Timestamp(dv.december_expiry(FROZEN.year - 1))]["dividend_points"].iloc[-1]
    cur = s.year(FROZEN.year)
    assert cur.realised == pytest.approx(float(upto["dividend_points"].iloc[-1] - base), abs=1e-9)
    _, info = dv.dividend_points_until(FROZEN)
    assert info["rows_after_valuation_date_ignored"] == int((raw["date"] > pd.Timestamp(FROZEN)).sum())
    assert info["last_row_used"] <= FROZEN.isoformat()
    assert min(d for y in s.years for d in y.ex_dates) > FROZEN
    for y in s.years:
        assert float(y.points.sum()) == pytest.approx(y.unpaid, rel=1e-12)
        assert y.fexd_settle == pytest.approx(y.realised + y.unpaid, abs=1e-9)


def test_seasonal_forward_on_the_processed_snapshot_keeps_the_pillars(frozen_market_and_schedule):
    market, s = frozen_market_and_schedule
    for split in dv.SPLITS:
        curve = dv.seasonal_forward(market.forward, market.discount, s, split)
        assert np.max(np.abs(curve(market.forward.times) / market.forward.fwds - 1.0)) <= 1e-10
    T = np.linspace(0.05, 9.0, 300)
    repo = dv.implied_repo(market.discount, market.forward, s, T)
    q_par = implied_div_yield(market.discount, market.forward, T)
    assert np.all(np.isfinite(repo))
    at = market.forward.times
    assert dv.implied_repo(market.discount, market.forward, s, at) == pytest.approx(implied_div_yield(market.discount, market.forward, at) - s.q_div(market.discount, at), rel=1e-9, abs=1e-12)
    assert q_par.shape == repo.shape


def test_decrement_forward_formula_and_its_dividend_invariance(frozen_market_and_schedule):
    market, s = frozen_market_and_schedule
    t = market.forward.times
    q = s.q_cum(market.discount, t)
    f = dv.decrement_forward(market, q)
    repo = dv.parity_carry(market.discount, market.forward, t) - q
    assert f.fwds / market.spot == pytest.approx(np.exp(-np.log(market.discount(t)) - repo - 0.05 * t), rel=1e-13)
    assert f.fwds / market.forward.fwds == pytest.approx(np.exp(q - 0.05 * t), rel=1e-12)  # = price forward x reinvested dividends x decrement
    d = 0.001  # dividends +10 bp at fixed repo: the parity forward falls, the decrement forward does not
    g = dv.decrement_forward(market.bumped(div_shift=d), q + d * t)
    assert g.fwds == pytest.approx(f.fwds, rel=1e-12)
    m = dv.decrement_market(market, s)
    assert m.surface is market.surface and m.local_vol_model is market.local_vol_model and m.quotes is None
    assert m.discount is market.discount and m.spot == market.spot


def test_decrement_equal_to_q_div_reproduces_the_price_index_coupon(frozen_market_and_schedule):
    """Repo + decrement = q_div + repo = q_parity gives back the price-index note (within MC precision, paired SE)."""
    market, s = frozen_market_and_schedule
    cons = dv.decrement_market(market, s, deduction=lambda T: s.q_cum(market.discount, T))
    obs = BASE_SPEC.obs_times()
    assert cons.fwd(obs) == pytest.approx(market.fwd(obs), rel=1e-12)
    res = {}
    for name, m in (("base", market), ("cons", cons), ("dec", dv.decrement_market(market, s))):
        perf = simulate_perf(m, BASE_SPEC, mc=SMALL_MC)
        res[name] = note_statistics(perf, BASE_SPEC, discount_factors(m, BASE_SPEC), True)
    (b, vb), (c, vc), (d, vd) = res["base"], res["cons"], res["dec"]
    se = mc_estimate(vc.influence - vb.influence, True)[1]
    assert abs(c["coupon"] - b["coupon"]) <= max(2.0 * se, 1e-3 * b["coupon_se"])
    paired_se = mc_estimate(vd.influence - vb.influence, True)[1]
    assert 0.0 < paired_se < d["coupon_se"]  # the decrement coupon carries a paired SE far below its own SE
    assert d["coupon"] > b["coupon"]  # a 5% decrement above the dividend yield lowers the forward: higher coupon (holds on this snapshot: 5% > q_div)


def test_dividend_bumped_market_shares_the_local_vol_and_moves_only_the_forward(frozen_market_and_schedule):
    market, s = frozen_market_and_schedule
    y = s.years[1]
    m = dv.dividend_bumped_market(market, s, y.year, 1.0)
    first = float(dv.year_fraction(FROZEN, y.ex_dates[0]))
    T = np.linspace(0.0, first - 1e-9, 200)
    assert np.max(np.abs(m.fwd(T) / market.fwd(T) - 1.0)) <= 1e-12
    assert m.local_vol_model is market.local_vol_model and m.discount is market.discount
    after = float(dv.year_fraction(FROZEN, y.ex_dates[-1]))
    assert float(m.fwd(after)) < float(market.fwd(after))


def test_script_path_indicators_equal_note_statistics():
    """The per-path loss and life vectors of run_dividends.py (paired SEs of differences) are note_statistics' own."""
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_dividends_under_test", root / "scripts" / "run_dividends.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(11)
    z = rng.standard_normal((2_000, BASE_SPEC.n_obs)).cumsum(axis=1)
    perf = np.exp(0.25 * np.concatenate([z, -z]))  # antithetic layout, losses, calls and maturities all present
    df = np.exp(-0.02 * BASE_SPEC.obs_times())
    stats, _ = note_statistics(perf, BASE_SPEC, df, True)
    assert 0.0 < stats["p_loss"] < 1.0 and BASE_SPEC.obs_times()[0] < stats["expected_life"] < BASE_SPEC.obs_times()[-1]
    assert mc_estimate(mod._loss(perf, None), True)[0] == stats["p_loss"]
    assert mc_estimate(mod._life(perf), True)[0] == stats["expected_life"]
    assert mc_estimate(mod._loss(perf, None), True)[1] == stats["p_loss_se"]
    assert mc_estimate(mod._life(perf), True)[1] == stats["expected_life_se"]




def test_dividends_metrics_file_is_consistent():
    path = METRICS / "dividends.json"
    if not path.exists():
        pytest.skip("results/metrics/dividends.json not written yet (scripts/run_dividends.py)")
    import json

    d = json.loads(path.read_text())
    for key in ("valuation_date", "settings", "assumptions", "generated_by", "inputs", "consistency_checks", "timings_seconds"):
        assert key in d, key
    assert d["generated_by"] == "scripts/run_dividends.py"
    for key in ("dividend_points", "fexd"):
        info = d["inputs"].get(key, {})
        if info.get("computed", True):
            assert info.get("last_row_used", info.get("date", "")) <= d["valuation_date"]
    fesx = d["fesx_minus_parity_points"]
    if fesx is None:
        assert d["fesx_minus_parity_points_reason"]
    else:
        assert fesx["max_abs"] == pytest.approx(max(abs(v) for v in fesx["by_expiry"].values()))
    if not d["schedule"].get("computed", False):
        assert d["schedule"]["reason"]
        for block in ("seasonal_forward", "decrement", "dividend_exposure_by_contract"):
            assert d[block]["computed"] is False and d[block]["reason"]
        return
    for y in d["schedule"]["by_year"]:
        assert y["fexd_settle"] == pytest.approx(y["realised_to_valuation_date"] + y["unpaid"], abs=1e-9)
    ts = d["term_structure"]
    for r in ts["by_pillar"]:
        assert r["implied_repo"] == pytest.approx(r["q_parity"] - r["q_div"], rel=1e-12, abs=1e-15)
    for r in ts["at_years"]:
        if "q_parity_minus_q_div" in r:
            assert r["q_parity_minus_q_div"] == pytest.approx(r["q_parity"] - r["q_div"], rel=1e-12, abs=1e-15)
    if "path_indicators_match_note_statistics" in d["consistency_checks"]:
        assert d["consistency_checks"]["path_indicators_match_note_statistics"] is True
    sf = d["seasonal_forward"]
    assert sf["default"] == "log_linear" and sf["pillar_check"]["passed"] is True
    for split in ("whole_carry", "dividends"):
        e = sf["coupon_effect"][split]
        assert e["paired_se_bp"] > 0 and e["coupon_bp"] == pytest.approx(1e4 * (e["coupon"] - d["decrement"]["base_price_index"]["coupon"]), rel=1e-9, abs=1e-9)
    dec = d["decrement"]
    assert dec["consistency"]["reproduces_price_index_coupon"] is True
    assert dec["coupon_minus_base_paired_se_bp"] > 0
    assert dec["coupon_minus_base_bp"] == pytest.approx(1e4 * (dec["coupon"] - dec["base_price_index"]["coupon"]), rel=1e-9)
    ex = d["dividend_exposure_by_contract"]
    for block in (ex, ex["one_point_bumps"]):
        rows = block["by_contract"]
        assert block["sum_contracts_all"] == pytest.approx(sum(r["contracts"] for r in rows), rel=1e-9)
        eq = sum(r["contracts"] * r["years_of_note_horizon_in_period"] for r in rows)
        assert block["parallel_equivalent_contracts"] == pytest.approx(eq, rel=1e-9)
        rel = block["parallel_equivalent_contracts"] / block["parallel_strip_contracts_total_same_paths"] - 1.0
        assert block["relative_difference_vs_parallel_strip"] == pytest.approx(rel, rel=1e-9, abs=1e-12)
        assert block["within_10pct"] is (abs(rel) <= block["tolerance"])
        for r in rows:
            assert r["contracts"] == pytest.approx(-r["bank_eur_per_point"] / 100.0, rel=1e-12)
    assert d["consistency_checks"]["per_contract_within_10pct_of_parallel_strip"] is ex["within_10pct"]
    if os.environ.get("AUTOCALL_REFRESH_GATE") != "1":
        assert d["consistency_checks"]["base_coupon_vs_sensitivity_json"].get("bit_identical", True) is True
