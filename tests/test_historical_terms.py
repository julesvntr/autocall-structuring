"""Historical-terms backtest: proxy construction, coupon solve, per-launch cash flows, metrics keys. No network, no data files."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autocall.analysis import historical_terms as H
from autocall.analysis.pricer import PricingSettings, price
from autocall.backtest.backtest import run_backtest
from autocall.product import AutocallSpec

SPEC = AutocallSpec()  # 5y, annual, trigger 100%, coupon barrier 80%, memory, protection 60%
OBS = SPEC.obs_times()


def weekdays(start: str, end: str) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end)


def years_from(idx: pd.DatetimeIndex) -> np.ndarray:
    return (idx - idx[0]).days.to_numpy() / 365.0


class FlatMarket:
    """Stand-in for MarketSnapshot with flat rate, dividend yield and vol."""

    def __init__(self, spot=1.0, rate=0.03, div=0.02, vol=0.22):
        self.spot, self.rate, self.div, self.vol = spot, rate, div, vol
        self.valuation_date = date(2026, 10, 23)
        self.surface = SimpleNamespace(implied_vol=lambda k, T: np.full(np.shape(k), self.vol))

    def df(self, T):
        return np.exp(-self.rate * np.asarray(T, dtype=float))

    def fwd(self, T):
        return self.spot * np.exp((self.rate - self.div) * np.asarray(T, dtype=float))


def test_vol_proxy_fallback_order_and_source():
    dates = pd.DatetimeIndex(["2010-01-04", "2010-01-05", "2010-01-06", "2010-01-07", "2010-01-08"])
    v = pd.DataFrame(
        {
            "V2TX": [20.0, 21.0, 22.0, 23.0, 24.0],
            "V6I4": [25.0, 26.0, 27.0, np.nan, 0.0],  # 0.0 is not a vol: skipped
            "V6I6": [30.0, 31.0, np.nan, np.nan, np.nan],
            "V6I8": [35.0, np.nan, np.nan, np.nan, np.nan],
        },
        index=dates,
    )
    out = H.vol_proxy(v, dates.append(pd.DatetimeIndex(["2010-01-11"])))  # last date absent from the frame
    np.testing.assert_allclose(out["sigma"].to_numpy()[:5], [0.35, 0.31, 0.27, 0.23, 0.24])
    assert out["vol_source"].tolist()[:5] == ["V6I8", "V6I6", "V6I4", "V2TX", "V2TX"]
    assert np.isnan(out["sigma"].iloc[5]) and pd.isna(out["vol_source"].iloc[5])


def test_vol_proxy_requires_the_fallback_columns():
    v = pd.DataFrame({"V2TX": [20.0]}, index=pd.DatetimeIndex(["2010-01-04"]))
    with pytest.raises(ValueError, match="lacks column"):
        H.vol_proxy(v, v.index)


def spiky_vstoxx() -> pd.DataFrame:
    """Nine days: V6I8 spikes alone on day 5 (bad print) and together with the 6M index on day 8 (crisis)."""
    idx = weekdays("2010-01-04", "2010-01-14")
    v = pd.DataFrame({c: np.nan for c in ("V2TX", "V6I3", "V6I4", "V6I5", "V6I6", "V6I7", "V6I8")}, index=idx, dtype=float)
    v["V2TX"] = 18.0
    v["V6I4"] = 19.0
    v["V6I6"] = 22.0
    v["V6I8"] = 24.0
    v.iloc[4, v.columns.get_loc("V6I8")] = 40.0  # isolated one-day spike: 6M index flat
    v.iloc[7, v.columns.get_loc("V6I8")] = 31.0  # genuine shock: every tenor moves
    v.iloc[7, v.columns.get_loc("V6I4")] = 27.0
    v.iloc[7, v.columns.get_loc("V2TX")] = 30.0
    return v


def test_vol_proxy_rejects_a_one_day_spike_not_shared_by_the_6m_index_and_records_it():
    v = spiky_vstoxx()
    out = H.vol_proxy(v, v.index)
    assert out["vol_source"].iloc[4] == "V6I6" and out["sigma"].iloc[4] == pytest.approx(0.22)
    assert out["vol_rejected"].iloc[4] == "V6I8=40.00"
    assert out["vol_source"].iloc[7] == "V6I8" and out["sigma"].iloc[7] == pytest.approx(0.31)  # shared move: kept
    assert out["vol_rejected"].drop(out.index[4]).isna().all()
    flags = H.flag_vol_spikes(v)
    assert flags["V6I8"].sum() == 1 and bool(flags["V6I8"].iloc[4]) and not flags[["V6I6", "V6I4", "V2TX"]].to_numpy().any()
    raw = H.vol_proxy(v, v.index, screen=False)  # the published value, when asked for
    assert raw["sigma"].iloc[4] == pytest.approx(0.40) and raw["vol_rejected"].isna().all()


def test_vol_spike_screen_needs_both_neighbours_and_a_reference():
    v = spiky_vstoxx()
    v.iloc[0, v.columns.get_loc("V6I8")] = 40.0  # first value: no previous print, cannot be a spike
    v.iloc[-1, v.columns.get_loc("V6I8")] = 40.0  # last value: no next print (the live refresh case)
    flags = H.flag_vol_spikes(v)
    assert not flags["V6I8"].iloc[0] and not flags["V6I8"].iloc[-1] and flags["V6I8"].iloc[4]
    v["V6I4"] = np.nan  # no reference published at all: nothing is flagged
    assert not H.flag_vol_spikes(v)["V6I8"].any()
    # a spike across an unpublished day uses the previous / next published values
    v = spiky_vstoxx()
    v.iloc[3, v.columns.get_loc("V6I8")] = np.nan
    assert H.flag_vol_spikes(v)["V6I8"].iloc[4]


def test_vol_tenor_inconsistencies_lists_episodes_without_changing_the_proxy():
    idx = weekdays("2010-01-04", "2010-02-12")
    v = pd.DataFrame({"V6I8": 25.0, "V6I7": 25.5}, index=idx)
    v.loc[idx[5:12], "V6I8"] = 17.0  # seven dates, 8.5 points below the 18M index
    v.loc[idx[20], "V6I8"] = 32.0  # one date 6.5 points above
    frame = pd.DataFrame({"vol_source": "V6I8", "sigma": v["V6I8"] / 100.0}, index=idx)
    frame.loc[idx[20], "vol_source"] = "V6I6"  # that date does not use V6I8: not listed
    out = H.vol_tenor_inconsistencies(frame, v)
    assert out["n_dates"] == 7 and out["share_of_launches"] == pytest.approx(7 / len(idx))
    assert len(out["episodes"]) == 1
    ep = out["episodes"][0]
    assert (ep["start"], ep["end"], ep["n_dates"]) == (idx[5].date().isoformat(), idx[11].date().isoformat(), 7)
    assert ep["mean_gap_vol_points"] == pytest.approx(-8.5) and ep["extreme_gap_vol_points"] == pytest.approx(-8.5)


def test_dividend_yield_from_net_return_vs_price_index_recovers_the_yield():
    idx = weekdays("2000-01-03", "2003-12-31")
    t = years_from(idx)
    q = 0.031
    sx5e = pd.Series(100.0 * np.exp(0.05 * t + 0.1 * np.sin(7.0 * t)), index=idx)
    sx5t = sx5e * np.exp(q * t)  # total return = price return + continuous dividend yield q
    dates = idx[idx >= "2001-01-15"]
    out = H.dividend_yield_proxy(dates, sx5e, sx5t)
    np.testing.assert_allclose(out["q"].to_numpy(), q, rtol=0, atol=1e-10)
    assert (out["q_source"] == "sx5t_vs_sx5e").all()


def test_dividend_yield_first_year_has_no_anniversary_then_uses_the_constant():
    idx = weekdays("2000-01-03", "2001-12-31")
    sx5e = pd.Series(100.0, index=idx)
    sx5t = sx5e * np.exp(0.03 * years_from(idx))
    early = idx[idx < "2000-12-20"]
    out = H.dividend_yield_proxy(early, sx5e, sx5t)
    assert out["q"].isna().all() and (out["q_source"].isna()).all()
    out = H.dividend_yield_proxy(early, sx5e, sx5t, fallback_q=0.0226)
    np.testing.assert_allclose(out["q"].to_numpy(), 0.0226)
    assert (out["q_source"] == "constant").all()


def test_dividend_yield_from_dividend_points():
    idx = weekdays("2016-01-04", "2019-12-31")
    sx5e = pd.Series(100.0, index=idx)  # flat index level: (DP_d - DP_d1) / level / tau is exactly the slope / level
    dp = pd.Series(3.0 * years_from(idx), index=idx)  # cumulative points growing 3 points per year
    dates = idx[idx >= "2017-01-16"]
    out = H.dividend_yield_proxy(dates, sx5e, None, dp)
    np.testing.assert_allclose(out["q"].to_numpy(), 0.03, rtol=0, atol=1e-10)
    assert (out["q_source"] == "dividend_points").all()


def test_dividend_yield_fallback_order_net_return_then_points_then_constant():
    idx = weekdays("2010-01-04", "2019-12-31")
    t = years_from(idx)
    sx5e = pd.Series(100.0 * np.exp(0.02 * t), index=idx)
    sx5t = (sx5e * np.exp(0.03 * t))[idx <= "2014-12-31"]  # total-return index stops at the end of 2014
    dp = pd.Series(np.where(idx >= "2016-06-01", 4.0 * (t - t[idx >= "2016-06-01"][0]), np.nan), index=idx).dropna()  # points start mid-2016
    dates = pd.DatetimeIndex(["2012-06-15", "2014-12-30", "2015-06-15", "2016-12-15", "2017-09-15", "2019-06-14"])
    out = H.dividend_yield_proxy(dates, sx5e, sx5t, dp, fallback_q=0.0226)
    assert out["q_source"].tolist() == ["sx5t_vs_sx5e", "sx5t_vs_sx5e", "constant", "constant", "dividend_points", "dividend_points"]
    np.testing.assert_allclose(out["q"].to_numpy()[:2], 0.03, atol=1e-10)
    np.testing.assert_allclose(out["q"].to_numpy()[2:4], 0.0226)
    # points branch: 4 points per year over a level that drifts at 2%: q = 4 / level_d0 (tau cancels exactly on a daily series)
    lvl = sx5e.reindex(dates[4:]).to_numpy()
    np.testing.assert_allclose(out["q"].to_numpy()[4:], 4.0 / lvl, rtol=2e-3)


def test_dividend_yield_uses_the_last_common_date_when_sx5t_misses_the_launch_date():
    idx = weekdays("2000-01-03", "2002-12-31")
    t = years_from(idx)
    sx5e = pd.Series(100.0 * np.exp(0.04 * t), index=idx)
    sx5t = (sx5e * np.exp(0.025 * t)).drop(pd.Timestamp("2002-06-14"))  # one missing session in SX5T
    out = H.dividend_yield_proxy(pd.DatetimeIndex(["2002-06-14"]), sx5e, sx5t)
    assert out["q_source"].iloc[0] == "sx5t_vs_sx5e"
    assert out["q"].iloc[0] == pytest.approx(0.025, abs=1e-10)


def test_zero_rates_interpolation_asof_and_staleness():
    curve = pd.DataFrame({1.0: [0.01, 0.02], 2.0: [0.015, 0.025], 5.0: [0.03, 0.04]}, index=pd.DatetimeIndex(["2010-01-04", "2010-01-11"]))
    dates = pd.DatetimeIndex(["2010-01-04", "2010-01-07", "2010-01-25", "2009-12-31"])
    rates, used, stale = H.zero_rates_at(curve, dates, [1.0, 1.5, 3.0, 5.0, 7.0])
    np.testing.assert_allclose(rates[0], [0.01, 0.0125, 0.02, 0.03, 0.03])  # linear in tenor, flat beyond 5y
    np.testing.assert_allclose(rates[1], rates[0])  # 7 Jan uses the 4 Jan curve
    assert used[0] == used[1] == pd.Timestamp("2010-01-04") and stale.tolist()[:2] == [0, 3]
    assert np.isnan(rates[2]).all() and pd.isna(used[2]) and stale[2] == -1  # 14 days stale: beyond the bound
    assert np.isnan(rates[3]).all() and pd.isna(used[3])  # before the first curve


def test_zero_rates_row_with_a_missing_tenor_is_invalid():
    curve = pd.DataFrame({1.0: [0.01], 2.0: [np.nan], 5.0: [0.03]}, index=pd.DatetimeIndex(["2010-01-04"]))
    rates, used, _ = H.zero_rates_at(curve, pd.DatetimeIndex(["2010-01-05"]), [1.0, 2.0])
    assert np.isnan(rates).all() and pd.isna(used[0])


def test_load_proxy_inputs_reads_the_processed_csv_contracts(tmp_path):
    """Processed CSV files in the formats the loader reads; SX5T and dividend points are optional."""
    dates = ["2010-01-04", "2010-01-05", "2010-01-06"]
    (tmp_path / "sx5e_history.csv").write_text("date,close,source\n" + "".join(f"{d},{3000 + i},stoxx_file\n" for i, d in enumerate(dates)))
    (tmp_path / "vstoxx_term_structure.csv").write_text(
        "date,V2TX,V6I1,V6I2,V6I3,V6I4,V6I5,V6I6,V6I7,V6I8\n2010-01-04,20.1,,21,21.5,22,22.5,23,23.5,24\n2010-01-05,20.2,20,21,21.5,22,22.5,23,23.5,\n2010-01-06,0,20,21,21.5,22,22.5,23,23.5,24.5\n"
    )
    rows = []
    for d in dates:
        for curve, shift in (("aaa", 0.0), ("all", 0.005)):
            for tenor, r in ((0.25, 0.010), (1.0, 0.012), (2.0, 0.014), (5.0, 0.020), (10.0, 0.025)):
                rows.append(f"{d},{curve},{tenor},{r + shift}\n")
    (tmp_path / "ecb_yield_curve.csv").write_text("date,curve,tenor_years,zero_rate\n" + "".join(rows))
    inp = H.load_proxy_inputs(tmp_path)
    assert inp.sx5t is None and inp.dividend_points is None
    assert isinstance(inp.vstoxx.index, pd.DatetimeIndex) and list(inp.vstoxx.columns) == list(H.VOL_TENOR_MONTHS)
    assert np.isnan(inp.vstoxx.loc["2010-01-04", "V6I1"]) and np.isnan(inp.vstoxx.loc["2010-01-05", "V6I8"]) and inp.vstoxx.loc["2010-01-06", "V2TX"] == 0.0
    assert list(inp.zero_curve.columns) == [0.25, 1.0, 2.0, 5.0, 10.0] and len(inp.zero_curve) == 3
    np.testing.assert_allclose(inp.zero_curve.loc["2010-01-05"].to_numpy(), [0.010, 0.012, 0.014, 0.020, 0.025])  # the aaa curve, not all-issuers
    assert inp.ranges()["zero_curve"]["tenors_years"] == [0.25, 1.0, 2.0, 5.0, 10.0]
    vol = H.vol_proxy(inp.vstoxx, inp.vstoxx.index)
    assert vol["vol_source"].tolist() == ["V6I8", "V6I6", "V6I8"]  # empty cell -> fallback; 0 is not a vol but V6I8 is published
    with pytest.raises(ValueError, match="no rows for curve"):
        H.load_proxy_inputs(tmp_path, curve="xyz")
    # point in time: with `until` every series stops at it, the optional ones included; rows after it are never read
    (tmp_path / "sx5t_history.csv").write_text("date,close,source\n" + "".join(f"{d},{6000 + i},yahoo\n" for i, d in enumerate(dates)))
    (tmp_path / "sx5e_dividend_points.csv").write_text("date,dividend_points\n" + "".join(f"{d},{10.0 + i}\n" for i, d in enumerate(dates)))
    whole, cut = H.load_proxy_inputs(tmp_path), H.load_proxy_inputs(tmp_path, until="2010-01-05")
    for name in ("sx5e", "vstoxx", "zero_curve", "sx5t", "dividend_points"):
        assert getattr(whole, name).index[-1] == pd.Timestamp("2010-01-06"), name
        assert getattr(cut, name).index[-1] == pd.Timestamp("2010-01-05") and len(getattr(cut, name)) == 2, name
        pd.testing.assert_frame_equal(pd.DataFrame(getattr(cut, name)), pd.DataFrame(getattr(whole, name)).iloc[:2])
    assert cut.ranges()["dividend_points"] == {"first_date": "2010-01-04", "last_date": "2010-01-05", "n_rows": 2}
    assert H.load_proxy_inputs(tmp_path, until=None).ranges() == whole.ranges()


def test_seed_for_date_is_the_yyyymmdd_integer():
    assert H.seed_for_date("2004-09-06") == 20040906
    assert H.seed_for_date(pd.Timestamp("2021-10-22")) == 20211022


def test_flat_forward_matches_the_closed_form_at_and_between_the_nodes():
    rates = np.array([0.01, 0.015, 0.02, 0.025, 0.03])
    fwd = H.flat_forward(rates, OBS, q=0.02, spot=100.0)
    np.testing.assert_allclose(fwd(OBS), 100.0 * np.exp((rates - 0.02) * OBS), rtol=1e-15)
    assert fwd(1.5) == pytest.approx(100.0 * np.exp((0.0125 - 0.02) * 1.5))
    assert fwd(0.0) == 100.0 and fwd(8.0) == pytest.approx(100.0 * np.exp((0.03 - 0.02) * 8.0))  # flat outside the nodes


def test_solve_coupon_on_proxy_equals_pricer_flat_bs_at_matching_inputs():
    """Same sampler, same seed, same curves: the two code paths must return the same coupon bit for bit."""
    r, q, sigma = 0.03, 0.02, 0.22
    mc = {"n_paths": 40_000, "seed": 123, "antithetic": True}
    mine = H.solve_coupon_on_proxy(sigma, np.full(SPEC.n_obs, r), q, SPEC, n_paths=mc["n_paths"], seed=mc["seed"], target_price=0.98)
    ref = price(FlatMarket(1.0, r, q), SPEC, PricingSettings("flat_bs", flat_sigma=sigma, target_price=0.98), mc=mc)
    assert mine["coupon"] == pytest.approx(ref["coupon"], abs=1e-14)
    assert mine["coupon_stderr"] == pytest.approx(ref["coupon_stderr"], abs=1e-14)
    assert mine["expected_life_years"] == ref["expected_life_years"]
    assert mine["end_probability"] == ref["end_probability"]
    assert 0.0 < mine["coupon"] < 0.2 and mine["coupon_stderr"] > 0.0


def test_solve_coupon_is_reproducible_and_monotone_in_vol():
    rates = np.full(SPEC.n_obs, 0.02)
    a = H.solve_coupon_on_proxy(0.20, rates, 0.03, SPEC, n_paths=20_000, seed=20080915)
    b = H.solve_coupon_on_proxy(0.20, rates, 0.03, SPEC, n_paths=20_000, seed=20080915)
    c = H.solve_coupon_on_proxy(0.35, rates, 0.03, SPEC, n_paths=20_000, seed=20080915)
    assert a["coupon"] == b["coupon"]
    assert c["coupon"] > a["coupon"] + 0.01  # a higher vol pays a much higher coupon (the investor is short the put)


def test_solve_coupon_on_proxy_rejects_wrong_rate_shape():
    with pytest.raises(ValueError, match="one value per observation"):
        H.solve_coupon_on_proxy(0.2, np.array([0.01, 0.02]), 0.02, SPEC)


@pytest.fixture(scope="module")
def prices() -> pd.Series:
    """A path with a slow rise, a crash and a drifting aftermath: called, full-redemption and loss launches."""
    idx = weekdays("2000-01-03", "2013-12-31")
    rng = np.random.default_rng(5)
    ret = 0.0002 + 0.011 * rng.standard_normal(len(idx))
    ret[(idx >= "2007-06-01") & (idx <= "2009-03-01")] -= 0.0025  # crash: pre-crisis launches survive to maturity far below 60%
    ret[idx > "2009-03-01"] -= 0.0005  # slight negative drift: later launches end called, at par or in loss by chance
    return pd.Series(100.0 * np.exp(np.cumsum(ret)), index=idx)


def test_select_launches_matches_run_backtest_censoring(prices):
    sel = H.select_launches(prices, SPEC, "2000-01-03")
    ref = run_backtest(prices, SPEC, 0.08, "2000-01-03")
    assert sel.launches.equals(pd.DatetimeIndex(ref["launch_date"]))
    assert sel.n_excluded_in_flight == ref.attrs["n_excluded_in_flight"]
    assert sel.first_excluded_launch == ref.attrs["first_excluded_launch"]
    assert sel.n_candidates == ref.attrs["n_candidate_launches"]


def test_per_launch_outcomes_equal_run_backtest_at_a_constant_coupon(prices):
    sel = H.select_launches(prices, SPEC, "2000-01-03")
    ref = run_backtest(prices, SPEC, 0.08, "2000-01-03")
    ref_fixed = run_backtest(prices, SPEC, 0.05, "2000-01-03")
    assert ref["capital_loss"].any() and ref["called"].any() and (~ref["called"] & ~ref["capital_loss"]).any()  # every outcome present
    mine = H.per_launch_outcomes(prices, SPEC, sel.launches, np.full(len(sel.launches), 0.08), fixed_coupon=0.05)
    for col in ("launch_date", "end_obs", "end_date", "maturity_date", "life_years", "called", "final_perf", "capital_loss", "loss_amount", "coupons_paid", "irr"):
        np.testing.assert_array_equal(mine[col].to_numpy(), ref[col].to_numpy(), err_msg=col)
    np.testing.assert_array_equal(mine["irr_fixed"].to_numpy(), ref_fixed["irr"].to_numpy())
    np.testing.assert_array_equal(mine["coupons_paid_fixed"].to_numpy(), ref_fixed["coupons_paid"].to_numpy())
    np.testing.assert_allclose(mine["coupon"].to_numpy(), 0.08)


def test_per_launch_outcomes_apply_each_launch_its_own_coupon(prices):
    sel = H.select_launches(prices, SPEC, "2000-01-03")
    n = len(sel.launches)
    coupons = np.linspace(0.03, 0.15, n)
    mine = H.per_launch_outcomes(prices, SPEC, sel.launches, coupons, fixed_coupon=0.08)
    units = mine["coupons_paid"].to_numpy() / coupons  # coupon periods paid, coupon-independent
    np.testing.assert_allclose(mine["coupons_paid_fixed"].to_numpy(), 0.08 * units, atol=1e-12)
    # a launch called at the first observation with its coupon paid: IRR = (1 + c)^(365 / days) - 1
    called_1 = mine[(mine["end_obs"] == 1) & (mine["coupons_paid"] > 0)]
    days = (called_1["end_date"] - called_1["launch_date"]).dt.days.to_numpy()
    np.testing.assert_allclose(called_1["irr"].to_numpy(), (1 + called_1["coupon"].to_numpy()) ** (365.0 / days) - 1, atol=1e-10)
    # for every launch the IRR is increasing in the coupon when at least one coupon was paid
    more = H.per_launch_outcomes(prices, SPEC, sel.launches, coupons + 0.01, fixed_coupon=0.08)
    paid = units > 0
    assert (more["irr"].to_numpy()[paid] > mine["irr"].to_numpy()[paid]).all()
    assert (more["irr"].to_numpy()[~paid] == mine["irr"].to_numpy()[~paid]).all()


def test_per_launch_outcomes_rejects_in_flight_or_unknown_launches(prices):
    with pytest.raises(ValueError, match="right-censor"):
        H.per_launch_outcomes(prices, SPEC, pd.DatetimeIndex(["2012-01-03"]), [0.08], 0.08)
    with pytest.raises(ValueError, match="trading date"):
        H.per_launch_outcomes(prices, SPEC, pd.DatetimeIndex(["2000-01-01"]), [0.08], 0.08)
    with pytest.raises(ValueError, match="one value per launch"):
        H.per_launch_outcomes(prices, SPEC, pd.DatetimeIndex(["2000-01-03", "2000-01-04"]), [0.08], 0.08)


@pytest.fixture(scope="module")
def synthetic_inputs(prices) -> H.ProxyInputs:
    idx = prices.index
    t = years_from(idx)
    vstoxx = pd.DataFrame({c: np.nan for c in H.VOL_FALLBACK}, index=idx, dtype=float)
    vstoxx["V6I8"] = 22.0 + 6.0 * np.sin(2.0 * t)
    vstoxx.loc[idx[(idx >= "2006-03-01") & (idx <= "2006-03-10")], "V6I8"] = np.nan  # a few days on the 12-month index
    vstoxx["V6I6"] = 24.0
    curve_idx = idx[idx >= "2004-09-06"]
    zero_curve = pd.DataFrame({1.0: 0.02, 2.0: 0.022, 5.0: 0.025, 10.0: 0.03}, index=curve_idx)
    sx5t = (prices * np.exp(0.03 * t))[idx <= "2008-12-31"]
    return H.ProxyInputs(sx5e=prices, vstoxx=vstoxx, zero_curve=zero_curve, sx5t=sx5t, dividend_points=None)


@pytest.fixture(scope="module")
def run(synthetic_inputs):
    return H.run_historical_terms(synthetic_inputs, SPEC, today_coupon=0.067, fallback_q=0.0226, launch_end="2008-12-31", n_paths=4_000)


def test_run_historical_terms_window_sources_and_frame(synthetic_inputs, run):
    frame, info = run
    assert info["first_launch"] == "2004-09-06"  # where the curve starts
    assert info["last_launch"] == "2008-12-31" and info["n_excluded_in_flight"] == 0
    assert info["vol_source_counts"] == {"V6I6": 8, "V6I8": info["n_launches"] - 8}
    assert set(info["dividend_source_counts"]) == {"sx5t_vs_sx5e"}  # SX5T covers every launch date and anniversary
    assert info["n_excluded_incomplete_proxy"] == 0 and info["fallback_q"] == 0.0226
    assert info["vol_spikes_rejected"] == [] and info["vol_tenor_inconsistencies"]["n_dates"] == 0  # no 18M column: nothing to compare
    assert frame.index.is_monotonic_increasing and frame.index.is_unique
    for col in ("sigma", "vol_source", "vol_rejected", "q", "q_source", "curve_date", "coupon", "coupon_stderr", "irr", "irr_fixed", "capital_loss", "end_obs", "seed", *H.rate_columns(SPEC)):
        assert col in frame.columns, col
    assert (frame["seed"] == [H.seed_for_date(d) for d in frame.index]).all()
    np.testing.assert_allclose(frame["q"].to_numpy(), 0.03, atol=1e-9)
    np.testing.assert_allclose(frame["r_5y"].to_numpy(), 0.025)
    # the coupon-independent columns equal run_backtest on the same launches
    ref = run_backtest(synthetic_inputs.sx5e, SPEC, 0.067, "2004-09-06", "2008-12-31")
    np.testing.assert_array_equal(frame["capital_loss"].to_numpy(), ref["capital_loss"].to_numpy())
    np.testing.assert_array_equal(frame["irr_fixed"].to_numpy(), ref["irr"].to_numpy())


def test_run_historical_terms_excludes_and_counts_dates_without_a_proxy(synthetic_inputs):
    """A launch date absent from the VSTOXX file, one with a NaN curve row: excluded, counted, listed; a rejected spike is reported."""
    idx = synthetic_inputs.sx5e.index
    vstoxx = synthetic_inputs.vstoxx.drop(pd.Timestamp("2004-12-24"))  # no row at all (24 December)
    vstoxx.loc["2005-02-01", "V6I8"] = vstoxx.loc["2005-01-31", "V6I8"] + 9.0  # bad print; V6I4 is NaN here, so no reference: used as published
    vstoxx["V6I4"] = 21.0  # publish the reference: the print becomes a one-day spike
    curve = synthetic_inputs.zero_curve.copy()
    curve.loc["2005-01-10", 5.0] = np.nan
    inputs = H.ProxyInputs(sx5e=synthetic_inputs.sx5e, vstoxx=vstoxx, zero_curve=curve, sx5t=synthetic_inputs.sx5t, dividend_points=None)
    frame, info = H.run_historical_terms(inputs, SPEC, today_coupon=0.067, fallback_q=0.0226, launch_end="2005-03-31", n_paths=2_000)
    assert info["n_excluded_incomplete_proxy"] == 2 and info["excluded_no_vol"] == 1 and info["excluded_no_curve"] == 1
    assert info["excluded_dates"] == ["2004-12-24", "2005-01-10"]
    assert pd.Timestamp("2004-12-24") not in frame.index and pd.Timestamp("2005-01-10") not in frame.index and pd.Timestamp("2005-01-11") in frame.index
    assert idx[(idx >= "2004-09-06") & (idx <= "2005-03-31")].size == info["n_launches"] + 2
    assert [s["launch_date"] for s in info["vol_spikes_rejected"]] == ["2005-02-01"]
    assert info["vol_spikes_rejected"][0]["used"].startswith("V6I6=24.00") and frame.loc["2005-02-01", "vol_source"] == "V6I6"
    assert info["vol_source_counts"]["V6I6"] == 1


def test_model_free_vol_is_the_flat_vol_on_a_flat_surface_and_above_atm_with_skew():
    flat = FlatMarket(1.0, 0.03, 0.02, vol=0.21)
    assert H.model_free_vol(flat, 2.0) == pytest.approx(0.21, abs=2e-4)
    assert H.model_free_vol(flat, 0.5) == pytest.approx(0.21, abs=2e-4)
    skewed = FlatMarket(1.0, 0.03, 0.02, vol=0.21)
    skewed.surface = SimpleNamespace(implied_vol=lambda k, T: 0.21 - 0.10 * np.asarray(k, dtype=float))  # put skew: higher vol below the forward
    mf = H.model_free_vol(skewed, 2.0)
    assert mf > 0.21 + 0.01  # the log contract loads the downside wing
    assert H.model_free_vol(skewed, 2.0, *H.MODEL_FREE_INNER_RANGE) < mf  # a shorter downside range integrates less of it


def test_summary_and_monthly_series_keys(run):
    frame, _ = run
    s = H.summarize_historical_terms(frame, SPEC, 0.067)
    assert set(s) == {"launches", "historical_coupon", "coupon_independent", "irr", "by_launch_year", "coupon_vs_irr", "drivers"}
    hc = s["historical_coupon"]
    for k in ("mean", "std", "median", "p5", "p95", "min", "max", "n", "date_of_min", "date_of_max", "today_coupon", "share_above_today", "coupon_stderr_bp", "expected_life_rn"):
        assert k in hc, k
    assert hc["n"] == len(frame) and 0.0 <= hc["share_above_today"] <= 1.0
    for k in ("historical_coupon", "fixed_today_coupon", "difference_historical_minus_fixed", "loss_launches"):
        assert k in s["irr"], k
    for k in ("mean", "median", "p5", "p95", "share_negative", "min", "max"):
        assert k in s["irr"]["historical_coupon"] and k in s["irr"]["fixed_today_coupon"], k
    years = [row["launch_year"] for row in s["by_launch_year"]]
    assert years == sorted(set(frame.index.year))
    for k in ("coupon_mean", "coupon_min", "coupon_max", "share_coupon_above_today", "irr_historical_coupon", "irr_fixed_coupon", "share_capital_loss"):
        assert k in s["by_launch_year"][0], k
    cv = s["coupon_vs_irr"]
    for k in ("pearson_coupon_vs_irr_historical", "spearman_coupon_vs_irr_historical", "pearson_coupon_vs_irr_fixed", "mean_coupon_loss_launches", "by_coupon_quartile", "reading"):
        assert k in cv, k
    assert isinstance(cv["reading"], list) and cv["reading"]
    assert -1.0 <= cv["pearson_coupon_vs_irr_historical"] <= 1.0
    dr = s["drivers"]
    for k in ("coupon_bp_per_vol_point", "coupon_bp_per_100bp_rate", "coupon_bp_per_100bp_dividend_yield", "r_squared", "correlation_coupon_vol"):
        assert k in dr, k
    assert dr["coupon_bp_per_vol_point"] > 0  # a higher vol proxy gives a higher solved coupon
    monthly = H.monthly_series(frame, SPEC)
    assert len(monthly) == len({(d.year, d.month) for d in frame.index})
    assert set(monthly[0]) >= {"launch_date", "coupon", "coupon_stderr", "sigma", "vol_source", "rate_maturity", "q", "q_source", "irr_historical_coupon", "irr_fixed_coupon", "capital_loss", "end_obs"}


def test_bias_quantification_is_consistent_when_proxy_equals_snapshot_curves():
    """Same curves on both sides: the ATM solve on the snapshot and on the proxy curves must coincide (common random numbers)."""
    market = FlatMarket(1.0, 0.03, 0.02, vol=0.20)
    b = H.bias_quantification(market, SPEC, sigma_proxy_today=0.25, proxy_rates_today=np.full(SPEC.n_obs, 0.03), q_proxy_today=0.02, pricing_metrics=None, n_paths=20_000, seed=9)
    assert b["flat_bs_5y_atm_on_snapshot_curves"]["coupon"] == b["flat_bs_5y_atm_on_proxy_curves"]["coupon"]
    assert b["effects_bp"]["rate_and_dividend_proxy_at_atm_vol"] == 0.0
    assert b["effects_bp"]["vol_level_proxy_minus_atm_on_snapshot_curves"] > 0  # 25% vol against 20%
    assert b["effects_bp"]["no_skew_at_atm_vol"] is None and b["local_vol"]["coupon_quoted"] is None  # no pricing.json given
    assert b["today"]["proxy_minus_parity_zero_5y_bp"] == pytest.approx(0.0) and b["today"]["proxy_minus_implied_dividend_yield_bp"] == pytest.approx(0.0, abs=1e-6)
    assert b["today"]["model_free_vol_2y_from_surface"] == pytest.approx(0.20, abs=2e-4) and b["today"]["proxy_tenor_years"] == 2.0  # flat surface: no skew to embed
    assert b["today"]["model_free_vol_2y_from_surface_strikes_22_to_272pct"] == pytest.approx(0.20, abs=2e-4)
    assert b["today"]["model_free_minus_atm_forward_vol_2y_vol_points"] == pytest.approx(0.0, abs=0.02)
    assert any("outside that bracket" in s for s in b["statement"])  # 25% proxy against a flat 20% surface
    assert isinstance(b["statement"], list) and b["statement"]


def _coupon_irr_frame(loss_years: tuple[int, ...] = (2005,)) -> pd.DataFrame:
    """Synthetic per-launch frame shaped like the real one: called launches return their coupon, losses in mid-coupon years.
    Two low-coupon years (5%), one mid year (7.5%) and one high year (14%); every other launch of each `loss_years` year ends with a capital loss (IRR -10% whatever the coupon).
    """
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2003-01-01", "2006-12-31")
    year = idx.year.to_numpy()
    level = np.select([year <= 2004, year == 2005], [0.05, 0.075], 0.14)
    coupon = level + rng.uniform(-0.004, 0.004, idx.size)
    loss = np.isin(year, loss_years) & (np.arange(idx.size) % 2 == 0)
    irr_fixed = np.where(loss, -0.10, np.where(year == 2006, 0.066, 0.067))
    return pd.DataFrame(
        {"coupon": coupon, "irr": np.where(loss, -0.10, coupon), "irr_fixed": irr_fixed, "capital_loss": loss, "called": ~loss, "sigma": 2.5 * coupon},
        index=pd.DatetimeIndex(idx, name="launch_date"),
    )


def test_coupon_vs_irr_reading_calls_the_coupon_irr_correlation_mechanical_and_measures_the_path_at_the_fixed_coupon():
    frame = _coupon_irr_frame()
    cv = H.coupon_vs_irr(frame, 0.067, independent_windows=0.8)
    r = cv["reading"]
    assert cv["pearson_coupon_vs_irr_historical_called_launches"] == pytest.approx(1.0)  # IRR = coupon on every called launch
    assert "largely mechanical" in r[0] and "+1.00 between coupon and IRR over the called launches" in r[0]
    assert f"{100 * frame['called'].mean():.1f}% of the launches were called" in r[0]
    assert "higher coupon ended on average with a higher IRR" not in " ".join(r)  # a purely mechanical reading
    assert r[1].startswith("The non-mechanical measure replays today's coupon (6.70%)")
    assert f"Pearson {cv['pearson_coupon_vs_irr_fixed']:+.2f}" in r[1] and f"Spearman {cv['spearman_coupon_vs_irr_fixed']:+.2f}" in r[1]
    v = [x["irr_mean_fixed_coupon"] for x in cv["by_coupon_quartile"]]
    assert all(f"{100 * x:.2f}%" in r[1] for x in v) and f"(all launches {100 * frame['irr_fixed'].mean():.2f}%)" in r[1]
    steps = np.diff(v)
    trend = -1 if (steps < 0).all() else 1 if (steps > 0).all() else 0
    assert H._path_conclusion(cv["pearson_coupon_vs_irr_fixed"], cv["spearman_coupon_vs_irr_fixed"], trend) in r[1]
    assert "about 0.8 independent windows" in r[1]


def test_coupon_vs_irr_reading_places_the_loss_coupon_against_the_mean_and_the_median():
    frame = _coupon_irr_frame()
    c, loss = frame["coupon"].to_numpy(), frame["capital_loss"].to_numpy()
    assert np.median(c) < c[loss].mean() < c.mean()  # the shape of the real sample: below the mean, above the median
    cv = H.coupon_vs_irr(frame, 0.067)
    text = cv["reading"][2]
    assert text.startswith(f"Launches that ended with a capital loss: {int(loss.sum())}, all launched in 2005, a single loss episode.")
    assert f"is below the mean of all launches ({100 * c.mean():.2f}%) but above their median ({100 * np.median(c):.2f}%)" in text
    assert "in the two middle coupon quartiles (" in text and "from mid-range coupons, not from the highest-coupon launches" in text
    assert "(2006) had no capital loss" in text  # the high-coupon year, mean + 1 sd
    assert "describes one market episode, not a rule" in text
    assert not any("did not have worse realised paths" in s or "did not come from the high-vol, high-coupon launches" in s for s in cv["reading"])
    assert cv["reading"][-1].endswith("the historical coupon is a flat-vol proxy, so this comparison is not like for like (see bias).")
    # losses running on from 2005 into 2006: one episode across the year end, not two
    straddle = _coupon_irr_frame(loss_years=(2005, 2006))
    first, last = straddle.index[straddle["capital_loss"]][[0, -1]]
    two_years = H.coupon_vs_irr(straddle, 0.067)["reading"][2]
    assert f"all launched from {first.date().isoformat()} to {last.date().isoformat()}, a single loss episode." in two_years
    assert "describes one market episode" in two_years
    assert "(2006) had 0 loss" not in two_years and "had no capital loss" not in two_years  # 2006 holds losses
    # losses in 2003 and in 2006, more than a year apart: two episodes, the caveat names both
    apart = _coupon_irr_frame(loss_years=(2003, 2006))
    two = H.coupon_vs_irr(apart, 0.067)["reading"][2]
    eps = H.loss_episodes(apart.index[apart["capital_loss"]])
    assert [(e["start"].year, e["end"].year) for e in eps] == [(2003, 2003), (2006, 2006)] and sum(e["count"] for e in eps) == int(apart["capital_loss"].sum())
    assert f"launched in 2 episodes more than {H.LOSS_EPISODE_GAP_DAYS} days apart: {eps[0]['start'].date().isoformat()} to {eps[0]['end'].date().isoformat()} ({eps[0]['count']})" in two
    assert "single loss episode" not in two and "With 2 loss episodes this describes 2 market episodes, not a rule" in two
    assert f"(2006) had {eps[1]['count']} loss launches." in two


def test_loss_episodes_split_on_gaps_longer_than_the_threshold_not_on_calendar_years():
    d = pd.DatetimeIndex(["2007-12-20", "2008-01-03", "2008-03-01", "2009-06-01", "2009-06-02"])
    eps = H.loss_episodes(d[::-1], max_gap_days=365)  # unsorted input
    assert [(e["start"].date().isoformat(), e["end"].date().isoformat(), e["count"]) for e in eps] == [("2007-12-20", "2008-03-01", 3), ("2009-06-01", "2009-06-02", 2)]
    assert H.loss_episodes(pd.DatetimeIndex([])) == []
    assert len(H.loss_episodes(d, max_gap_days=30)) == 3  # 2008-01-03 -> 2008-03-01 is 58 days


@pytest.mark.parametrize("keep_every, n_mid, word", [(10, 26, "almost entirely"), (20, 13, "mostly")])
def test_loss_reading_says_mostly_below_95_percent_in_the_middle_quartiles(keep_every, n_mid, word):
    """One loss in the lowest coupon quartile against 26 (96%) or 13 (93%) in the middle ones; the single-date episode is named by its date."""
    frame = _coupon_irr_frame()
    lowest = frame["coupon"].idxmin()
    frame.loc[lowest, ["capital_loss", "called", "irr", "irr_fixed"]] = [True, False, -0.10, -0.10]
    small = frame[(frame.index.year != 2005) | (np.arange(len(frame)) % keep_every == 0)]  # fewer mid-quartile losses
    cv = H.coupon_vs_irr(small, 0.067)
    assert [round(q["share_capital_loss"] * q["n"]) for q in cv["by_coupon_quartile"]] == [1, 0, n_mid, 0]
    text = cv["reading"][2]
    assert f"{100 * n_mid / (n_mid + 1):.0f}% of them fall in the two middle coupon quartiles" in text
    assert f"the losses came {word} from mid-range coupons" in text
    assert f": {lowest.date().isoformat()} (1), " in text  # one launch date: no "d to d"


@pytest.mark.parametrize(
    "r, rho, trend, expected",
    [
        (-0.45, -0.38, -1, "were followed by worse realised paths."),
        (-0.45, -0.38, 0, "worse realised paths, though not monotonically across coupon quartiles."),
        (0.35, 0.12, 1, "were followed by better realised paths."),
        (-0.15, -0.05, 0, "slightly worse realised paths"),
        (0.02, -0.16, 0, "shows neither"),  # the signs disagree: no direction
        (0.05, 0.08, 1, "shows neither"),  # both negligible
    ],
)
def test_path_conclusion_states_a_direction_only_when_both_correlations_agree(r, rho, trend, expected):
    assert expected in H._path_conclusion(r, rho, trend)


def test_bias_statement_says_the_net_bias_is_measured_on_one_date_and_its_past_sign_is_unknown():
    market = FlatMarket(1.0, 0.03, 0.02, vol=0.20)
    pricing = {"coupon_quoted": 0.0650, "coupon_solved": 0.0653, "coupon_solved_stderr": 1e-4}
    b = H.bias_quantification(market, SPEC, sigma_proxy_today=0.25, proxy_rates_today=np.full(SPEC.n_obs, 0.028), q_proxy_today=0.025, pricing_metrics=pricing, n_paths=20_000, seed=9)
    s = b["statement"]
    assert len(s) == 5
    net = s[4]
    e = b["effects_bp"]
    assert net.startswith("Net: ") and "measured on one date, 2026-10-23" in net and "its sign on past launch dates is unknown" in net
    assert ("biased HIGH" in net) == (e["total_proxy_minus_local_vol_quoted"] > 0)
    assert e["no_skew_at_atm_vol"] + e["vol_level_proxy_minus_atm_on_snapshot_curves"] + e["rate_and_dividend_proxy_at_proxy_vol"] == pytest.approx(e["total_proxy_minus_local_vol_solved"])
    se = b["effects_bp_stderr"]
    assert f"add up to {e['total_proxy_minus_local_vol_solved']:+.0f} bp against the solved local-vol coupon, standard error {se['total_proxy_minus_local_vol_solved']:.1f} bp (no skew" in net
    assert "because the VSTOXX level effect" not in net  # a sign-blind reason
    assert "issue price" not in " ".join(s) and "60% protection barrier" in s[0]


def test_bias_effects_carry_paired_or_independent_standard_errors():
    market = FlatMarket(1.0, 0.03, 0.02, vol=0.20)
    pricing = {"coupon_quoted": 0.0650, "coupon_solved": 0.0653, "coupon_solved_stderr": 1e-4}
    b = H.bias_quantification(market, SPEC, 0.25, np.full(SPEC.n_obs, 0.028), 0.025, pricing, n_paths=20_000, seed=9)
    se, e = b["effects_bp_stderr"], b["effects_bp"]
    assert set(se) == set(e) and all(v is not None and v > 0 for v in se.values())
    atm, vs = b["flat_bs_5y_atm_on_snapshot_curves"], b["flat_bs_proxy_vol_on_snapshot_curves"]
    proxy, curves = b["proxy_applied_to_today"], b["flat_bs_5y_atm_on_proxy_curves"]
    # local vol against flat BS: independent samples, standard errors in quadrature
    assert se["no_skew_at_atm_vol"] == pytest.approx(1e4 * np.hypot(atm["coupon_stderr"], 1e-4))
    assert se["total_proxy_minus_local_vol_solved"] == pytest.approx(1e4 * np.hypot(proxy["coupon_stderr"], 1e-4))
    assert se["total_proxy_minus_local_vol_quoted"] == pytest.approx(1e4 * proxy["coupon_stderr"])  # the quote is a fixed number
    # flat BS against flat BS: common random numbers, the paired standard error is below the independent one
    assert se["vol_level_proxy_minus_atm_on_snapshot_curves"] < 1e4 * np.hypot(vs["coupon_stderr"], atm["coupon_stderr"])
    assert se["rate_and_dividend_proxy_at_atm_vol"] < 1e4 * np.hypot(curves["coupon_stderr"], atm["coupon_stderr"])
    assert se["rate_and_dividend_proxy_at_proxy_vol"] < 1e4 * np.hypot(proxy["coupon_stderr"], vs["coupon_stderr"])
    assert sorted(b["effects_bp_stderr_method"]["paired"]) == ["rate_and_dividend_proxy_at_atm_vol", "rate_and_dividend_proxy_at_proxy_vol", "vol_level_proxy_minus_atm_on_snapshot_curves"]
    assert "coupon_influence" not in atm  # per-path arrays are not published
    none = H.bias_quantification(market, SPEC, 0.25, np.full(SPEC.n_obs, 0.028), 0.025, None, n_paths=20_000, seed=9)
    assert none["effects_bp_stderr"]["no_skew_at_atm_vol"] is None and none["effects_bp_stderr"]["total_proxy_minus_local_vol_quoted"] is None
    assert none["effects_bp_stderr"]["vol_level_proxy_minus_atm_on_snapshot_curves"] > 0


@pytest.mark.parametrize(
    "effect, no_skew, expected",
    [(250.0, -130.0, "works against"), (-220.0, -130.0, "adds to"), (250.0, 40.0, "adds to"), (-220.0, 40.0, "works against"), (0.0, -130.0, None), (250.0, 0.0, None), (250.0, None, None)],
)
def test_effect_relation_reads_both_signs(effect, no_skew, expected):
    assert H.effect_relation(effect, no_skew) == expected


def test_compare_with_proxy_today_is_like_for_like():
    frame = pd.DataFrame({"coupon": [0.06, 0.08, 0.09, 0.10], "coupon_stderr": [1e-4, 1e-4, 1e-4, 1e-4]}, index=pd.bdate_range("2010-01-04", periods=4))
    bias = {"available": True, "proxy_applied_to_today": {"coupon": 0.085, "coupon_stderr": 2e-4}}
    c = H.compare_with_proxy_today(frame, bias)
    assert c["share_above_proxy_today"] == pytest.approx(0.5) and c["proxy_today_coupon"] == 0.085
    assert c["mean_minus_proxy_today_bp"] == pytest.approx((0.0825 - 0.085) * 1e4)
    assert c["median_minus_proxy_today_bp"] == pytest.approx((0.085 - 0.085) * 1e4)
    assert c["mean_minus_proxy_today_bp_stderr"] == pytest.approx(1e4 * np.hypot(np.sqrt(4 * 1e-8) / 4, 2e-4))
    assert c["like_for_like_unavailable_reason"] is None
    missing = H.compare_with_proxy_today(frame, {"available": False, "reason": "no market snapshot (test)"})
    assert missing["share_above_proxy_today"] is None and missing["mean_minus_proxy_today_bp"] is None
    assert "no market snapshot (test)" in missing["like_for_like_unavailable_reason"]


def _script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_backtest_historical_terms.py"
    spec = importlib.util.spec_from_file_location("_script_run_backtest_historical_terms", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_stops_when_pricing_json_describes_another_market():
    s = _script()
    market = FlatMarket()  # valuation_date 2026-10-23
    s.check_pricing_date({"valuation_date": "2026-10-23", "coupon_quoted": 0.067}, market)
    s.check_pricing_date(None, market)  # no pricing.json: the placeholder path, nothing to compare
    s.check_pricing_date({"valuation_date": "2026-10-16"}, None)  # no snapshot: nothing to compare
    for stale in ({"valuation_date": "2026-10-16", "coupon_quoted": 0.067}, {"coupon_quoted": 0.067}):
        with pytest.raises(SystemExit, match="re-run scripts/run_pricing.py") as exc:
            s.check_pricing_date(stale, market)
        assert f"market of {stale.get('valuation_date')}" in str(exc.value) and "snapshot is of 2026-10-23" in str(exc.value)


def test_script_sx5t_gap_is_read_from_the_series():
    s = _script()
    idx = pd.DatetimeIndex(list(pd.bdate_range("2015-12-01", "2015-12-17")) + list(pd.bdate_range("2026-07-24", "2026-07-31")))
    assert s.sx5t_gap_text(pd.Series(1.0, index=idx)) == "gap 2015-12-18 to 2026-07-23 in the processed file"
    assert s.sx5t_gap_text(pd.Series(1.0, index=pd.bdate_range("2020-01-01", "2020-03-01"))) == "no gap of more than 30 days in the processed file"
    assert s.sx5t_gap_text(None) == "no processed SX5T series"


def test_script_bias_assumption_follows_what_was_measured():
    s = _script()
    market = FlatMarket(1.0, 0.03, 0.02, vol=0.20)
    full = H.bias_quantification(market, SPEC, 0.25, np.full(SPEC.n_obs, 0.028), 0.025, {"coupon_quoted": 0.0650, "coupon_solved": 0.0653}, n_paths=20_000, seed=9)
    text = s.bias_direction_text({"available": True, **full})
    e = full["effects_bp"]
    assert f"net {e['total_proxy_minus_local_vol_quoted']:+.0f} bp" in text and "against the quoted 6.50%" in text and "its sign on past launch dates is unknown" in text
    assert "sits above the ATM vol" in text and "pushes the other way" in text  # 25% proxy against a flat 20%: higher coupon
    # the direction words follow the signs of both effects: a fake local-vol coupon sets the sign of the no-skew effect
    assert e["no_skew_at_atm_vol"] < 0 < e["vol_level_proxy_minus_atm_on_snapshot_curves"]
    assert any("works against the measured no-skew effect" in x for x in full["statement"])
    same = H.bias_quantification(market, SPEC, 0.25, np.full(SPEC.n_obs, 0.028), 0.025, {"coupon_quoted": 0.0, "coupon_solved": 0.0}, n_paths=20_000, seed=9)
    assert same["effects_bp"]["no_skew_at_atm_vol"] > 0 and "pushes the same way" in s.bias_direction_text({"available": True, **same})
    assert any("adds to the measured no-skew effect" in x for x in same["statement"])
    assert any("does NOT match the theory" in x for x in same["statement"])
    low_lv = H.bias_quantification(market, SPEC, 0.15, np.full(SPEC.n_obs, 0.028), 0.025, {"coupon_quoted": 0.50, "coupon_solved": 0.50}, n_paths=20_000, seed=9)
    text = s.bias_direction_text({"available": True, **low_lv})
    assert "sits below the ATM vol" in text and "pushes the same way" in text  # both effects lower the coupon
    low = H.bias_quantification(market, SPEC, 0.15, np.full(SPEC.n_obs, 0.028), 0.025, None, n_paths=20_000, seed=9)  # no pricing.json
    text = s.bias_direction_text({"available": True, **low})
    assert "sits below the ATM vol" in text and "moves the coupon" in text and "pushes" not in text
    assert "the net bias is not quantified" in text and "the full proxy applied" not in text
    assert any("so the two are not compared" in x for x in low["statement"]) and not any("adds to" in x or "works against" in x for x in low["statement"])
    assert s.bias_direction_text({"available": False, "reason": "no market snapshot (test)"}) == "(not quantified in this run: no market snapshot (test))."


def test_bias_statement_flags_rounded_parts_that_do_not_add_up_visibly():
    market = FlatMarket(1.0, 0.03, 0.02, vol=0.20)
    b = H.bias_quantification(market, SPEC, 0.25, np.full(SPEC.n_obs, 0.028), 0.025, {"coupon_quoted": 0.0650, "coupon_solved": 0.0653}, n_paths=20_000, seed=9)
    b["effects_bp"].update(no_skew_at_atm_vol=-130.6, vol_level_proxy_minus_atm_on_snapshot_curves=257.4, rate_and_dividend_proxy_at_proxy_vol=35.4, total_proxy_minus_local_vol_solved=162.2)
    assert "(no skew -131, VSTOXX level +257, rate and dividend +35; each part rounded to 1 bp)" in H._bias_statement(b)[4]
    b["effects_bp"].update(no_skew_at_atm_vol=-130.4, total_proxy_minus_local_vol_solved=162.4)
    assert "(no skew -130, VSTOXX level +257, rate and dividend +35)." in H._bias_statement(b)[4]
