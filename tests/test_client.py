"""Client view (autocall.analysis.client, scripts/run_client.py, results/metrics/client.json).

Synthetic, seeded inputs for the arithmetic; the tests on the saved file check its internal consistency.
"""

import hashlib
import json
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

from autocall.analysis import client as C
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC
from autocall.backtest import irr, launches_on_continuous_series, load_sx5e_gross_return_history, load_sx5e_history, load_sx5t_history, run_backtest, series_gaps
from autocall.mc import price_note, simulate_black_scholes
from autocall.product import cashflow_components
from autocall.results import METRICS

COUPON = 0.067


def synthetic_chain_inputs(net_days: int = 1500, gross_days: int = 1500, seed: int = 11):
    """SX5E price on both spans, SX5T net return on the net span, cumulative dividend points on the gross span."""
    idx = pd.bdate_range("2001-01-01", periods=net_days + gross_days)
    rng = np.random.default_rng(seed)
    price = pd.Series(3000.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, len(idx)))), index=idx).round(2)
    sx5t = pd.Series(1000.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, net_days))), index=idx[:net_days]).round(2)
    daily = np.zeros(gross_days)
    daily[::250] = 30.0  # one ex-dividend day a year
    points = pd.Series(np.cumsum(daily) - daily[0], index=idx[net_days:], name="dividend_points")
    return price, sx5t, points


# Scenario table


@pytest.mark.parametrize("coupon", [0.03, COUPON, 0.1317])
def test_a_call_at_year_one_gives_an_irr_equal_to_the_coupon(coupon):
    rows = {r["name"]: r for r in C.scenario_table(BASE_SPEC.with_(coupon_rate=coupon), coupon)}
    r = rows["called_at_1"]
    assert r["end_obs"] == 1 and r["called"] and r["cashflows"] == [1.0 + coupon, 0.0, 0.0, 0.0, 0.0]
    assert r["irr"] == pytest.approx(coupon, abs=1e-12)
    for k in (2, 3, 4):  # coupon paid every year then called: IRR = coupon whatever the call date
        assert rows[f"called_at_{k}"]["irr"] == pytest.approx(coupon, abs=1e-12)
        assert rows[f"called_at_{k}_after_missed_coupons"]["irr"] == pytest.approx((1.0 + k * coupon) ** (1.0 / k) - 1.0, abs=1e-12)


@pytest.mark.parametrize("spec", [BASE_SPEC, BASE_SPEC.with_(obs_per_year=4), BASE_SPEC.with_(maturity_years=2), BASE_SPEC.with_(first_call_obs=2)])
def test_scenario_descriptions_name_only_observations_that_exist(spec):
    """A call at the first observation has no observation before it: 'index at 105% at observation 1: called', never 'at the observations before 1'; a later call keeps its coupon-zone clause."""
    rows = {r["name"]: r for r in C.archetypal_paths(spec)}
    for k in range(spec.first_call_obs, spec.n_obs):
        text = rows[f"called_at_{k}"]["description"]
        if k == 1:
            assert text == f"index at {C.CALL_LEVEL:.0%} at observation 1: called"
        else:
            assert text == f"index at {C.COUPON_ZONE_LEVEL:.0%} at the observations before {k} (coupon, no call), {C.CALL_LEVEL:.0%} at observation {k}: called"
    assert ("called_at_1" in rows) == (spec.first_call_obs == 1)
    assert not any(re.search(r"before 1\b", r["description"]) for r in rows.values())


def test_the_provenance_fingerprints_every_processed_file_the_script_reads(tmp_path):
    files = C.input_files(date(2026, 10, 23), tmp_path)
    names = [p.name for p in files]
    assert names == ["market_latest.json", "market_20261023.json", "sx5e_history.csv", "sx5t_history.csv", "sx5e_dividend_points.csv", "ecb_yield_curve.csv", "ecb_estr.csv"]
    (tmp_path / "sx5e_history.csv").write_bytes(b"date,close,source\n")
    fp = C.input_fingerprints(files)
    assert fp == {str(tmp_path / "sx5e_history.csv"): hashlib.sha256(b"date,close,source\n").hexdigest()}  # absent files are not listed
    real = C.input_fingerprints(C.input_files(date(2026, 10, 23)))
    assert all(k.startswith("data/processed/") and len(v) == 64 for k, v in real.items())  # repository-relative, no home directory


def test_a_fifty_percent_loss_without_coupon_gives_the_fifth_root_of_one_half():
    rows = {r["name"]: r for r in C.scenario_table(BASE_SPEC, COUPON)}
    r = rows["maturity_below_protection_at_50"]
    assert r["cashflows"] == [0.0, 0.0, 0.0, 0.0, 0.5] and r["capital_loss"] and r["coupons_received"] == 0.0
    assert r["irr"] == pytest.approx(0.5 ** (1.0 / 5.0) - 1.0, abs=1e-12)
    assert r["irr"] == pytest.approx(r["index_price_irr_same_period"], abs=1e-12)  # below the barrier the note pays the price index
    assert rows["maturity_band_60_80"]["irr"] == 0.0 and rows["maturity_band_80_100"]["irr"] == pytest.approx(COUPON, abs=1e-12)
    for level in C.LOSS_LEVELS:
        assert rows[f"maturity_below_protection_at_{round(100 * level)}"]["irr"] == pytest.approx(level ** 0.2 - 1.0, abs=1e-12)


def test_scenario_cash_flows_are_those_of_the_product_and_the_archetypes_end_where_named():
    spec = BASE_SPEC.with_(coupon_rate=COUPON)
    for a, row in zip(C.archetypal_paths(spec), C.scenario_table(spec, COUPON)):
        comps = cashflow_components(a["perf"][None, :], spec)
        assert row["cashflows"] == comps.cashflows(spec, COUPON)[0].tolist() and row["end_obs"] == a["end_obs"]
        assert row["irr"] == irr(spec.obs_times().astype(float), np.array(row["cashflows"]))
    with pytest.raises(ValueError, match="do not fit"):
        C.scenario_table(BASE_SPEC.with_(autocall_trigger=0.85), COUPON)  # the 90% coupon-zone level calls the note


def test_breakeven_levels_follow_from_the_fixed_maturity_payment():
    c = COUPON
    be = C.breakeven(BASE_SPEC.with_(coupon_rate=c), c, spot=6000.0)
    by = {m["history"]: m for m in be["maturity"]}
    assert by["no_coupon_before_maturity"]["breakeven_index_performance"] == pytest.approx(1.0 + 5 * c, rel=1e-11)
    assert by["coupon_every_year"]["breakeven_index_performance"] == pytest.approx((1.0 + c) ** 5, rel=1e-11)
    assert by["coupon_every_year"]["breakeven_index_level_points"] == pytest.approx(6000.0 * (1.0 + c) ** 5, rel=1e-11)
    calls = {(r["call_obs"], r["history"]): r for r in be["at_call"]}
    assert calls[(1, "coupon_every_year")]["breakeven_index_total_return_per_year"] == pytest.approx(c, abs=1e-12)
    assert calls[(3, "missed_coupons_before_call")]["breakeven_price_index_performance_at_call"] == pytest.approx(1.0 + 3 * c, rel=1e-11)


def test_the_range_where_the_note_beats_the_price_index_at_maturity_depends_on_the_coupons_already_received():
    """No coupon before maturity: equal below the protection barrier. A coupon every year: the note keeps those coupons, so it
    beats the price index at every final level below P*, the protection barrier included."""
    spec = BASE_SPEC.with_(coupon_rate=COUPON)
    by = {m["history"]: m for m in C.breakeven(spec, COUPON)["maturity"]}
    every, none = by["coupon_every_year"], by["no_coupon_before_maturity"]
    assert none["note_beats_price_index_for_final_performance_in"][0] == spec.protection_barrier == none["note_equals_price_index_below"]
    assert every["note_beats_price_index_for_final_performance_in"][0] == 0.0 and every["note_equals_price_index_below"] is None
    assert every["coupons_received_before_maturity"] == pytest.approx(4 * COUPON, abs=1e-15) and none["coupons_received_before_maturity"] == 0.0
    for final in (0.3, 0.5, 0.59, 0.6, 0.7, 1.0, 1.3):
        for name, level in (("coupon_every_year", C.COUPON_ZONE_LEVEL), ("no_coupon_before_maturity", C.MISSED_COUPON_LEVEL)):
            perf = np.full(spec.n_obs, level)
            perf[-1] = final
            row = C.scenario_row(spec, COUPON, perf)
            lo, hi = by[name]["note_beats_price_index_for_final_performance_in"]
            beats = C.note_beats([row["irr"]], [row["index_price_irr_same_period"]])
            if lo <= final < hi:
                assert beats[0][0], (name, final)
            else:
                assert not beats[0][0] and not beats[1][0], (name, final)  # a tie below the barrier without coupons


# IRR under Q


@pytest.fixture(scope="module")
def bs_paths():
    spec = BASE_SPEC
    fwd = lambda t: 100.0 * np.exp(0.01 * np.asarray(t, dtype=float))  # noqa: E731
    perf = simulate_black_scholes(0.2, fwd, 100.0, spec.obs_times(), n_paths=40_000, seed=7, antithetic=True)
    df = np.exp(-0.03 * spec.obs_times())
    return perf, df


def test_path_irrs_equal_the_backtest_irr_path_by_path(bs_paths):
    perf, _ = bs_paths
    r = C.path_irrs(perf, BASE_SPEC, COUPON)
    cf = cashflow_components(perf, BASE_SPEC).cashflows(BASE_SPEC, COUPON)
    t = BASE_SPEC.obs_times().astype(float)
    for i in np.random.default_rng(3).choice(len(r), 300, replace=False):
        assert r[i] == irr(t, cf[i])


def test_irr_distribution_carries_standard_errors_and_the_risk_neutral_label(bs_paths):
    perf, df = bs_paths
    q = C.irr_distribution(perf, BASE_SPEC, COUPON, df, True, 0.03, lowest_fitted_level=0.3)
    assert q["label"] == C.RISK_NEUTRAL_LABEL == "risk-neutral, not a forecast"
    for key in ("mean", "p_negative", "p_zero", "p_below_zero_rate_5y", "mean_minus_zero_5y", "model_value_at_coupon"):
        assert set(q[key]) == {"value", "stderr"} and q[key]["stderr"] > 0.0, key
    assert [x["q"] for x in q["quantiles"]] == list(C.Q_QUANTILES) and all("stderr" in x for x in q["quantiles"])
    assert q["mean_minus_zero_5y"]["value"] == pytest.approx(q["mean"]["value"] - np.expm1(0.03), abs=1e-15)
    priced = price_note(perf, BASE_SPEC.with_(coupon_rate=COUPON), df, antithetic=True)
    assert q["model_value_at_coupon"] == {"value": priced["price"], "stderr": priced["stderr"]}
    assert q["yield_spread_to_curve"]["stderr_bp"] > 0.0
    assert (q["yield_spread_to_curve"]["value_bp"] < 0.0) == (priced["price"] < 1.0)
    w = q["left_wing"]
    assert w["lowest_fitted_strike_over_initial_level"] == 0.3 and all(x < w["p_maturity_below_lowest_fitted_strike"]["value"] for x in w["quantiles_set_by_the_extrapolated_wing"])


def test_the_yield_spread_to_the_curve_is_zero_at_a_par_model_value(bs_paths):
    perf, df = bs_paths
    par_coupon = price_note(perf, BASE_SPEC, df, antithetic=True, target_price=1.0)["coupon"]
    s = C.yield_spread_to_curve(perf, BASE_SPEC, par_coupon, df, True)
    assert abs(s["value_bp"]) < 1e-8
    lower = C.yield_spread_to_curve(perf, BASE_SPEC, par_coupon - 0.01, df, True)
    assert lower["value_bp"] < 0.0


# Against the index and the bond


def test_note_and_index_share_the_holding_period_by_construction():
    price, _, _ = synthetic_chain_inputs()
    tr = price * np.exp(0.03 * (price.index - price.index[0]).days.to_numpy() / 365.0)  # a total return 3% a year above price
    table = C.note_vs_index_table(price, tr, BASE_SPEC, COUPON, price.index[0])
    assert (table["holding_years"] == table["life_years"]).all()
    ref = run_backtest(price, BASE_SPEC, COUPON, price.index[0])
    assert (table["launch_date"].to_numpy() == ref["launch_date"].to_numpy()).all() and (table["end_date"].to_numpy() == ref["end_date"].to_numpy()).all()
    assert (table["irr"].to_numpy() == ref["irr"].to_numpy()).all()
    years = ((table["end_date"] - table["launch_date"]).dt.days / 365.0).to_numpy()
    assert np.allclose(table["holding_years"].to_numpy(), years, rtol=0, atol=1e-15)
    expect = (price.loc[table["end_date"]].to_numpy() / price.loc[table["launch_date"]].to_numpy()) ** (1.0 / years) - 1.0
    assert np.allclose(table["index_price_irr"].to_numpy(), expect, rtol=1e-13, atol=0)
    # the total return differs from the price by exactly 3% continuously compounded over the same days
    assert np.allclose(np.log1p(table["index_total_return_irr"]) - np.log1p(table["index_price_irr"]), 0.03, atol=1e-12)
    # a called note's alternative stops at the call: moving the index after the end date changes nothing
    called = table[table["called"]].iloc[0]
    later = price.copy()
    later[later.index > called["end_date"]] *= 1.5
    moved = C.holding_period_returns(later, [called["launch_date"]], [called["end_date"]], [called["holding_years"]])
    assert moved[0] == pytest.approx(called["index_price_irr"], abs=1e-15)


def test_index_comparison_uses_only_continuous_chained_data_and_nothing_after_the_valuation_date():
    price, sx5t, points = synthetic_chain_inputs()
    holed = sx5t.drop(sx5t.index[(sx5t.index >= sx5t.index[400]) & (sx5t.index <= sx5t.index[460])])  # a hole in the net segment
    vd = price.index[-200]
    inputs = C.history_inputs(vd, sx5e=price, sx5t=holed, dividend_points=points)
    assert inputs["price"].index[-1] <= vd and inputs["total_return"].index[-1] <= vd
    assert inputs["n_price_rows_after_valuation_date_ignored"] == 199
    assert inputs["price"].index.equals(inputs["total_return"].index) and len(inputs["gaps"]) == 1
    out, table = C.index_comparison(inputs, BASE_SPEC.with_(coupon_rate=COUPON), COUPON)
    before, after = inputs["gaps"]["before"].iloc[0], inputs["gaps"]["after"].iloc[0]
    assert not ((table["launch_date"] <= before) & (table["maturity_date"] >= after)).any()
    assert out["launches"]["n_excluded_discontinuity"] > 0 and table["end_date"].max() <= vd
    assert out["total_return"]["n_launches"] == out["price_index"]["n_launches"] == len(table)
    assert sum(v["n_launches"] for v in out["by_window_basis"].values()) == len(table)
    # the chain itself, cut at the valuation date, is the one of autocall.backtest.history
    chain = load_sx5e_gross_return_history(sx5e=price[price.index <= vd], sx5t=holed, dividend_points=points, last_date=vd)
    assert (inputs["total_return"] == chain.reindex(inputs["total_return"].index)).all()


def test_without_a_total_return_series_only_the_price_comparison_is_made():
    price, sx5t, points = synthetic_chain_inputs()
    inputs = C.history_inputs(price.index[-1], sx5e=price, sx5t=sx5t.iloc[0:0], dividend_points=points)  # no net segment: the chain fails
    assert inputs["total_return"] is None and inputs["total_return_reason"]
    out, _ = C.index_comparison(inputs, BASE_SPEC.with_(coupon_rate=COUPON), COUPON)
    assert out["total_return"] is None and out["total_return_unavailable_reason"] and out["price_index"]["n_launches"] > 0


def test_compare_irrs_counts_shares_conditional_means_and_loss_launches():
    table = pd.DataFrame(
        {
            "launch_date": pd.bdate_range("2010-01-01", periods=4),
            "end_obs": [1, 2, 5, 5],
            "capital_loss": [False, False, False, True],
        }
    )
    note = np.array([0.067, 0.067, 0.0, -0.13])
    alt = np.array([0.20, 0.01, -0.02, -0.10])
    c = C.compare_irrs(note, alt, table, BASE_SPEC)
    assert c["share_note_better"] == 0.5 and c["share_alternative_better"] == 0.5 and c["share_equal"] == 0.0
    assert c["mean_difference_when_note_better"] == pytest.approx((0.057 + 0.02) / 2)
    assert c["capital_loss_launches"] == {
        "n_launches": 1,
        "share_alternative_better": 1.0,
        "share_note_better": 0.0,
        "share_equal": 0.0,
        "mean_note_irr": -0.13,
        "mean_alternative_irr": -0.10,
        "mean_difference": pytest.approx(-0.03),
        "share_alternative_irr_negative": 1.0,
    }
    assert c["by_outcome"]["called_at_1"]["n_launches"] == 1 and c["by_outcome"]["matured_full_redemption"]["share_note_better"] == 1.0
    assert c["worst_note_launch"]["launch_date"] == "2010-01-06"
    # root-finder noise counts as a tie
    noisy = C.compare_irrs(alt + np.array([1e-16, -1e-16, 0.0, 5e-11]), alt, table, BASE_SPEC)
    assert noisy["share_equal"] == 1.0 and noisy["share_note_better"] == noisy["share_alternative_better"] == 0.0


def test_a_capital_loss_without_coupon_ties_with_the_price_index_and_never_trails_it():
    """An index falling 25% a year: every launch matures below the barrier with no coupon, so the note pays exactly the price
    index over the same period. The note IRR comes from a root finder, the index's from a closed form: noise must be a tie."""
    idx = pd.bdate_range("2001-01-01", periods=2100)
    days = (idx - idx[0]).days.to_numpy()
    price = pd.Series(1000.0 * np.exp(np.log(0.75) * days / 365.0) * (1.0 + 0.01 * np.sin(days)), index=idx)
    table = C.note_vs_index_table(price, None, BASE_SPEC, COUPON, idx[0])
    assert table["capital_loss"].all() and (table["coupons_paid"] == 0.0).all() and len(table) > 500
    assert np.abs(table["irr"] - table["index_price_irr"]).max() < 1e-12
    c = C.compare_irrs(table["irr"].to_numpy(), table["index_price_irr"].to_numpy(), table, BASE_SPEC)
    assert c["share_equal"] == 1.0 and c["capital_loss_launches"]["share_alternative_better"] == 0.0 and c["capital_loss_launches"]["share_equal"] == 1.0


def test_bond_comparison_reads_only_curve_rows_of_the_launch_date(tmp_path):
    price, _, _ = synthetic_chain_inputs(net_days=1600, gross_days=200)
    table = C.note_vs_index_table(price, None, BASE_SPEC, COUPON, price.index[0])
    days = pd.DatetimeIndex(table["launch_date"]).delete([5, 6])  # two launches without a curve row
    vd = price.index[-1]
    rows = [(d, "aaa", t, 0.01 + 0.002 * t) for d in days for t in (0.25, 1.0, 2.0, 5.0, 10.0)]
    rows += [(vd + pd.Timedelta(days=3), "aaa", 5.0, 0.15)]  # dated after the valuation date: never read
    rows += [(d, "all", 5.0, 0.09) for d in days[:3]]  # the other curve is ignored
    path = tmp_path / "ecb_yield_curve.csv"
    frame = pd.DataFrame(rows, columns=["date", "curve", "tenor_years", "zero_rate"]).sort_values(["date", "curve", "tenor_years"])
    frame["date"] = frame["date"].dt.date.astype(str)
    frame.to_csv(path, index=False)
    curve, info = C.read_aaa_curve(vd, path)
    assert info["available"] and info["n_rows_after_valuation_date_ignored"] == 1 and curve["date"].max() <= vd
    out = C.bond_comparison(table, curve, BASE_SPEC, spreads=(0.0, 0.01))
    assert out["n_launches"] == len(table) - 2 and out["n_launches_in_curve_span_without_a_curve_row"] == 2
    b0, b1 = out["by_spread"]
    assert b0["five_year_zero"]["mean_bond_yield"] == pytest.approx(np.expm1(0.02), abs=1e-12)
    assert b1["five_year_zero"]["mean_bond_yield"] == pytest.approx(np.expm1(0.03), abs=1e-12)
    sub = table[table["launch_date"].isin(days)]
    expect = np.expm1(0.01 + 0.002 * sub["holding_years"].to_numpy())
    assert b0["holding_period_zero"]["mean_bond_yield"] == pytest.approx(expect.mean(), abs=1e-12)
    assert C.read_aaa_curve(vd, tmp_path / "absent.csv")[0] is None


def test_the_1987_2010_window_is_reproduced_by_an_independent_holding_period_computation():
    """1987-01-02..2010-12-17 on the SX5T net segment: the module's shares equal a direct recomputation."""
    try:
        sx5e = load_sx5e_history()
        inputs = C.history_inputs(sx5e.index[-1], sx5e=sx5e)
    except FileNotFoundError as exc:
        pytest.skip(f"processed history absent: {exc}")
    if inputs["total_return"] is None:
        pytest.skip(f"no chained total return: {inputs['total_return_reason']}")
    out, table = C.index_comparison(inputs, BASE_SPEC.with_(coupon_rate=COUPON), COUPON)
    m = (table["launch_date"] >= "1987-01-02") & (table["launch_date"] <= "2010-12-17")
    sub = table[m]
    sx5t = load_sx5t_history()
    sx5t = sx5t[sx5t.index <= "2015-12-17"]
    common = sx5e.index.intersection(sx5t.index)
    bt = run_backtest(sx5e.reindex(common), BASE_SPEC, COUPON, "1987-01-02", "2010-12-17")
    bt = bt[launches_on_continuous_series(bt["launch_date"], bt["maturity_date"], series_gaps(common))]
    t = sx5t.reindex(common)
    tr = (t.loc[bt["end_date"]].to_numpy() / t.loc[bt["launch_date"]].to_numpy()) ** (1.0 / bt["life_years"].to_numpy()) - 1.0
    assert len(bt) == len(sub) and (bt["irr"].to_numpy() == sub["irr"].to_numpy()).all()
    assert (bt["irr"].to_numpy() > tr).mean() == (sub["irr"] > sub["index_total_return_irr"]).mean()


# The saved file


@pytest.fixture(scope="module")
def saved() -> dict:
    path = METRICS / "client.json"
    if not path.exists():
        pytest.skip("results/metrics/client.json not generated (run scripts/run_client.py)")
    return json.loads(path.read_text())


def test_saved_client_file_has_its_blocks_and_contract_keys(saved):
    m = saved
    vd = date.fromisoformat(m["valuation_date"])
    assert m["generated_by"] == "scripts/run_client.py" and m["assumptions"] and m["settings"]["mc"] == {k: REFERENCE_MC[k] for k in ("n_paths", "steps_per_year", "seed", "antithetic")}
    assert m["figures"] == ["results/figures/client_payoff.png", "results/figures/client_irr_vs_index.png"]
    assert set(m) >= {"scenario_table", "irr_q", "vs_index", "vs_bond", "breakeven", "runtime"}
    c = m["settings"]["coupon_rate"]
    rows = {r["name"]: r for r in m["scenario_table"]}
    assert rows["called_at_1"]["irr"] == pytest.approx(c, abs=1e-12)
    assert rows["maturity_below_protection_at_50"]["irr"] == pytest.approx(0.5 ** 0.2 - 1.0, abs=1e-12)
    pricing = METRICS / "pricing.json"
    if pricing.exists():
        p = json.loads(pricing.read_text())
        if p["valuation_date"] == m["valuation_date"]:
            assert c == p[m["settings"]["coupon_source"].rsplit(": ", 1)[-1]]  # coupon_quoted, or coupon_solved as fallback
    cal = m["vs_index"]["calendar"]
    assert date.fromisoformat(cal["last_date"]) <= vd and date.fromisoformat(m["vs_index"]["launches"]["last_maturity_date_used"]) <= vd


def test_saved_irr_q_is_labelled_risk_neutral_and_every_statistic_has_a_standard_error(saved):
    q = saved["irr_q"]
    assert q["label"] == "risk-neutral, not a forecast" and q["n_paths"] == REFERENCE_MC["n_paths"]
    for key in ("mean", "p_negative", "p_zero", "p_below_zero_rate_5y", "mean_minus_zero_5y", "model_value_at_coupon"):
        assert isinstance(q[key]["stderr"], float) and q[key]["stderr"] >= 0.0, key
    assert all(isinstance(x["stderr"], float) for x in q["quantiles"])
    assert q["mean_minus_zero_5y"]["value"] == pytest.approx(q["mean"]["value"] - q["zero_rate_5y"]["effective_annual"], abs=1e-15)
    assert q["zero_rate_5y"]["effective_annual"] == pytest.approx(np.expm1(q["zero_rate_5y"]["continuous"]), abs=1e-12)
    assert (q["yield_spread_to_curve"]["value_bp"] < 0.0) == (q["model_value_at_coupon"]["value"] < 1.0)


def test_saved_comparisons_are_on_identical_launches_and_within_bounds(saved):
    vi, vb = saved["vs_index"], saved["vs_bond"]
    n = vi["launches"]["n_launches"]
    blocks = [vi["price_index"]] + ([vi["total_return"]] if vi["total_return"] else [])
    for b in blocks:
        assert b["n_launches"] == n and 0.0 <= b["share_note_better"] <= 1.0
        assert b["share_note_better"] + b["share_alternative_better"] + b["share_equal"] == pytest.approx(1.0, abs=1e-12)
        assert sum(o["n_launches"] for o in b["by_outcome"].values()) == n
    # holds on any market: in a capital-loss launch the note pays the price index plus any coupon already received
    assert vi["price_index"]["capital_loss_launches"]["share_alternative_better"] in (None, 0.0)
    if vi["total_return"]:
        assert sum(v["n_launches"] for v in vi["by_window_basis"].values()) == n
    else:
        assert vi["total_return_unavailable_reason"]
    if vb.get("computed"):
        assert vb["first_launch"] >= vb["curve"]["first_date"] and vb["n_launches"] <= n
        assert [b["issuer_spread"] for b in vb["by_spread"]] == saved["settings"]["issuer_spreads"]
    else:
        assert vb["reason"]
