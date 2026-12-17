import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import assert_json_close

from autocall.analysis import risk
from autocall.analysis.config import REFERENCE_MC
from autocall.analysis.pricer import price
from autocall.analysis.sensitivity import realised_stats, window_start
from autocall.market.implied import black76_vega
from autocall.market.snapshot import PROCESSED_PATH, load_market
from autocall.product import AutocallSpec
from autocall.results import METRICS

SPOT = 6068.22
SMALL_MC = {"n_paths": 2000, "steps_per_year": 4, "seed": 7, "antithetic": True}
needs_market = pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="processed market file missing: run scripts/calibrate_market.py")


class FlatSurface:
    def implied_vol(self, k, T):
        return np.full_like(np.asarray(k, dtype=float), 0.20)


class FlatMarket:
    """Minimal duck-typed market: flat rate and dividend yield, flat 20% vol."""

    spot = SPOT
    valuation_date = None
    surface = FlatSurface()

    def __init__(self, r: float = 0.03, q: float = 0.02):
        self.r, self.q = r, q

    def df(self, T):
        return np.exp(-self.r * np.asarray(T, dtype=float))

    def fwd(self, T):
        return SPOT * np.exp((self.r - self.q) * np.asarray(T, dtype=float))

    def local_vol(self, k, t):
        return np.full_like(np.asarray(k, dtype=float), 0.20)


@pytest.fixture(scope="module")
def market():
    return load_market()


# Sign convention and hedge arithmetic


def test_bank_exposure_flips_sign_and_scales():
    assert risk.bank_exposure(0.004) == pytest.approx(-40_000.0)
    assert risk.bank_exposure(-0.0025, notional=1e6) == pytest.approx(2_500.0)
    np.testing.assert_allclose(risk.bank_exposure([0.01, -0.01]), [-1e5, 1e5])


def test_fesx_contracts_known_inputs():
    # note delta +0.4% of notional per 1% spot -> bank -40,000 EUR per 1%; 1% = 60.6822 points
    h = risk.fesx_contracts(-40_000.0, SPOT)
    assert h["bank_delta_eur_per_index_point"] == pytest.approx(-40_000.0 / 60.6822)
    assert h["contracts"] == pytest.approx(40_000.0 / 60.6822 / 10.0)
    assert h["contracts"] > 0


def test_dividend_futures_hedge_is_a_strip():
    # 10 bp of yield over 5 years = 6068.22 * 5 * 0.001 = 30.3411 dividend points (6.07 per year)
    assert risk.dividend_points_per_yield_bump(SPOT, 5.0) == pytest.approx(30.3411)
    h = risk.dividend_futures_hedge(30_341.1, SPOT, 5.0)  # bank gains 30,341 EUR per 10 bp: long dividends
    assert h["bank_eur_per_dividend_point"] == pytest.approx(1_000.0)
    assert h["contracts_per_year"] == pytest.approx(-10.0)  # sells 10 contracts of EUR 100 per point on each annual expiry
    assert h["contracts_strip_total"] == pytest.approx(-50.0)
    # the strip pays back the exposure: 50 contracts x EUR 100 x 6.07 points = 30,341 EUR per 10 bp
    assert -h["contracts_strip_total"] * 100.0 * SPOT * 0.001 == pytest.approx(30_341.1)
    one_year = risk.dividend_futures_hedge(6_068.22, SPOT, 1.0)
    assert one_year["contracts_per_year"] == pytest.approx(-10.0)
    assert one_year["contracts_strip_total"] == pytest.approx(one_year["contracts_per_year"])


def test_straddle_hedge_is_black76_vega_of_call_plus_put():
    m = FlatMarket()
    T = 5.0
    F, DF = float(m.fwd(T)), float(m.df(T))
    unit = 2.0 * float(black76_vega(F, F, T, 0.20, DF)) / 100.0
    h = risk.straddle_hedge(-250_000.0, m, T)  # bank short 250k EUR per vol point: buys straddles
    assert h["vega_eur_per_vol_point_per_index_unit"] == pytest.approx(unit)
    assert h["index_units"] == pytest.approx(250_000.0 / unit)
    assert h["oesx_contracts"] == pytest.approx(h["index_units"] / 10.0)
    assert h["notional_eur_at_strike"] == pytest.approx(h["index_units"] * F)
    assert h["strike"] == pytest.approx(F) and h["implied_vol"] == pytest.approx(0.20)


def test_scenario_pnl_arithmetic():
    n = 8
    v0 = np.full(n, 0.98)
    v_scen = v0 - 0.05  # note loses 5 points: the short bank gains
    v_up, v_dn = v0 + 0.004, v0 - 0.004  # delta +0.004 per 1% of spot
    out = risk.scenario_pnl(v0, v_scen, v_up, v_dn, spot_move=-0.10, mc=SMALL_MC, notional=1e7)
    assert out["unhedged_eur"] == pytest.approx(500_000.0)
    assert out["futures_pnl_eur"] == pytest.approx(0.004 * 1e7 * (-10.0))  # long futures lose on a -10% move
    assert out["delta_hedged_eur"] == pytest.approx(500_000.0 - 400_000.0)
    assert out["unhedged_stderr"] == 0.0 and out["delta_hedged_stderr"] == 0.0


def test_zero_crossings_interpolates():
    assert risk.zero_crossings([0.6, 0.8, 1.0, 1.2], [2.0, 1.0, -1.0, -3.0]) == [pytest.approx(0.9)]
    assert risk.zero_crossings([1.0, 2.0], [1.0, 2.0]) == []
    assert risk.zero_crossings([1.0, 2.0, 3.0], [1.0, 0.0, -1.0]) == [pytest.approx(2.0)]


def test_shifted_correlation_keeps_unit_diagonal_and_symmetry():
    c = np.array([[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]])
    s = risk.shifted_correlation(c, 0.05)
    np.testing.assert_allclose(np.diag(s), 1.0)
    np.testing.assert_allclose(s, s.T)
    np.testing.assert_allclose(s[0, 1], 0.25)
    assert np.linalg.eigvalsh(s).min() > 0


def test_realised_inputs_recover_a_known_vol_and_match_sensitivity_rule():
    rng = np.random.default_rng(3)
    n = 252 * 6
    z = rng.standard_normal((n, 2))
    z[:, 1] = 0.6 * z[:, 0] + np.sqrt(1 - 0.36) * z[:, 1]
    lr = z * np.array([0.25, 0.30]) / np.sqrt(252)
    idx = pd.bdate_range("2020-10-25", periods=n + 1)
    px = pd.DataFrame(100 * np.exp(np.vstack([np.zeros(2), np.cumsum(lr, axis=0)])), index=idx, columns=["A", "B"])
    out = risk.realised_basket_inputs(px, years=5)
    assert out.n_returns < n  # the 5y window drops the first year
    np.testing.assert_allclose(out.vols, [0.25, 0.30], rtol=0.06)
    assert out.corr[0, 1] == pytest.approx(0.6, abs=0.05)
    np.testing.assert_allclose(np.diag(out.corr), 1.0)
    same = realised_stats(px, window_start(px.index[-1], 5))  # same rule as sensitivity.json
    assert out.n_returns == same.n_returns and out.first_return == same.first_return
    np.testing.assert_array_equal(out.vols, same.vols)
    np.testing.assert_array_equal(out.corr, same.corr)
    # point in time: closes after the valuation date already on disk change nothing, the 5-year window included
    later = pd.DataFrame(px.iloc[-1:].to_numpy() * 1.5, index=[px.index[-1] + pd.offsets.BDay(2)], columns=px.columns)
    extended = pd.concat([px, later])
    cut = risk.realised_basket_inputs(extended, years=5, until=px.index[-1])
    assert cut.to_dict() == out.to_dict()
    assert risk.realised_basket_inputs(extended, years=5).last_return != out.last_return  # without `until` the later close is read


# Forward wrappers


def test_bucket_shift_is_continuous_zero_before_and_flat_after():
    shift = risk.bucket_log_shift(0.001, 2.0, 3.0)
    T = np.linspace(0.0, 6.0, 601)
    s = shift(T)
    assert s[T <= 2.0].max() == 0.0
    np.testing.assert_allclose(s[T >= 3.0], -0.001)
    assert np.abs(np.diff(s)).max() <= 0.001 * 0.01 + 1e-15  # no jump: slope d over the bucket only
    assert shift(2.5) == pytest.approx(-0.0005)


def test_all_yearly_buckets_reproduce_the_parallel_dividend_shift():
    base = FlatMarket()
    d = 0.001
    m = base
    for i in range(5):
        m = risk.bucket_dividend_market(m, d, float(i), float(i + 1))
    T = np.linspace(0.0, 5.0, 501)
    np.testing.assert_allclose(m.fwd(T), base.fwd(T) * np.exp(-d * T), rtol=1e-12)
    assert float(m.fwd(0.0)) == pytest.approx(SPOT)
    np.testing.assert_array_equal(m.df(T), base.df(T))
    assert m.spot == SPOT and m.surface is base.surface
    one = risk.bucket_dividend_market(base, d, 1.0, 2.0)
    T2 = np.array([0.5, 1.0, 1.5, 2.0, 4.0])
    np.testing.assert_allclose(one.fwd(T2) / base.fwd(T2), np.exp(-d * np.array([0.0, 0.0, 0.5, 1.0, 1.0])), rtol=1e-13)


def test_dividend_scaled_market_scales_the_yield():
    base = FlatMarket(r=0.03, q=0.02)
    T = np.linspace(0.0, 6.0, 61)
    np.testing.assert_allclose(risk.dividend_scaled_market(base, 1.0).fwd(T), base.fwd(T), rtol=1e-13)
    np.testing.assert_allclose(risk.dividend_scaled_market(base, 0.0).fwd(T), SPOT * np.exp(0.03 * T), rtol=1e-12)
    cut = risk.dividend_scaled_market(base, 0.7)
    np.testing.assert_allclose(cut.fwd(T), SPOT * np.exp((0.03 - 0.7 * 0.02) * T), rtol=1e-12)
    assert float(cut.fwd(0.0)) == pytest.approx(SPOT)


@needs_market
def test_forward_wrapper_is_accepted_by_pricer_and_prices_like_the_base_when_unshifted(market):
    spec = AutocallSpec()
    wrapped = risk.ForwardShiftedMarket(market, lambda T: np.zeros_like(np.asarray(T, dtype=float)))
    a, b = price(market, spec, mc=SMALL_MC), price(wrapped, spec, mc=SMALL_MC)
    assert a["price"] == b["price"] and a["coupon"] == b["coupon"]
    bumped = risk.bucket_dividend_market(market, 0.01, 0.0, 1.0)
    c = price(bumped, spec, mc=SMALL_MC)
    assert c["price"] != a["price"]
    T = np.array([0.5, 1.0, 3.0])
    np.testing.assert_allclose(bumped.fwd(T) / market.fwd(T), np.exp(-0.01 * np.array([0.5, 1.0, 1.0])), rtol=1e-13)
    assert risk.note_values(risk.note_paths(market, spec, 1.0, SMALL_MC), market, spec).mean() == pytest.approx(a["price"])


@needs_market
def test_five_yearly_buckets_equal_the_snapshot_parallel_dividend_bump(market):
    d = 0.001
    m = market
    for i in range(5):
        m = risk.bucket_dividend_market(m, d, float(i), float(i + 1))
    par = market.bumped(div_shift=d)  # sticky moneyness: forward F exp(-d T), same surface
    T = np.linspace(0.01, 5.0, 100)
    np.testing.assert_allclose(m.fwd(T), par.fwd(T), rtol=1e-12)
    np.testing.assert_array_equal(m.df(T), par.df(T))
    k = np.array([-0.3, 0.0, 0.2])
    np.testing.assert_allclose(m.local_vol(k, 2.0), par.local_vol(k, 2.0), rtol=1e-12)


# Theta roll


def test_rolled_values_with_zero_dt_reproduces_the_inception_values():
    m = FlatMarket()
    spec = AutocallSpec(coupon_rate=0.067)
    v0 = risk.note_values(risk.note_paths(m, spec, 1.0, SMALL_MC), m, spec)
    np.testing.assert_array_equal(risk.rolled_values(m, spec, 0.0, 1.0, SMALL_MC), v0)
    v_dt = risk.rolled_values(m, spec, risk.THETA_DT, 1.0, SMALL_MC)
    assert v_dt.shape == v0.shape and np.isfinite(v_dt).all()
    theta, se = risk.estimate(v_dt - v0, SMALL_MC)
    assert abs(theta) < 0.01  # one week of carry on a 98% note, not a repricing
    with pytest.raises(ValueError):
        risk.rolled_values(m, spec, 1.0, 1.0, SMALL_MC)


def test_theta_dt_keeps_the_daily_euler_step():
    assert REFERENCE_MC["steps_per_year"] * (1.0 - risk.THETA_DT) == pytest.approx(round(REFERENCE_MC["steps_per_year"] * (1.0 - risk.THETA_DT)))


# Bucketed vega


def test_vol_change_by_bucket_on_synthetic_quotes():
    T = np.array([0.5, 1.0, 1.4, 2.0, 2.5, 4.0, 8.0])
    change = np.array([1.0, 1.0, 0.8, 0.10, -0.10, -0.05, 0.0])
    out = risk.vol_change_by_bucket(T, change, ((0.0, 1.5), (1.5, 3.0), (3.0, 6.0), (6.0, 10.0)))
    assert [o["n_quotes"] for o in out] == [3, 2, 1, 1]
    np.testing.assert_allclose([o["mean_change_vol_points"] for o in out], [2.8 / 3, 0.0, -0.05, 0.0])
    np.testing.assert_allclose([o["max_abs_change_vol_points"] for o in out], [1.0, 0.10, 0.05, 0.0])
    empty = risk.vol_change_by_bucket(T, change, ((20.0, 30.0),))
    assert empty[0]["n_quotes"] == 0 and empty[0]["mean_change_vol_points"] is None


@needs_market
def test_bucket_vol_market_shifts_only_the_bucket_quotes_and_refits(market):
    bumped, diag = risk.bucket_vol_market(market, 0.01, 1.5, 3.0)
    q0, q1 = market.quotes, bumped.quotes
    inside = (q0.T >= 1.5) & (q0.T < 3.0)
    np.testing.assert_allclose(q1.iv[inside], q0.iv[inside] + 0.01, atol=1e-15)
    np.testing.assert_array_equal(q1.iv[~inside], q0.iv[~inside])
    np.testing.assert_array_equal(q1.K, q0.K)
    assert bumped.refit is not None and bumped.refit.success
    assert diag["n_quotes_inside"] == int(inside.sum()) and diag["n_quotes_inside"] + diag["n_quotes_outside"] == q0.n
    assert abs(diag["mean_change_inside_vol_points"] - 1.0) < 0.2
    assert abs(diag["mean_change_outside_vol_points"]) < 0.1
    by_bucket = diag["change_by_bucket"]
    assert [tuple(b["bucket_years"]) for b in by_bucket] == list(risk.VEGA_BUCKETS)
    assert by_bucket[1]["mean_change_vol_points"] == pytest.approx(diag["mean_change_inside_vol_points"])
    assert sum(b["n_quotes"] for b in by_bucket) == q0.n
    T = np.linspace(0.0, 9.0, 10)
    np.testing.assert_array_equal(bumped.fwd(T), market.fwd(T))
    with pytest.raises(ValueError):
        risk.bucket_vol_market(market, 0.01, 20.0, 30.0)


# Smoke runs of the main functions (2,000 paths)


@needs_market
def test_smoke_exposures_profiles_and_scenarios_on_the_market(market):
    spec = AutocallSpec(coupon_rate=0.067)
    v0 = risk.note_values(risk.note_paths(market, spec, 1.0, SMALL_MC), market, spec)
    v_up = risk.note_values(risk.note_paths(market, spec, 1.01, SMALL_MC), market, spec)
    v_dn = risk.note_values(risk.note_paths(market, spec, 0.99, SMALL_MC), market, spec)
    delta, delta_se = risk.central_difference(v_up, v_dn, SMALL_MC)
    assert np.isfinite(delta) and delta_se > 0
    gamma, _ = risk.second_difference(v_up, v0, v_dn, SMALL_MC)
    assert np.isfinite(gamma)
    v_s = risk.note_values(risk.note_paths(market, spec, 0.8, SMALL_MC), market, spec)
    row = risk.scenario_pnl(v0, v_s, v_up, v_dn, -0.20, SMALL_MC)
    assert row["unhedged_eur"] == pytest.approx(-1e7 * (v_s - v0).mean())
    assert row["delta_hedged_eur"] == pytest.approx(row["unhedged_eur"] + row["futures_pnl_eur"])
    v_roll = risk.rolled_values(market, spec, risk.THETA_DT, 1.0, SMALL_MC)
    theta, theta_se = risk.estimate(v_roll - v0, SMALL_MC)
    assert np.isfinite(theta) and theta_se > 0
    crisis = risk.dividend_scaled_market(market, 0.7)
    assert float(crisis.fwd(5.0)) > float(market.fwd(5.0))  # fewer dividends: higher forward
    v_c = risk.note_values(risk.note_paths(crisis, spec, 0.6, SMALL_MC), crisis, spec)
    assert v_c.mean() < v0.mean()


def test_significance_flags_exposures_beyond_two_standard_errors():
    assert risk.significance(3.0, 1.0) == {"z": 3.0, "significant": True}
    assert risk.significance(-2.0, 1.0) == {"z": -2.0, "significant": True}  # the threshold is inclusive
    assert risk.significance(1.5, 1.0) == {"z": 1.5, "significant": False}
    assert risk.significance(1.5, 0.0) == {"z": None, "significant": None}
    assert risk.significance(1.5, float("nan")) == {"z": None, "significant": None}
    assert risk.significance(1.5, 1.0, threshold=1.0)["significant"] is True


def test_bank_block_and_side_state_a_sign_only_when_significant():
    rr = _run_risk_script()
    b = rr.bank_block(-0.002, 0.0001, "per 1% of spot")
    assert b["bank_eur_per_10m"] == pytest.approx(20_000.0) and b["bank_stderr_eur_per_10m"] == pytest.approx(1_000.0)
    assert b["z"] == pytest.approx(20.0) and b["significant"] is True
    assert rr.side(5_000.0, 1_000.0) == "long" and rr.side(-5_000.0, 1_000.0) == "short"
    weak = rr.side(1_000.0, 1_000.0)
    assert weak.startswith("long (not significant: z = +1.0") and f"within {risk.SIGNIFICANCE_Z:g} standard errors" in weak


def test_theta_reading_separates_the_discount_unwind():
    rr = _run_risk_script()
    g = {"gamma_per_1pct_spot_squared": -1e-4, "gamma_stderr": 1e-6, "vega_per_vol_point": -1e-3, "vega_stderr": 1e-5}  # bank long gamma and vega
    # note values per unit of notional: theta = unwind + net
    text = rr.theta_reading(0.0012, 1e-5, 0.0010, 1e-6, 0.0002, 1e-5, g)
    assert "-12,000 EUR" in text and "-10,000 EUR" in text and "-2,000 EUR" in text and "discount unwind" in text
    assert "the bank pays time decay" in text
    flat = rr.theta_reading(0.0010, 1e-5, 0.0010, 1e-6, 0.00001, 1e-5, g)
    assert f"the sign is not resolved at {risk.SIGNIFICANCE_Z:g} standard errors" in flat and "pays time decay" not in flat


def test_rolled_perf_discounted_at_the_rolled_dates_gives_the_rolled_values():
    m = FlatMarket()
    spec = AutocallSpec(coupon_rate=0.067)
    perf = risk.rolled_perf(m, spec, risk.THETA_DT, 1.0, SMALL_MC)
    rolled = risk.rolled_values(m, spec, risk.THETA_DT, 1.0, SMALL_MC)
    np.testing.assert_array_equal(risk.path_values(perf, spec, m.df(spec.obs_times() - risk.THETA_DT)), rolled)
    kept = risk.path_values(perf, spec, m.df(spec.obs_times()))
    unwind, _ = risk.estimate(rolled - kept, SMALL_MC)
    assert unwind > 0.0  # same cash flows, discounted over dt less: worth more


def _vstoxx_frame(shifts: dict, pre_days: int = 10, stress_days: int = 30) -> pd.DataFrame:
    pre = pd.bdate_range(risk.CRISIS_2008_VSTOXX["pre"][0], periods=pre_days)
    stress = pd.bdate_range(risk.CRISIS_2008_VSTOXX["stress"][0], periods=stress_days)
    idx = pre.append(stress)
    return pd.DataFrame({c: np.r_[np.full(pre_days, 20.0), np.full(stress_days, 20.0 + d)] for c, d in shifts.items()}, index=idx)


def test_vstoxx_2008_shift_measures_each_sub_index_between_the_two_windows():
    cols = risk.CRISIS_2008_VSTOXX["columns"]
    shifts = {c: 40.0 - 3.0 * i for i, c in enumerate(cols)}
    rows = risk.vstoxx_2008_shift(_vstoxx_frame(shifts))
    assert [r["sub_index"] for r in rows] == list(cols)
    assert [r["shift_vol_points"] for r in rows] == pytest.approx([shifts[c] for c in cols])
    assert all(r["n_days_pre"] == 10 and r["n_days_stress"] == 30 for r in rows)
    with pytest.raises(ValueError, match="missing"):
        risk.vstoxx_2008_shift(_vstoxx_frame({c: 10.0 for c in cols[:-1]}))
    with pytest.raises(ValueError, match="fewer than"):
        risk.vstoxx_2008_shift(_vstoxx_frame(shifts, pre_days=3))


def test_tenor_shift_function_is_linear_between_tenors_and_flat_outside():
    rows = [{"tenor_years": 2.0, "shift_vol_points": 10.0}, {"tenor_years": 0.5, "shift_vol_points": 30.0}, {"tenor_years": 1.0, "shift_vol_points": 20.0}]
    f = risk.tenor_shift_function(rows)
    assert f(np.array([0.1, 0.5, 0.75, 1.5, 2.0, 5.0])) == pytest.approx([0.30, 0.30, 0.25, 0.15, 0.10, 0.10])
    with pytest.raises(ValueError, match="distinct"):
        risk.tenor_shift_function(rows + [{"tenor_years": 1.0, "shift_vol_points": 5.0}])


def test_scenario_pnl_reports_the_standard_error_of_the_futures_leg():
    rng = np.random.default_rng(3)
    n = 2_000
    base = 0.98 + 0.01 * rng.standard_normal(n)
    up, dn = base + 0.004 + 0.001 * rng.standard_normal(n), base - 0.004 + 0.001 * rng.standard_normal(n)
    out = risk.scenario_pnl(base, base - 0.05, up, dn, -0.30, SMALL_MC)
    hedge = 0.5 * (up - dn) * risk.NOTIONAL * (-0.30 / 0.01)
    f, f_se = risk.estimate(hedge, SMALL_MC)
    assert out["futures_pnl_eur"] == pytest.approx(f) and out["futures_pnl_stderr"] == pytest.approx(f_se) and f_se > 0
    assert out["delta_hedged_eur"] == pytest.approx(out["unhedged_eur"] + out["futures_pnl_eur"])


def test_smoke_worst_of_exposures():
    spec = AutocallSpec(coupon_rate=0.067)
    corr = np.array([[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]])
    out = risk.worst_of_exposures([0.25, 0.30, 0.24], corr, 0.03, [0.02, 0.02, 0.02], spec, 0.98, 0.05, 0.01, SMALL_MC)
    assert out["dividend_shift"] == pytest.approx(0.001) and out["dividend_per_10bp_all_stocks"]["shift"] == pytest.approx(0.001)
    assert len(out["dividend_per_10bp_by_stock"]) == 3
    for e in [out["correlation_per_plus_0_05_parallel"], out["dividend_per_10bp_all_stocks"], *out["vol_per_vol_point_by_stock"], *out["dividend_per_10bp_by_stock"]]:
        assert e["bank_eur"] == pytest.approx(-1e7 * e["note_per_unit_notional"])
        assert e["z"] == pytest.approx(e["bank_eur"] / e["bank_stderr"]) and e["significant"] == (abs(e["z"]) >= risk.SIGNIFICANCE_Z)
    # a higher dividend yield lowers every forward: the worst-of is worth less to the client
    assert out["dividend_per_10bp_all_stocks"]["note_per_unit_notional"] < 0
    assert out["coupon"] > 0.067 and out["coupon_stderr"] > 0  # worst-of pays more than the single index
    assert out["price_at_coupon"] == pytest.approx(0.98, abs=1e-9)  # the coupon is solved on these paths
    c = out["correlation_per_plus_0_05_parallel"]
    assert c["bank_eur"] == pytest.approx(-1e7 * c["note_per_unit_notional"]) and c["bank_stderr"] > 0
    assert len(out["vol_per_vol_point_by_stock"]) == 3
    for v in out["vol_per_vol_point_by_stock"]:
        assert v["bank_eur"] == pytest.approx(-1e7 * v["note_per_unit_notional"])




def test_metrics_file_has_the_expected_keys():
    path = METRICS / "risk.json"
    if not path.exists():
        pytest.skip("results/metrics/risk.json missing: run scripts/run_risk.py")
    d = json.loads(path.read_text())
    for key in ("generated_by", "assumptions", "sign_convention", "coupon", "mc", "exposures_inception", "hedges_per_10m", "profiles", "vega_by_maturity_bucket", "worst_of", "scenarios", "figures"):
        assert key in d, key
    assert d["generated_by"] == "scripts/run_risk.py" and isinstance(d["assumptions"], list) and d["assumptions"]
    e = d["exposures_inception"]
    for key in ("delta", "gamma", "vega", "rho_sticky_moneyness", "rho_sticky_strike", "dividend_sticky_moneyness", "dividend_sticky_strike", "theta_1w"):
        assert "bank_stderr_eur_per_10m" in e[key] and e[key]["bank_stderr_eur_per_10m"] > 0
        assert e[key]["bank_eur_per_10m"] == pytest.approx(-1e7 * e[key]["note_per_unit_notional"])
    assert len(e["dividend_by_year"]) == 5 and "z" in e["dividend_by_year_check"]
    assert e["theta_1w"]["horizon_years"] == pytest.approx(risk.THETA_DT) and e["theta_1w"]["convention"]
    assert d["mc"]["model"] == "local_vol" and d["mc"]["n_paths"] == REFERENCE_MC["n_paths"] and d["mc"]["steps_per_year"] == REFERENCE_MC["steps_per_year"]
    h = d["hedges_per_10m"]
    assert h["delta"]["contracts"] == pytest.approx(-e["delta"]["bank_eur_per_10m"] / (0.01 * d["market"]["spot"]) / 10.0)
    dv = h["dividend"]["parallel_sticky_moneyness"]
    assert dv["contracts_strip_total"] == pytest.approx(5.0 * dv["contracts_per_year"])
    assert len(h["dividend"]["by_year_contracts"]) == 5
    assert set(d["profiles"]) >= {"reference", "barrier_50", "no_autocall", "vega_sign_explanation", "vega_sign_regions"}
    assert len(d["profiles"]["reference"]["bank_vega_eur_per_vol_point"]) == len(risk.SPOT_LEVELS)
    vb = d["vega_by_maturity_bucket"]
    assert len(vb["buckets"]) == len(risk.VEGA_BUCKETS) and "sum_minus_parallel" in vb and "leakage_matrix_vol_points" in vb
    assert np.asarray(vb["leakage_matrix_vol_points"]["values"]).shape == (len(risk.VEGA_BUCKETS), len(risk.VEGA_BUCKETS))
    assert "resolution" in vb
    assert "explanation" in d["worst_of"] and "correlation_per_plus_0_05_parallel" in d["worst_of"]
    assert "REALISED" in d["worst_of"]["inputs"]["warning"]
    if d["worst_of"].get("coupon_vs_sensitivity_json"):
        assert d["worst_of"]["coupon_vs_sensitivity_json"]["identical_to_1e-12"] is True
    assert len(d["scenarios"]["table"]) == len(risk.SCENARIO_SPOT) * len(risk.SCENARIO_VOL)
    assert "crisis_2008_like" in d["scenarios"] and "not_captured" in d["scenarios"]
    cross = d.get("cross_check_pricing_json")
    if cross and cross.get("comparable", True):
        assert cross["all_same_sign"] is True
        if cross["same_mc_settings"]:
            assert cross["max_abs_difference_per_unit_notional"] < 1e-12


def _run_risk_script():
    """Import scripts/run_risk.py as a module (its main() is not run)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_risk.py"
    spec = importlib.util.spec_from_file_location("_script_run_risk", path)
    run_risk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_risk)
    return run_risk


def test_cross_check_assumption_follows_the_cross_check_outcome():
    """The risk.json assumption on pricing.json's Greeks is generated from cross_check_pricing_json, not typed."""
    run_risk = _run_risk_script()
    mc = dict(REFERENCE_MC)
    same = run_risk.cross_check_assumption({"pricing_json_mc": mc, "risk_mc": mc, "same_mc_settings": True, "max_abs_difference_per_unit_notional": 0.0})
    assert "reproduction check" in same and f"steps_per_year {mc['steps_per_year']}" in same and "treats the two runs as independent" not in same
    other_mc = {**mc, "steps_per_year": 52}
    # same seed on another grid: the runs share random streams, so they are not independent
    other = run_risk.cross_check_assumption({"pricing_json_mc": other_mc, "risk_mc": mc, "same_mc_settings": False, "max_abs_difference_per_unit_notional": 1e-3})
    assert "share random streams" in other and "understates |z|" in other and "steps_per_year 52" in other
    assert "treats the two runs as independent" not in other and "reproduction" not in other
    flagged = run_risk.cross_check_assumption({"pricing_json_mc": other_mc, "risk_mc": mc, "same_mc_settings": False, "independent_runs": False, "max_abs_difference_per_unit_notional": 1e-3})
    assert "share random streams" in flagged
    seeded = {**other_mc, "seed": mc["seed"] + 1}
    indep = run_risk.cross_check_assumption({"pricing_json_mc": seeded, "risk_mc": mc, "same_mc_settings": False, "max_abs_difference_per_unit_notional": 1e-3})
    assert "treats the two runs as independent" in indep and "share random streams" not in indep
    assert run_risk.shared_streams(other_mc, mc) is True and run_risk.shared_streams(seeded, mc) is False
    assert "missing" in run_risk.cross_check_assumption(None)
    blocked = run_risk.cross_check_assumption(run_risk.not_comparable_block("the greeks block of pricing.json is null", None))
    assert blocked == "No cross-check against pricing.json: the greeks block of pricing.json is null."
    batch = run_risk.cross_check_assumption({"pricing_json_mc": {**mc, "batch_size": 6_000}, "risk_mc": mc, "same_mc_settings": False, "max_abs_difference_per_unit_notional": 1e-3})
    assert "batch_size 6000" in batch and f"batch_size {run_risk.DEFAULT_BATCH_SIZE}" in batch


# Synthetic note sensitivities and pricing.json greeks.
_NOTE_KEYS = ("delta", "gamma", "vega", "rho_sticky_moneyness", "dividend_sticky_moneyness", "rho_sticky_strike", "dividend_sticky_strike")
_FAKE_NOTE = {k: {"note_per_unit_notional": 0.001 * (i + 1), "note_stderr": 1e-5} for i, k in enumerate(_NOTE_KEYS)}


def _fake_greeks(mc: dict) -> dict:
    entry = lambda v: {"per_unit_notional": v, "stderr": 1e-5}  # noqa: E731
    table = {"delta": entry(0.001), "gamma": entry(0.002), "vega": entry(0.003), "rho": entry(0.004), "dividend": entry(0.005)}
    return {"mc": dict(mc), "coupon_rate": _FAKE_COUPON, "sticky_moneyness": table, "sticky_strike": {"rho": entry(0.006), "dividend": entry(0.007)}}


_FAKE_MARKET = {"valuation_date": "2026-10-23", "spot": 6068.22}
_FAKE_COUPON = 0.067


def _cross(run_risk) -> dict:
    return run_risk.cross_check_pricing_json(_FAKE_NOTE, _FAKE_MARKET["valuation_date"], _FAKE_MARKET["spot"], _FAKE_COUPON)


@pytest.mark.parametrize(
    "pricing, reason",
    [
        (None, "does not exist"),
        ({**_FAKE_MARKET, "coupon_quoted": 0.067, "greeks": None}, "null (run_pricing.py --skip-greeks)"),
        ({**_FAKE_MARKET, "coupon_quoted": 0.067}, "is missing"),
        ({**_FAKE_MARKET, "greeks": {"coupon_rate": _FAKE_COUPON, "sticky_moneyness": {}, "sticky_strike": {}}}, "greeks.mc"),
        ({**_FAKE_MARKET, "greeks": {"mc": dict(REFERENCE_MC), "coupon_rate": _FAKE_COUPON, "sticky_moneyness": {}, "sticky_strike": {"rho": None}}}, "none of the Greeks"),
        # a pricing.json of another market or coupon describes another note: no reproduction claim, no z
        ({"valuation_date": "2026-10-30", "spot": 6068.22, "greeks": _fake_greeks(REFERENCE_MC)}, "describes the market of 2026-10-30"),
        ({"valuation_date": "2026-10-23", "spot": 6000.0, "greeks": _fake_greeks(REFERENCE_MC)}, "spot 6000.0"),
        ({"greeks": _fake_greeks(REFERENCE_MC)}, "describes the market of None"),
        ({**_FAKE_MARKET, "greeks": {**_fake_greeks(REFERENCE_MC), "coupon_rate": 0.0675}}, "Greeks are at the coupon 0.0675"),
    ],
)
def test_cross_check_degrades_to_an_explicit_not_comparable_block(monkeypatch, pricing, reason):
    """pricing.json without usable Greeks, or of another market or coupon, gives comparable False and the reason: no exception, no number."""
    run_risk = _run_risk_script()
    monkeypatch.setattr(run_risk, "load_json", lambda name: pricing)
    cross = _cross(run_risk)
    assert cross["comparable"] is False and reason in cross["reason"] and reason in cross["note"]
    assert cross["rows"] == {} and cross["same_mc_settings"] is None and cross["max_abs_z"] is None and cross["max_abs_difference_per_unit_notional"] is None
    assert cross["risk_mc"] == dict(run_risk.MC)
    assert run_risk.cross_check_assumption(cross).startswith("No cross-check against pricing.json: ")
    json.dumps(cross)  # serialisable as written to risk.json


def test_cross_check_compares_the_batch_size_and_lists_missing_greeks(monkeypatch):
    run_risk = _run_risk_script()
    same = _fake_greeks(run_risk.MC)
    monkeypatch.setattr(run_risk, "load_json", lambda name: {**_FAKE_MARKET, "greeks": same})
    cross = _cross(run_risk)
    assert "comparable" not in cross and cross["same_mc_settings"] is True and "missing_in_pricing_json" not in cross
    assert cross["max_abs_difference_per_unit_notional"] == 0.0 and cross["max_abs_z"] == 0.0
    # an explicit default batch size is the same paths; another batch size gives other paths
    for batch, expected in ((run_risk.DEFAULT_BATCH_SIZE, True), (6_000, False)):
        g = _fake_greeks({**run_risk.MC, "batch_size": batch})
        monkeypatch.setattr(run_risk, "load_json", lambda name, g=g: {**_FAKE_MARKET, "greeks": g})
        assert _cross(run_risk)["same_mc_settings"] is expected, batch
    partial = _fake_greeks(run_risk.MC)
    del partial["sticky_strike"]
    monkeypatch.setattr(run_risk, "load_json", lambda name: {**_FAKE_MARKET, "greeks": partial})
    cross = _cross(run_risk)
    assert cross["missing_in_pricing_json"] == ["rho_sticky_strike", "dividend_sticky_strike"] and len(cross["rows"]) == 5


def test_cross_check_reproduces_the_published_block_on_the_current_files(monkeypatch):
    """On the current pricing.json the cross-check rebuilds the block and assumption written in risk.json.

    Note sensitivities come from risk.json (risk_note_per_unit_notional, risk_stderr). A difference means run_risk.py would
    now write another block for the same inputs."""
    risk_path, pricing_path = METRICS / "risk.json", METRICS / "pricing.json"
    if not (risk_path.exists() and pricing_path.exists()):
        pytest.skip("results/metrics/risk.json or pricing.json missing")
    published = json.loads(risk_path.read_text())["cross_check_pricing_json"]
    if not published or published.get("comparable", True) is False:
        pytest.skip("risk.json holds no comparable cross-check")
    run_risk = _run_risk_script()
    pairs = run_risk.CROSS_CHECK_PAIRS
    note = {pairs[name][2]: {"note_per_unit_notional": r["risk_note_per_unit_notional"], "note_stderr": r["risk_stderr"]} for name, r in published["rows"].items()}
    risk_metrics = json.loads(risk_path.read_text())
    rebuilt = run_risk.cross_check_pricing_json(note, risk_metrics["market"]["valuation_date"], risk_metrics["market"]["spot"], risk_metrics["spec"]["coupon_rate"])
    assert_json_close(json.loads(json.dumps(rebuilt, default=float)), published)
    assumptions = risk_metrics["assumptions"]
    assert run_risk.cross_check_assumption(rebuilt) in assumptions


def test_rolled_values_need_the_steps_per_year_of_their_setting():
    m, spec = FlatMarket(), AutocallSpec(coupon_rate=0.067)
    with pytest.raises(KeyError, match="steps_per_year"):
        risk.rolled_values(m, spec, risk.THETA_DT, 1.0, {k: v for k, v in SMALL_MC.items() if k != "steps_per_year"})


# Scenario forwards and the coupon of pricing.json


class ZeroVolMarket(FlatMarket):
    """FlatMarket with a zero local vol: the simulated level is the forward exactly."""

    def local_vol(self, k, t):
        return np.zeros_like(np.asarray(k, dtype=float))


def test_scenario_forwards_scale_the_forward_with_the_spot_move_as_the_simulation_does():
    """The 2008-like fields: the forward after the shock is (1 + move) x the scenario curve's forward, not the forward at the pre-shock spot."""
    before = FlatMarket(r=0.03, q=0.02)
    after = risk.dividend_scaled_market(before, 0.7)
    f = risk.scenario_forwards(before, after, -0.40, 5.0)
    assert f["spot_after"] == pytest.approx(0.6 * SPOT)
    assert f["forward_5y_before"] == pytest.approx(SPOT * np.exp(0.01 * 5.0))
    assert f["forward_5y_before_over_spot_before"] == pytest.approx(np.exp(0.01 * 5.0))
    assert f["forward_5y_after"] == pytest.approx(0.6 * SPOT * np.exp((0.03 - 0.7 * 0.02) * 5.0))
    assert f["forward_5y_after_over_spot_after"] == pytest.approx(np.exp((0.03 - 0.7 * 0.02) * 5.0))  # the growth, independent of the spot move
    assert f["forward_5y_after"] != pytest.approx(float(after.fwd(5.0)))  # differs from the forward at the pre-shock spot
    spec = AutocallSpec(coupon_rate=0.067)
    assert spec.obs_times()[-1] == pytest.approx(5.0)
    # zero vol: the simulated maturity level equals the reported forward exactly
    calm = risk.dividend_scaled_market(ZeroVolMarket(r=0.03, q=0.02), 0.7)
    perf = risk.note_paths(calm, spec, 0.6, SMALL_MC)
    np.testing.assert_allclose(SPOT * perf[:, -1], f["forward_5y_after"], rtol=1e-12)
    # 20% local vol: the simulated mean level matches within Monte Carlo error (the log-Euler state is a martingale)
    mean, se = risk.estimate(SPOT * risk.note_paths(after, spec, 0.6, SMALL_MC)[:, -1], SMALL_MC)
    assert abs(mean - f["forward_5y_after"]) < 4.0 * se
    with pytest.raises(ValueError, match="inception spot"):
        risk.scenario_forwards(before, type("Shocked", (FlatMarket,), {"spot": 0.6 * SPOT})(), -0.40, 5.0)


def test_resolve_coupon_refuses_a_pricing_json_of_another_valuation_date(monkeypatch):
    run_risk = _run_risk_script()
    market = type("Snap", (), {"valuation_date": pd.Timestamp("2026-10-23").date()})()
    monkeypatch.setattr(run_risk, "load_json", lambda name: {"valuation_date": "2026-10-23", "coupon_quoted": 0.067, "coupon_solved": 0.0671})
    assert run_risk.resolve_coupon(market) == (0.067, None, "results/metrics/pricing.json: coupon_quoted")
    for stale in ({"valuation_date": "2026-10-16", "coupon_quoted": 0.067}, {"coupon_quoted": 0.067}):
        monkeypatch.setattr(run_risk, "load_json", lambda name, d=stale: d)
        with pytest.raises(SystemExit, match="re-run scripts/run_pricing.py") as exc:
            run_risk.resolve_coupon(market)
        assert f"market of {stale.get('valuation_date')}" in str(exc.value) and "snapshot is of 2026-10-23" in str(exc.value)
    # no usable coupon in pricing.json: solved here (pricer stubbed), whatever the file's date
    monkeypatch.setattr(run_risk, "load_json", lambda name: {"valuation_date": "2026-10-16", "coupon_quoted": None})
    monkeypatch.setattr(run_risk, "price", lambda m, spec, mc: {"coupon": 0.068, "coupon_stderr": 7e-5})
    coupon, se, source = run_risk.resolve_coupon(market)
    assert (coupon, se) == (0.068, 7e-5) and source.startswith("solved here")


def test_crisis_definition_is_generated_from_the_scenario_parameters_and_names_the_shocked_forward():
    run_risk = _run_risk_script()
    text = run_risk.crisis_definition(risk.CRISIS_2008)
    assert text.startswith("spot -40%, every quoted implied vol +25 vol points then refit, dividend yield cut by 30%")
    assert "F' = S DF^-0.3 (F/S)^0.7 with S the pre-shock spot" in text and "the forward after the shock is (1 + move) F' (forward_5y_after)" in text
    assert "dividend amounts fall by about 58%" in text  # 1 - 0.6 x 0.7
    other = run_risk.crisis_definition({"spot": -0.30, "vol": 0.15, "dividend_scale": 0.5})
    assert other.startswith("spot -30%, every quoted implied vol +15 vol points then refit, dividend yield cut by 50%") and "DF^-0.5 (F/S)^0.5" in other and "fall by about 65%" in other


def test_published_crisis_forwards_follow_the_scenario_definition():
    """risk.json: the shocked forward is (1 + move) x the dividend-scaled forward, so its growth is DF^-(1 - s) (F/S)^s of the inception market."""
    path = METRICS / "risk.json"
    if not path.exists():
        pytest.skip("results/metrics/risk.json missing: run scripts/run_risk.py")
    d = json.loads(path.read_text())
    c, m = d["scenarios"]["crisis_2008_like"], d["market"]
    s = c["dividend_scale"]
    assert c["spot_after"] == pytest.approx(m["spot"] * (1.0 + c["spot_move"]), rel=1e-12)
    assert c["forward_5y_before"] == pytest.approx(m["forward_5y"], rel=1e-12)
    assert c["forward_5y_after_over_spot_after"] == pytest.approx(c["forward_5y_after"] / c["spot_after"], rel=1e-12)
    assert c["forward_5y_after_over_spot_after"] == pytest.approx(m["df_5y"] ** -(1.0 - s) * c["forward_5y_before_over_spot_before"] ** s, rel=1e-10)


# Crisis attribution and the 2020-like scenario


def _paired_values(rng, n: int, scale: float) -> np.ndarray:
    """Path-value noise of an antithetic-layout sample (even length)."""
    return rng.normal(0.0, scale, n)


def test_pnl_attribution_adds_up_exactly_with_paired_standard_errors():
    rng = np.random.default_rng(11)
    n = 2000
    v_base = 0.98 + _paired_values(rng, n, 0.05)
    d_spot, d_vol, d_div = (-0.30 + _paired_values(rng, n, 0.02)), (-0.05 + _paired_values(rng, n, 0.01)), (0.004 + _paired_values(rng, n, 0.002))
    interaction = 0.02 + _paired_values(rng, n, 0.004)
    v_full = v_base + d_spot + d_vol + d_div + interaction
    v_up, v_dn = v_base + 0.004 + _paired_values(rng, n, 0.0005), v_base - 0.004 + _paired_values(rng, n, 0.0005)
    out = risk.pnl_attribution(v_base, v_full, v_base + d_spot, v_base + d_vol, v_base + d_div, v_up, v_dn, -0.30, SMALL_MC, 1e7)
    for name, d in (("spot", d_spot), ("vol", d_vol), ("dividend", d_div)):
        mean, se = risk.estimate(-d * 1e7, SMALL_MC)
        assert out[name]["eur"] == pytest.approx(mean, rel=1e-12) and out[name]["stderr"] == pytest.approx(se, rel=1e-12) and se > 0
    assert out["cross"]["eur"] == pytest.approx(-risk.estimate(interaction * 1e7, SMALL_MC)[0], rel=1e-9)
    assert out["cross"]["stderr"] == pytest.approx(risk.estimate(interaction * 1e7, SMALL_MC)[1], rel=1e-9) and out["cross"]["stderr"] > 0  # the SE of the residual path-wise, not a combination of SEs
    # the four components add up to the total exactly (rounding)
    assert out["sum_minus_total_eur"] == pytest.approx(0.0, abs=1e-6)
    assert sum(out[k]["eur"] for k in ("spot", "vol", "dividend", "cross")) == pytest.approx(out["total"]["eur"], abs=1e-6)
    # the total and the hedged total are those of scenario_pnl on the same vectors
    ref = risk.scenario_pnl(v_base, v_full, v_up, v_dn, -0.30, SMALL_MC, 1e7)
    assert out["total"]["eur"] == pytest.approx(ref["unhedged_eur"], rel=1e-12) and out["total"]["stderr"] == pytest.approx(ref["unhedged_stderr"], rel=1e-12)
    assert out["total_delta_hedged"]["eur"] == pytest.approx(ref["delta_hedged_eur"], rel=1e-12)
    assert out["futures_hedge"]["eur"] == pytest.approx(ref["futures_pnl_eur"], rel=1e-12)
    assert out["spot_net_of_futures"]["eur"] == pytest.approx(out["spot"]["eur"] + out["futures_hedge"]["eur"], rel=1e-12)
    # without interaction the cross term is zero with a zero standard error
    additive = risk.pnl_attribution(v_base, v_base + d_spot + d_vol + d_div, v_base + d_spot, v_base + d_vol, v_base + d_div, v_up, v_dn, -0.30, SMALL_MC, 1e7)
    assert abs(additive["cross"]["eur"]) < 1e-6 and additive["cross"]["stderr"] < 1e-6


def test_peak_to_trough_is_measured_from_the_window_only():
    idx = pd.bdate_range("2020-01-01", "2020-04-30")
    close = pd.Series(100.0, index=idx)
    close["2020-01-15"] = 130.0  # a higher close before the window: ignored
    close["2020-02-03"] = 50.0  # a lower close before the peak: ignored
    close["2020-02-19"] = 120.0
    close["2020-03-18"] = 70.0
    close["2020-04-20"] = 30.0  # after the window: ignored
    r = risk.peak_to_trough(close, "2020-02-01", "2020-03-31", min_days=20)
    assert (r["peak_date"], r["trough_date"]) == ("2020-02-19", "2020-03-18")
    assert r["peak"] == 120.0 and r["trough"] == 70.0 and r["spot_move"] == pytest.approx(70.0 / 120.0 - 1.0)
    with pytest.raises(ValueError, match="fewer than"):
        risk.peak_to_trough(close, "2020-02-01", "2020-02-07", min_days=20)
    rising = pd.Series(np.arange(1.0, 61.0), index=pd.bdate_range("2020-02-03", periods=60))
    with pytest.raises(ValueError, match="no fall after the peak"):
        risk.peak_to_trough(rising, "2020-02-01", "2020-04-30", min_days=20)


def _cumulative_points() -> pd.Series:
    idx = pd.DatetimeIndex(["2018-12-31", "2019-05-20", "2019-12-31", "2020-05-20", "2020-12-30", "2021-06-30"])
    return pd.Series([360.95, 400.0, 483.04, 520.0, 566.54, 600.0], index=idx)


def test_realised_dividend_points_are_calendar_year_increments_of_the_cumulative_file():
    pts = _cumulative_points()
    assert risk.realised_dividend_points(pts, 2019) == pytest.approx(122.09)
    assert risk.realised_dividend_points(pts, 2020) == pytest.approx(83.50)
    with pytest.raises(ValueError, match="incomplete"):
        risk.realised_dividend_points(pts, 2021)  # the last row is 30 June
    with pytest.raises(ValueError, match="no dividend-point row in 2017"):
        risk.realised_dividend_points(pts, 2018)  # no base year


def test_dividend_shock_by_year_is_anchored_on_the_realised_points_and_decays_by_assumption():
    pts = _cumulative_points()
    d = risk.dividend_shock_by_year(pts, 2019, 2020, 0.5, 5)
    first = 83.50 / 122.09 - 1.0
    assert d["year_1_shock"] == pytest.approx(first) and d["points_base_year"] == pytest.approx(122.09) and d["points_shock_year"] == pytest.approx(83.50)
    np.testing.assert_allclose(d["shock_by_year"], [first * 0.5**k for k in range(5)])
    np.testing.assert_allclose(d["scale_by_year"], 1.0 + np.array(d["shock_by_year"]))
    assert d["decay_is_assumption"] is True and d["decay_per_year"] == 0.5
    flat = risk.dividend_shock_by_year(pts, 2019, 2020, 0.0, 3)
    assert flat["shock_by_year"][1:] == [0.0, 0.0] and flat["scale_by_year"][0] == pytest.approx(1.0 + first)
    assert risk.COVID_2020["dividend_decay"] == 0.5  # the one assumed number of the scenario


def test_dividend_scaled_by_year_reduces_to_the_uniform_scaling_and_applies_each_year_alone():
    base = FlatMarket(r=0.03, q=0.02)
    edges = np.arange(6.0)
    T = np.linspace(0.0, 5.0, 101)
    uniform = risk.dividend_scaled_by_year_market(base, [0.7] * 5, edges)
    np.testing.assert_allclose(uniform.fwd(T), risk.dividend_scaled_market(base, 0.7).fwd(T), rtol=1e-12)
    assert float(uniform.fwd(0.0)) == pytest.approx(SPOT) and uniform.spot == SPOT and uniform.surface is base.surface
    np.testing.assert_array_equal(uniform.df(T), base.df(T))
    one = risk.dividend_scaled_by_year_market(base, [0.5, 1.0, 1.0, 1.0, 1.0], edges)  # the first year's yield halved, the others untouched
    T2 = np.array([0.0, 0.5, 1.0, 2.0, 5.0])
    np.testing.assert_allclose(one.fwd(T2) / base.fwd(T2), np.exp(0.5 * 0.02 * np.clip(T2, 0.0, 1.0)), rtol=1e-12)
    cut = risk.dividend_scaled_by_year_market(base, [0.5, 0.75, 1.0, 1.0, 1.0], edges)
    assert float(cut.fwd(2.0) / base.fwd(2.0)) == pytest.approx(np.exp(0.02 * (0.5 * 1.0 + 0.25 * 1.0)), rel=1e-12)
    assert np.abs(np.diff(np.log(cut.fwd(T) / base.fwd(T)))).max() < 0.02 * 0.5 * (T[1] - T[0]) + 1e-12  # forward continuous, shift slope bounded by the cut yield
    beyond = risk.dividend_scaled_by_year_market(base, [0.5] * 5, edges)
    assert float(beyond.fwd(6.0) / base.fwd(6.0)) == pytest.approx(float(beyond.fwd(5.0) / base.fwd(5.0)))  # unscaled beyond the last edge: the shift stays put
    for bad_edges, bad_scales in ((edges, [1.0] * 4), (np.arange(1.0, 7.0), [1.0] * 5), (edges, [1.0, 1.0, -0.1, 1.0, 1.0])):
        with pytest.raises(ValueError):
            risk.dividend_scaled_by_year_market(base, bad_scales, bad_edges)


def test_dividend_points_by_year_and_strip_pnl_follow_the_hedge_arithmetic():
    base = FlatMarket(r=0.03, q=0.02)
    pts = risk.dividend_points_by_year(base, np.arange(6.0))
    np.testing.assert_allclose(pts, SPOT * 0.02, rtol=1e-12)  # spot x yield per year, first order as the hedge sizing
    change = np.array([-45.0, -22.0, -11.0, -5.0, -3.0])
    assert risk.dividend_strip_pnl(-2.0, change, 1) == pytest.approx(-2.0 * 100.0 * -86.0)  # the bank sells 2 contracts per expiry: a cut earns
    assert risk.dividend_strip_pnl(-2.0, change, 2) == pytest.approx(-2.0 * 100.0 * -41.0)
    paths = risk.dividend_strip_pnl(np.array([-2.0, -1.0]), change, 2)
    np.testing.assert_allclose(paths, [8200.0, 4100.0])
    # the strip sized on a 10 bp yield exposure earns that exposure back for a 10 bp parallel cut of every year
    h = risk.dividend_futures_hedge(30_341.1, SPOT, 5.0)
    assert risk.dividend_strip_pnl(h["contracts_per_year"], np.full(5, -SPOT * 0.001), 1) == pytest.approx(30_341.1)


def test_covid_scenario_is_not_computed_without_its_inputs_and_says_why(monkeypatch):
    run_risk = _run_risk_script()
    market = type("Snap", (), {"valuation_date": pd.Timestamp("2026-10-23").date()})()
    spec = AutocallSpec(coupon_rate=0.067)
    ctx = {"inputs": None, "why_not": "FileNotFoundError: data/processed/sx5e_dividend_points.csv not found", "par_paths": None, "hedge": None}
    out = run_risk.covid_scenario(market, spec, {}, pd.DataFrame(), ctx)
    assert out == {"computed": False, "reason": ctx["why_not"]}
    assert run_risk.covid_scenario(market, spec, {}, pd.DataFrame(), None)["computed"] is False
    short = {"sx5e": pd.Series(100.0, index=pd.bdate_range("2020-02-03", periods=5)), "points": _cumulative_points()}
    out = run_risk.covid_scenario(market, spec, {}, pd.DataFrame(index=pd.DatetimeIndex([])), {"inputs": short, "why_not": None, "par_paths": None, "hedge": None})
    assert out["computed"] is False and "fewer than" in out["reason"]  # a short SX5E window gives no scenario
    assert "vstoxx_term_structure.csv absent" in run_risk.covid_scenario(market, spec, {}, None, {"inputs": short, "why_not": None, "par_paths": None, "hedge": None})["reason"]
    idx = pd.bdate_range("2020-01-01", "2020-04-30")
    close = pd.Series(100.0, index=idx)
    close["2020-02-19"], close["2020-03-18"] = 120.0, 70.0
    vs = pd.DataFrame({c: 20.0 for c in risk.COVID_2020["columns"][:-1]}, index=idx)  # V6I8 missing: no guessed shape
    out = run_risk.covid_scenario(market, spec, {}, vs, {"inputs": {"sx5e": close, "points": _cumulative_points()}, "why_not": None, "par_paths": None, "hedge": None})
    assert out["computed"] is False and "V6I8" in out["reason"]


def test_covid_definition_is_generated_from_the_measured_inputs():
    run_risk = _run_risk_script()
    c = {
        "inputs": {
            "spot": {"spot_move": -0.38274, "peak": 3865.18, "peak_date": "2020-02-19", "trough": 2385.82, "trough_date": "2020-03-18"},
            "vol": {"shift_by_tenor": [{"sub_index": "V6I1", "shift_vol_points": 94.6}, {"sub_index": "V6I8", "shift_vol_points": 21.7}]},
            "dividend": {"scale_by_year": [0.684, 0.842, 0.921], "points_shock_year": 83.5, "points_base_year": 122.1, "shock_year": 2020, "base_year": 2019, "year_1_shock": -0.316, "decay_per_year": 0.5},
        }
    }
    text = run_risk.covid_definition(c)
    assert text.startswith("spot -38.3% (SX5E peak 3,865.18 on 2020-02-19 to trough 2,385.82 on 2020-03-18")
    assert "V6I1 +94.6 to V6I8 +21.7 vol points" in text and "0.684, 0.842, 0.921" in text
    assert "realised SX5E dividend points 83.5 in 2020 against 122.1 in 2019, -31.6%" in text and "an ASSUMPTION" in text and "times 0.5 per further year" in text
    assert "dividend amounts of year 1 fall by about 58%" in text  # 1 - (1 - 0.38274) x 0.684
    other = run_risk.covid_definition({**c, "inputs": {**c["inputs"], "spot": {**c["inputs"]["spot"], "spot_move": -0.20, "peak_date": "2021-01-04"}}})
    assert other.startswith("spot -20.0% (SX5E peak 3,865.18 on 2021-01-04") and "fall by about 45%" in other


def test_load_covid_inputs_cuts_every_series_at_the_valuation_date():
    run_risk = _run_risk_script()
    if not (SX5E_PROCESSED.exists() and DIVIDEND_POINTS.exists()):
        pytest.skip("processed SX5E or dividend-point file absent")
    inputs, why = run_risk.load_covid_inputs("2026-10-23")
    assert why is None and inputs["sx5e"].index.max() <= pd.Timestamp("2026-10-23") and inputs["points"].index.max() <= pd.Timestamp("2026-10-23")
    early, _ = run_risk.load_covid_inputs("2021-06-30")
    assert early["sx5e"].index.max() <= pd.Timestamp("2021-06-30") and early["points"].index.max() <= pd.Timestamp("2021-06-30")
    spot = risk.peak_to_trough(inputs["sx5e"], *risk.COVID_2020["window"], min_days=risk.COVID_2020["min_days"])
    assert (spot["peak_date"], spot["trough_date"]) == ("2020-02-19", "2020-03-18") and -0.40 < spot["spot_move"] < -0.36
    shock = risk.dividend_shock_by_year(inputs["points"], 2019, 2020, 0.5, 5)
    assert shock["points_base_year"] == pytest.approx(122.09, abs=0.01) and shock["points_shock_year"] == pytest.approx(83.50, abs=0.01) and shock["year_1_shock"] == pytest.approx(-0.316, abs=0.001)


SX5E_PROCESSED = PROCESSED_PATH.parent / "sx5e_history.csv"
DIVIDEND_POINTS = PROCESSED_PATH.parent / "sx5e_dividend_points.csv"


def test_published_attribution_adds_up_and_the_covid_inputs_are_measured():
    path = METRICS / "risk.json"
    if not path.exists():
        pytest.skip("results/metrics/risk.json missing: run scripts/run_risk.py")
    d = json.loads(path.read_text())
    sc = d["scenarios"]
    if "attribution" not in sc["crisis_2008_like"]:
        pytest.skip("risk.json predates the crisis attribution: run scripts/run_risk.py")
    for name in ("crisis_2008_like", "crisis_2008_term_structure", "covid_2020_like"):
        block = sc[name]
        if block.get("computed") is False:
            assert block["reason"]
            continue
        a = block["attribution"]
        for comp in ("spot", "vol", "dividend", "cross", "total"):
            assert a[comp]["stderr"] >= 0.0 and np.isfinite(a[comp]["eur"]), (name, comp)
        assert all(a[comp]["stderr"] > 0.0 for comp in ("spot", "vol", "dividend", "total")), name
        assert a["sum_of_components_eur"] == pytest.approx(a["total"]["eur"], abs=1e-6), name  # the cross term is the residual
        assert abs(a["sum_minus_total_eur"]) < 1e-6
        assert a["total"]["eur"] == block["unhedged_eur"] and a["total"]["stderr"] == block["unhedged_stderr"], name  # the same path-wise vector as the scenario P&L
        assert a["total_delta_hedged"]["eur"] == pytest.approx(block["delta_hedged_eur"], rel=1e-12), name
        assert "cross = total - spot - vol - dividend" in a["definition"]
    c = sc["covid_2020_like"]
    if c.get("computed") is False:
        assert c["reason"]
        return
    spot = c["inputs"]["spot"]
    assert c["spot_move"] == spot["spot_move"] and c["inputs"]["vol"]["dates"] == [spot["peak_date"], spot["trough_date"]]
    if SX5E_PROCESSED.exists() and DIVIDEND_POINTS.exists():
        run_risk = _run_risk_script()
        inputs, _ = run_risk.load_covid_inputs(d["market"]["valuation_date"])
        again = risk.peak_to_trough(inputs["sx5e"], *risk.COVID_2020["window"], min_days=risk.COVID_2020["min_days"])
        assert {k: spot[k] for k in again} == again  # measured from data/processed/sx5e_history.csv, not typed
        shock = risk.dividend_shock_by_year(inputs["points"], 2019, 2020, risk.COVID_2020["dividend_decay"], 5)
        assert c["inputs"]["dividend"]["year_1_shock"] == shock["year_1_shock"] and c["inputs"]["dividend"]["shock_by_year"] == shock["shock_by_year"]
    div = c["inputs"]["dividend"]
    assert div["decay_is_assumption"] is True and div["scale_by_year"][0] == pytest.approx(1.0 + div["year_1_shock"])
    assert c["definition"].startswith(f"spot {100 * c['spot_move']:+.1f}%") and "ASSUMPTION" in c["definition"] and spot["peak_date"] in c["definition"]
    for key in ("unhedged_eur", "delta_hedged_eur", "dividend_leg_eur", "dividend_hedge_pnl_full_strip", "dividend_hedge_pnl_ex_current_year"):
        assert np.isfinite(c[key]) and c[key.replace("_eur", "") + "_stderr"] > 0.0, key
    h = c["dividend_hedge"]
    assert h["contracts_per_expiry_pathwise_minus_published"] == pytest.approx(0.0, abs=1e-9)
    assert h["contracts_per_expiry_published"] == d["hedges_per_10m"]["dividend"]["parallel_sticky_moneyness"]["contracts_per_year"]
    assert h["contracts_ex_current_year"] == pytest.approx(h["contracts_full_strip"] * 4 / 5)
    # the strips: contracts x EUR 100 x change of the dividend points (the bank sells, a cut earns); dropping year 1 earns less
    assert c["dividend_hedge_pnl_full_strip"] == pytest.approx(h["contracts_per_expiry"] * 100.0 * h["points_change_full_strip"], rel=1e-9)
    assert c["dividend_hedge_pnl_ex_current_year"] == pytest.approx(h["contracts_per_expiry"] * 100.0 * h["points_change_ex_current_year"], rel=1e-9)
    assert 0.0 < c["dividend_hedge_pnl_ex_current_year"] < c["dividend_hedge_pnl_full_strip"]
    assert c["dividend_leg_eur"] < 0.0  # the bank is long dividends: the cut costs it
    assert "covid_2020_like" in sc["not_captured"]
    # the strip with the spot move as well: points D_k ((1 + move) scale_k - 1), on the same path-wise contracts
    w = h["with_spot_move"]
    d_k = np.asarray(div["implied_dividend_points_by_year_at_inception"])
    np.testing.assert_allclose(w["points_change_by_year"], d_k * ((1.0 + c["spot_move"]) * np.asarray(div["scale_by_year"]) - 1.0), rtol=1e-12)
    np.testing.assert_allclose(div["points_change_by_year_at_constant_spot"], d_k * (np.asarray(div["scale_by_year"]) - 1.0), rtol=1e-12)
    assert w["dividend_hedge_pnl_full_strip_eur"] == pytest.approx(h["contracts_per_expiry"] * 100.0 * w["points_change_full_strip"], rel=1e-9)
    assert w["dividend_hedge_pnl_ex_current_year_eur"] == pytest.approx(h["contracts_per_expiry"] * 100.0 * w["points_change_ex_current_year"], rel=1e-9)
    assert w["dividend_hedge_pnl_full_strip_eur"] > c["dividend_hedge_pnl_full_strip"] > 0.0  # a spot fall also cuts the points the bank sold
    for k in ("full_strip", "ex_current_year"):
        assert w[f"dividend_hedge_pnl_{k}_stderr"] > 0.0 and w[f"delta_and_dividend_hedged_{k}_stderr"] > 0.0
        # paired: the delta-hedged note plus the strip, both path-wise
        assert w[f"delta_and_dividend_hedged_{k}_eur"] == pytest.approx(c["delta_hedged_eur"] + w[f"dividend_hedge_pnl_{k}_eur"], rel=1e-9)
        assert c[f"delta_and_dividend_hedged_{k}_eur"] == pytest.approx(c["delta_hedged_eur"] + c[f"dividend_hedge_pnl_{k}"], rel=1e-9)
    assert "sits in the delta hedge" not in h["convention"] and "constant spot" in h["convention"]


def test_short_end_check_compares_the_shortest_sub_index_with_v2tx():
    run_risk = _run_risk_script()
    idx = pd.DatetimeIndex(["2020-02-19", "2020-03-18"])
    vs = pd.DataFrame({"V2TX": [12.0, 84.0], "V6I1": [12.5, 107.0]}, index=idx)
    rows = [{"sub_index": "V6I2", "tenor_years": 2 / 12, "shift_vol_points": 72.0}, {"sub_index": "V6I1", "tenor_years": 1 / 12, "shift_vol_points": 94.5}]
    out = run_risk.short_end_check(vs, rows, ["2020-02-19", "2020-03-18"])
    assert out["shortest_sub_index"] == "V6I1" and out["shortest_sub_index_shift_vol_points"] == 94.5
    assert out["v2tx_shift_vol_points"] == pytest.approx(72.0) and out["shortest_minus_v2tx_shift_vol_points"] == pytest.approx(22.5)
    assert "+72.0" in out["reading"] and "V6I1 (placed at 1 month) +94.5" in out["reading"]
    for broken in (vs.drop(columns="V2TX"), vs.assign(V2TX=[12.0, np.nan])):
        gone = run_risk.short_end_check(broken, rows, ["2020-02-19", "2020-03-18"])
        assert gone["v2tx_shift_vol_points"] is None and "not published" in gone["reason"] and "reading" not in gone
    assert run_risk.short_end_check(vs, rows, ["2020-02-19", "2020-03-20"])["v2tx_shift_vol_points"] is None  # a date without a row


def test_published_risk_assumptions_keep_the_positions_cited_by_the_prep_sheet():
    """Assumptions 8, 11 and 16 of risk.json are quoted by index in the documents: new clauses go after them."""
    path = METRICS / "risk.json"
    if not path.exists():
        pytest.skip("results/metrics/risk.json missing: run scripts/run_risk.py")
    d = json.loads(path.read_text())
    a = d["assumptions"]
    run_risk = _run_risk_script()
    assert a[8].startswith("Significance: every bank exposure carries z") and a[11].startswith("Contrast notes (protection barrier 50%, no autocall)")
    assert a[14].startswith("Wall-clock timings") and a[16] == run_risk.cross_check_assumption(d["cross_check_pricing_json"])
    assert a[17:] == run_risk.attribution_assumptions(d["scenarios"])
    nc = d["scenarios"]["not_captured"]
    assert "not measured or sourced here" in nc and "came largely from the path" not in nc  # the causes of the 2020 losses are not stated as measured


# One-month VSTOXX point and its expiry rule


@pytest.mark.parametrize(
    ("year", "month", "expected"),
    [(2020, 3, "2020-03-20"), (2020, 2, "2020-02-21"), (2008, 9, "2008-09-19"), (2008, 11, "2008-11-21"), (2014, 4, "2014-04-17"), (2019, 4, "2019-04-18")],
)
def test_oesx_expiry_is_the_third_friday_moved_back_over_a_target_closing_day(year, month, expected):
    # 2014-04-18 and 2019-04-19 are Good Fridays (TARGET closing days): the expiry moves to the Thursday before
    assert risk.oesx_expiry(year, month) == pd.Timestamp(expected)


def test_first_oesx_expiry_and_the_target_business_days_left_to_it():
    assert risk.first_oesx_expiry("2020-03-20") == pd.Timestamp("2020-03-20")  # the expiry day itself
    assert risk.first_oesx_expiry("2020-03-23") == pd.Timestamp("2020-04-17")
    assert risk.target_business_days_until("2020-03-18", "2020-03-20") == 2
    assert risk.target_business_days_until("2020-03-20", "2020-03-20") == 0
    assert risk.target_business_days_until("2020-03-21", "2020-03-20") == 0
    assert risk.target_business_days_until("2020-04-09", "2020-04-17") == 4  # Good Friday 04-10 and Easter Monday 04-13 closed
    assert risk.target_business_days_until("2008-12-23", "2009-01-16") == 15  # 12-25, 12-26 and 01-01 closed


def test_expiry_aware_one_month_reads_the_replacement_only_near_the_expiry():
    idx = pd.DatetimeIndex(["2020-02-12", "2020-02-14", "2020-02-19", "2020-02-21", "2020-02-24", "2020-03-18"])
    vs = pd.DataFrame({"V6I1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "V2TX": [10.0, 20.0, 30.0, 40.0, 50.0, np.nan]}, index=idx)
    values, flag = risk.expiry_aware_one_month(vs, risk.ONE_MONTH_EXPIRY_RULE)
    # 7, 5, 2 and 0 TARGET business days to the 2020-02-21 expiry; 2020-02-24 follows the 2020-03-20 expiry, 2020-03-18 is 2 days before it
    assert flag.tolist() == [False, True, True, True, False, True]
    assert values.iloc[:5].tolist() == [1.0, 20.0, 30.0, 40.0, 5.0] and np.isnan(values.iloc[5])  # an unpublished replacement stays missing
    with pytest.raises(ValueError, match="V2TX"):
        risk.expiry_aware_one_month(vs.drop(columns="V2TX"), risk.ONE_MONTH_EXPIRY_RULE)
    text = risk.one_month_rule_text(risk.ONE_MONTH_EXPIRY_RULE)
    assert "V6I1" in text and "within 5 TARGET business days" in text and "it is V2TX" in text
    assert "within 3 TARGET business days" in risk.one_month_rule_text({**risk.ONE_MONTH_EXPIRY_RULE, "max_target_business_days": 3})


def test_vstoxx_2008_shift_reads_the_one_month_point_expiry_aware_and_leaves_the_other_tenors():
    cols = list(risk.CRISIS_2008_VSTOXX["columns"])
    shifts = {c: 40.0 - 3.0 * i for i, c in enumerate(cols)}
    vs = _vstoxx_frame(shifts)
    vs["V2TX"] = np.r_[np.full(10, 25.0), np.full(30, 30.0 + shifts["V6I1"])]
    plain = risk.vstoxx_2008_shift(vs)
    rows = risk.vstoxx_2008_shift(vs, one_month_rule=risk.ONE_MONTH_EXPIRY_RULE)
    i = cols.index("V6I1")
    one = rows[i]
    assert one["replacement_near_expiry"] == "V2TX" and one["max_target_business_days_to_expiry"] == 5
    # 2008-09-12 is 5 TARGET business days before the 2008-09-19 expiry; 2008-11-14..21 within 5 of 2008-11-21
    assert one["n_days_pre_replaced"] == 1 and one["n_days_stress_replaced"] == 6
    assert one["dates_replaced"] == ["2008-09-12", "2008-11-14", "2008-11-17", "2008-11-18", "2008-11-19", "2008-11-20", "2008-11-21"]
    # pre mean (9 x 20 + 25) / 10 = 20.5, stress mean 20 + d + 6 x 10 / 30 = 22 + d: shift d + 1.5
    assert one["shift_vol_points"] == pytest.approx(shifts["V6I1"] + 1.5)
    assert plain[i]["shift_vol_points"] == pytest.approx(shifts["V6I1"]) and "replacement_near_expiry" not in plain[i]
    assert rows[:i] + rows[i + 1 :] == plain[:i] + plain[i + 1 :]


def test_one_month_rule_text_and_short_end_reading_name_the_replaced_dates():
    run_risk = _run_risk_script()
    idx = pd.DatetimeIndex(["2020-02-19", "2020-03-18"])
    vs = pd.DataFrame({"V2TX": [12.0, 84.0], "V6I1": [12.5, 107.0], "V6I2": [13.0, 80.0]}, index=idx)
    rows = risk.vstoxx_2008_shift(vs, {"pre": ("2020-02-19", "2020-02-19"), "stress": ("2020-03-18", "2020-03-18"), "columns": ("V6I1", "V6I2"), "min_days": 1}, one_month_rule=risk.ONE_MONTH_EXPIRY_RULE)
    assert rows[0]["shift_vol_points"] == pytest.approx(72.0) and rows[0]["dates_replaced"] == ["2020-02-19", "2020-03-18"]
    text = run_risk.one_month_rule_applied(rows)
    assert text.startswith(risk.one_month_rule_text(risk.ONE_MONTH_EXPIRY_RULE)) and "1 of 1 pre-shock date(s) and 1 of 1 stress date(s) are read from V2TX (2020-02-19, 2020-03-18)" in text
    assert run_risk.one_month_rule_applied([{k: v for k, v in r.items() if k != "replacement_near_expiry"} for r in rows]).startswith("the 1-month point is read at its nominal tenor")
    out = run_risk.short_end_check(vs, rows, ["2020-02-19", "2020-03-18"])
    assert out["shortest_minus_v2tx_shift_vol_points"] == pytest.approx(0.0) and out["nominal_tenor_shift_vol_points"] == pytest.approx(94.5)
    assert "under the expiry rule" in out["reading"] and "would have moved +94.5" in out["reading"]


def test_published_scenarios_state_the_one_month_rule_they_applied():
    """The rule text in the definitions is the one of the rows."""
    path = METRICS / "risk.json"
    if not path.exists():
        pytest.skip("results/metrics/risk.json missing: run scripts/run_risk.py")
    d = json.loads(path.read_text())
    run_risk = _run_risk_script()
    for name, rows_of in (("crisis_2008_term_structure", lambda b: b["shift_by_tenor"]), ("covid_2020_like", lambda b: b["inputs"]["vol"]["shift_by_tenor"])):
        block = d["scenarios"][name]
        if block.get("computed") is False:
            assert block["reason"]
            continue
        rows = rows_of(block)
        if not any("replacement_near_expiry" in r for r in rows):
            pytest.skip(f"risk.json predates the expiry-aware 1-month point ({name}): run scripts/run_risk.py")
        assert run_risk.one_month_rule_applied(rows) in block["definition"], name
        one = next(r for r in rows if "replacement_near_expiry" in r)
        assert one["n_days_pre_replaced"] + one["n_days_stress_replaced"] == len(one["dates_replaced"])
    assert risk.one_month_rule_text(risk.ONE_MONTH_EXPIRY_RULE) in d["assumptions"][13]
