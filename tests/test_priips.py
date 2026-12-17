"""PRIIPs-type estimate (autocall.analysis.priips): class tables, VEV formula, bootstrap and drift correction, credit and SRI, costs.

Deterministic tests on fixed synthetic inputs and seeds; the saved file is checked for consistency only.
"""

import json
import math
from dataclasses import asdict
from datetime import date

import numpy as np
import pandas as pd
import pytest

from autocall.analysis import priips as P
from autocall.analysis.config import BASE_SPEC
from autocall.product import path_values
from autocall.results import FIGURES, METRICS

VAL = date(2026, 10, 23)
RATE, DIV, SPOT = 0.03, 0.02, 100.0


class FlatMarket:
    """Flat curves: enough for the discounting and the risk-neutral drift."""

    valuation_date = VAL
    spot = SPOT

    def df(self, T):
        return np.exp(-RATE * np.asarray(T, dtype=float))

    def fwd(self, T):
        return SPOT * np.exp((RATE - DIV) * np.asarray(T, dtype=float))


def synthetic_prices(n_days: int = 1400, sigma: float = 0.20, mu_daily: float = 0.0, seed: int = 7, end: date = VAL) -> pd.Series:
    """Business-day closes ending on `end` with i.i.d. normal daily log returns (annual vol `sigma` on 252 days)."""
    idx = pd.bdate_range(end=pd.Timestamp(end), periods=n_days)
    r = mu_daily + sigma / math.sqrt(252.0) * np.random.default_rng(seed).standard_normal(n_days - 1)
    return pd.Series(100.0 * np.exp(np.concatenate(([0.0], np.cumsum(r)))), index=idx)


def synthetic_pricing(**changes) -> dict:
    p = {"valuation_date": VAL.isoformat(), "spec": asdict(BASE_SPEC.with_(coupon_rate=0.067)), "coupon_quoted": 0.067, "price_at_quoted": 0.9797, "price_at_quoted_stderr": 0.0001}
    p.update(changes)
    return p


# Annex II Part 1 point 2 and point 17
@pytest.mark.parametrize(
    "vev, expected",
    [
        (-0.01, 1), (0.0, 1), (0.004999, 1), (0.005, 2), (0.03, 2), (0.05, 2), (0.050001, 3), (0.12, 3), (0.120001, 4), (0.17, 4),
        (0.20, 4), (0.200001, 5), (0.30, 5), (0.300001, 6), (0.80, 6), (0.800001, 7), (3.0, 7), (math.inf, 7),
    ],
)  # fmt: skip
def test_mrm_class_follows_the_point_2_table_and_its_boundaries(vev, expected):
    assert P.mrm_class(vev) == expected


def test_mrm_boundaries_are_those_of_point_2_and_nan_raises():
    assert P.MRM_BOUNDARIES == (0.005, 0.05, 0.12, 0.20, 0.30, 0.80)
    with pytest.raises(ValueError):
        P.mrm_class(math.nan)


def test_vev_formula_of_point_17_on_hand_computed_values():
    # {sqrt(3.842 - 2 ln 0.5) - 1.96} / sqrt(5): ln 0.5 = -0.693147, sqrt(5.228294) = 2.286546
    assert P.vev_from_var(0.5, 5.0) == pytest.approx(0.146036, abs=2e-6)
    assert P.vev_from_var(1.0, 4.0) == pytest.approx((math.sqrt(3.842) - 1.96) / 2.0, abs=1e-15)
    assert P.vev_from_var(0.0, 5.0) == math.inf and P.mrm_class(P.vev_from_var(-0.1, 5.0)) == 7
    with pytest.raises(ValueError):
        P.vev_from_var(0.5, 0.0)
    with pytest.raises(ValueError):
        P.vev_from_var(10.0, 1.0)  # 3.842 - 2 ln 10 < 0: outside the formula's domain


@pytest.mark.parametrize("vol", [0.05, 0.15, 0.30, 0.60])
@pytest.mark.parametrize("t", [1.0, 2.5, 5.0])
def test_vev_of_an_exact_lognormal_var_returns_its_volatility(vol, t):
    """ln VaR = -vol^2 T / 2 - 1.96 vol sqrt(T) for a lognormal value with unit forward: the VEV is vol up to the 3.842 vs 1.96^2 rounding (< 1.1e-4)."""
    var = math.exp(-0.5 * vol * vol * t - 1.96 * vol * math.sqrt(t))
    assert abs(P.vev_from_var(var, t) - vol) < 1.1e-4


@pytest.mark.parametrize("n", [40, 9_999, 10_000, 10_001, 123_457])
def test_var_is_the_inverted_cdf_quantile_at_2_5_percent(n):
    v = np.random.default_rng(n).normal(size=n)
    var, idx = P.var_price_space(v)
    assert var == float(np.quantile(v, 0.025, method="inverted_cdf")) == v[idx]
    assert P.var_price_space(2.0 * v, amount_invested=2.0)[0] == pytest.approx(var, abs=1e-15)


def test_var_rank_survives_the_floating_point_of_one_minus_confidence():
    assert P.var_order_index(10_000) == 249 and P.var_order_index(1_000_000) == 24_999 and P.var_order_index(10) == 0


def test_holding_period_is_the_time_to_call_of_the_var_path_only():
    values = np.linspace(0.3, 1.1, 1000)
    ends = np.full(1000, 5.0)
    k = P.var_order_index(1000)
    assert P.run_vev(values, ends, 5.0)["holding_years"] == 5.0
    ends[k] = 2.0  # the path that carries the VaR was called at year 2
    r = P.run_vev(values, ends, 5.0)
    assert r["holding_years"] == 2.0 and r["var_path_called_before_rhp"] and r["vev"] == P.vev_from_var(values[k], 2.0)
    ends[k], ends[k + 1] = 5.0, 1.0  # another path called early: irrelevant
    assert P.run_vev(values, ends, 5.0)["holding_years"] == 5.0


# History window (point 22(a))
def test_history_window_takes_five_years_and_ignores_rows_after_the_valuation_date():
    s = synthetic_prices()
    after = pd.Series([1e9, 1e-9, 5.0], index=pd.bdate_range(start=pd.Timestamp(VAL) + pd.Timedelta(days=1), periods=3))
    w = P.history_window(pd.concat([s, after]), VAL)
    clean = P.history_window(s, VAL)
    assert w.n_rows_after_valuation_date_ignored == 3 and clean.n_rows_after_valuation_date_ignored == 0
    assert np.array_equal(w.log_returns, clean.log_returns) and w.last_close_date == VAL
    kept = s[(s.index >= pd.Timestamp(VAL) - pd.DateOffset(years=5)) & (s.index <= pd.Timestamp(VAL))]
    assert np.allclose(w.log_returns, np.diff(np.log(kept.to_numpy())), rtol=0, atol=1e-15)
    assert w.first_close_date >= (pd.Timestamp(VAL) - pd.DateOffset(years=5)).date() and w.years == 5
    assert w.periods_per_year == w.n_returns / 5 and w.std == pytest.approx(np.std(w.log_returns), abs=0)


def test_history_window_refuses_a_stale_history_and_counts_returns_over_missing_days():
    s = synthetic_prices()
    with pytest.raises(ValueError, match="days before the valuation date"):
        P.history_window(s[s.index <= pd.Timestamp(VAL) - pd.Timedelta(days=10)], VAL)
    with pytest.raises(ValueError):
        P.history_window(s.iloc[:1], s.index[0].date())
    with pytest.raises(ValueError, match="does not cover 5 years"):  # a truncated history would scale the variance by returns / 5 years
        P.history_window(s[s.index >= pd.Timestamp("2025-10-01")], VAL)
    weekend_start = s[s.index >= pd.Timestamp("2021-10-25")]  # VAL - 5 years is Saturday 2021-10-23: a Monday first close covers it
    assert P.history_window(weekend_start, VAL).first_close_date == date(2021, 10, 25)
    gaps = s.drop([pd.Timestamp("2025-03-12"), pd.Timestamp("2025-03-13"), pd.Timestamp("2024-07-09")])
    assert P.history_window(gaps, VAL).n_returns_spanning_missing_trading_days == 2  # 11-14 March is one return over two missing days
    assert P.history_window(s, VAL).n_returns_spanning_missing_trading_days == 0  # every weekday present: no return spans a missing trading day


# Bootstrap and risk-neutral correction (points 20, 22(b)-(d))
def test_bootstrap_is_reproducible_by_seed():
    w = P.history_window(synthetic_prices(), VAL)
    n = P.simulation_periods(BASE_SPEC.obs_times(), w.periods_per_year)
    lf = np.log(FlatMarket().fwd(BASE_SPEC.obs_times()) / SPOT)
    a = P.bootstrap_performance(w.log_returns, n, lf, 2_000, seed=5)
    assert np.array_equal(a, P.bootstrap_performance(w.log_returns, n, lf, 2_000, seed=5))
    assert not np.array_equal(a, P.bootstrap_performance(w.log_returns, n, lf, 2_000, seed=6))


def test_bootstrap_with_constant_returns_lands_on_the_forward():
    """A constant return has zero variance and mean = itself: the correction leaves exactly ln F(t)/S0 (point 22(c))."""
    lf = np.array([0.01, 0.015, 0.02])
    perf = P.bootstrap_performance(np.full(500, 0.003), np.array([100, 200, 300]), lf, 50, seed=1)
    assert np.allclose(perf, np.exp(lf), rtol=0, atol=1e-12)


def test_bootstrap_sums_observed_returns_along_one_path():
    """Returns in {0, h}: before the correction each date's sum is h x (number of h draws), and the counts grow along the path."""
    h = 1e-3
    r = np.array([0.0, h])
    n = np.array([10, 25, 40])
    lf = np.zeros(3)
    perf = P.bootstrap_performance(r, n, lf, 400, seed=3)
    raw = np.log(perf) + n * r.mean() + 0.5 * r.var() * n
    counts = raw / h
    assert np.allclose(counts, np.rint(counts), atol=1e-6)
    counts = np.rint(counts)
    assert (counts >= 0).all() and (counts <= n).all()
    steps = np.diff(np.concatenate([np.zeros((400, 1)), counts], axis=1), axis=1)
    assert (steps >= 0).all() and (steps <= np.diff(np.concatenate(([0], n)))).all()


def test_drift_correction_makes_the_forward_the_expectation_within_mc_error():
    """A strong historical drift is removed: the mean simulated S(t)/S0 is the forward ratio, up to the exact higher-cumulant bias and 4 SE."""
    w = P.history_window(synthetic_prices(mu_daily=0.002, seed=11), VAL)
    obs = BASE_SPEC.obs_times()
    fr = FlatMarket().fwd(obs) / SPOT
    n = P.simulation_periods(obs, w.periods_per_year)
    perf = P.bootstrap_performance(w.log_returns, n, np.log(fr), 40_000, seed=17)
    rel = perf.mean(axis=0) / fr - 1.0
    se = perf.std(axis=0, ddof=1) / math.sqrt(perf.shape[0]) / fr
    r = w.log_returns
    bias = np.expm1(n * (np.log(np.mean(np.exp(r - r.mean()))) - 0.5 * r.var()))
    assert np.all(np.abs(rel - bias) < 4.0 * se)
    raw = np.log(perf[:, -1]) - np.log(fr[-1])  # without the correction the mean log return would be about 0.002 x N = 2.6
    assert abs(raw.mean() + 0.5 * r.var() * n[-1]) < 0.01


def test_lognormal_forward_gives_a_vev_close_to_its_volatility_within_mc_error():
    """Normal daily log returns, a note paying S(T)/F(T) bought at DF(T); its VEV is the window volatility within MC error."""
    w = P.history_window(synthetic_prices(seed=23), VAL)
    assert abs(w.annualised_volatility - 0.20) < 0.015  # the synthetic window itself (sample noise of 1,260 returns)
    n = P.simulation_periods(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), w.periods_per_year)
    lf = np.log(FlatMarket().fwd(np.arange(1, 6)) / SPOT)
    vevs = []
    for seed in range(8):
        perf = P.bootstrap_performance(w.log_returns, n, lf, 10_000, seed=seed)
        vevs.append(P.vev_from_var(P.var_price_space(perf[:, -1] / np.exp(lf[-1]))[0], 5.0))
    vevs = np.array(vevs)
    se = vevs.std(ddof=1) / math.sqrt(vevs.size)
    assert abs(vevs.mean() - w.annualised_volatility) < 3.0 * se + 5e-4


# The Category 3 estimate of the note
@pytest.fixture(scope="module")
def flat_estimate() -> tuple[dict, P.ReturnWindow]:
    m = FlatMarket()
    w = P.history_window(synthetic_prices(seed=29), VAL)
    obs = BASE_SPEC.obs_times()
    est = P.category3_estimate(w, BASE_SPEC, 0.067, m.df(obs), m.fwd(obs) / SPOT, 5.0, 10_000, [101, 102, 103, 104], keep_samples=True)
    return est, w


def test_note_values_come_from_the_product_payoff(flat_estimate):
    """The values of a run are autocall.product.path_values of the bootstrapped paths (the payoff lives only there)."""
    est, w = flat_estimate
    m, obs = FlatMarket(), BASE_SPEC.obs_times()
    perf = P.bootstrap_performance(w.log_returns, P.simulation_periods(obs, w.periods_per_year), np.log(m.fwd(obs) / SPOT), 10_000, seed=102)
    assert np.array_equal(est["samples"]["values"][1], path_values(perf, BASE_SPEC, m.df(obs), 0.067))


def test_category3_estimate_is_internally_consistent(flat_estimate):
    est, w = flat_estimate
    vev_runs = np.array(est["vev_by_run"])
    assert est["label"] == P.LABEL and est["n_sims_pooled"] == 40_000 == est["n_runs"] * est["n_sims_per_run"]
    assert est["mrm_class"] == P.mrm_class(est["vev"])
    assert est["vev"] == P.vev_from_var(est["var_price_space"]["value"], est["holding_years_used"])
    assert est["var_return_space"]["value"] == math.log(est["var_price_space"]["value"])
    assert est["vev_se"] == pytest.approx(vev_runs.std(ddof=1) / 2.0, rel=1e-12) and est["vev_se_single_run"] == pytest.approx(vev_runs.std(ddof=1), rel=1e-12)
    pooled = np.concatenate(est["samples"]["values"])
    assert est["var_price_space"]["value"] == P.var_price_space(pooled)[0]
    nb = est["near_boundary"]
    assert nb["within_2se_of_boundary"] == (nb["distance"] < 2.0 * est["vev_se"]) and nb["nearest_boundary"] in P.MRM_BOUNDARIES
    assert sum(est["mrm_class_share_of_single_runs"].values()) == pytest.approx(1.0)
    assert est["linear_forward_check"]["window_annualised_volatility"] == w.annualised_volatility
    lin = est["linear_forward_check"]["vev"]
    assert abs(lin["value"] - w.annualised_volatility) < 4.0 * lin["stderr"] + 5e-4
    for row in est["drift_check"]["relative_error"]:
        assert abs(row["value"] - row["exact_expected_value"]) < 4.0 * row["stderr"]
    rows = est["value_distribution_at_rhp"]["quantiles"]
    q = [r["quantile"] for r in rows]
    assert q == sorted(q) and "NOT the Annex IV" in est["value_distribution_at_rhp"]["note"]
    assert [r["value"] for r in rows] == [float(np.quantile(pooled, x, method="inverted_cdf")) for x in q]  # the VaR's convention
    assert next(r["value"] for r in rows if r["quantile"] == 0.025) == est["var_price_space"]["value"]
    intervals = P.quantile_intervals(pooled, tuple(q))
    for r, (lo, hi) in zip(rows, intervals):
        assert r["interval_95"] == [lo, hi] and lo <= r["value"] <= hi
        assert r["interval_much_wider_than_stderr"] == (hi - lo > 2.0 * (2.0 * P.QUANTILE_INTERVAL_Z * r["stderr"]))


def test_quantile_interval_spans_an_atom_edge_that_the_stderr_misses():
    """10.003 % of the values on an atom at 0.5, the rest uniform on (0.6, 1): the 10 % quantile is the atom, but a few draws would
    make it the first value above 0.6. The order-statistics interval spans both; on a continuous sample it is the usual narrow band."""
    n = 100_000
    rng = np.random.default_rng(3)
    v = np.concatenate((np.full(10_003, 0.5), rng.uniform(0.6, 1.0, n - 10_003)))
    ((lo, hi),) = P.quantile_intervals(v, (0.10,))
    s = P.QUANTILE_INTERVAL_Z * math.sqrt(0.1 * 0.9 / n)
    assert P.empirical_quantiles(v, (0.10,))[0] == 0.5 == lo and hi > 0.6
    assert [lo, hi] == [float(np.quantile(v, 0.1 - s, method="inverted_cdf")), float(np.quantile(v, 0.1 + s, method="inverted_cdf"))]
    normal = rng.normal(size=n)
    ((lo, hi),) = P.quantile_intervals(normal, (0.025,))
    assert lo < P.empirical_quantiles(normal, (0.025,))[0] < hi
    assert 0.02 < hi - lo < 0.05  # 2 x 1.96 x sqrt(0.025 x 0.975 / n) / phi(1.96) = 0.033 for a standard normal
    assert (P.quantile_intervals(np.arange(10.0), (0.05, 1.0)) == [[0.0, 1.0], [9.0, 9.0]]).all()  # levels clipped to [1/n, 1]


def test_category3_estimate_refuses_fewer_than_10000_simulations_and_other_horizons():
    w = P.history_window(synthetic_prices(), VAL)
    m, obs = FlatMarket(), BASE_SPEC.obs_times()
    args = (w, BASE_SPEC, 0.067, m.df(obs), m.fwd(obs) / SPOT)
    with pytest.raises(ValueError, match="point 19"):
        P.category3_estimate(*args, 5.0, 9_999, [1, 2])
    with pytest.raises(ValueError):
        P.category3_estimate(*args, 5.0, 10_000, [1, 1])
    with pytest.raises(NotImplementedError):
        P.category3_estimate(*args, 3.0, 10_000, [1, 2])


def test_boundary_proximity_flags_a_vev_within_two_standard_errors():
    near = P.boundary_proximity(0.119, 0.0006)
    assert near["nearest_boundary"] == 0.12 and near["within_2se_of_boundary"] and near["class_at_plus_2se"] == 4 and near["class_at_minus_2se"] == 3
    far = P.boundary_proximity(0.16, 0.001)
    assert not far["within_2se_of_boundary"] and far["z_to_nearest_boundary"] == pytest.approx(40.0)


# Credit risk measure and SRI (Annex II Parts 2 and 3)
POINT_42 = {0: (0, 0, 0), 1: (1, 1, 1), 2: (1, 2, 2), 3: (2, 3, 3), 4: (3, 4, 5), 5: (4, 5, 6), 6: (6, 6, 6)}
POINT_52 = [
    [1, 2, 3, 4, 5, 6, 7],
    [1, 2, 3, 4, 5, 6, 7],
    [3, 3, 3, 4, 5, 6, 7],
    [5, 5, 5, 5, 5, 6, 7],
    [5, 5, 5, 5, 5, 6, 7],
    [6, 6, 6, 6, 6, 6, 7],
]


@pytest.mark.parametrize("step", range(7))
@pytest.mark.parametrize("maturity, column", [(0.25, 0), (1.0, 0), (1.01, 1), (5.0, 1), (12.0, 1), (12.5, 2), (30.0, 2)])
def test_adjusted_credit_quality_step_follows_the_point_42_table(step, maturity, column):
    assert P.adjusted_credit_quality_step(step, maturity) == POINT_42[step][column]
    assert P.credit_risk_measure(step, maturity) == max(1, POINT_42[step][column])  # point 45: steps 0 and 1 -> CRM 1, then step = CRM


def test_credit_risk_measure_rank_increases_and_limits():
    assert P.credit_risk_measure(2, 5.0, "subordinated") == 4 and P.credit_risk_measure(3, 5.0, "own_funds") == 6
    assert P.credit_risk_measure_reason(3, 5.0, "own_funds") is None
    # above 6: null with a reason (the regulation does not say how points 50-51 are capped)
    assert P.credit_risk_measure(4, 5.0, "own_funds") is None and P.uncapped_credit_risk_measure(4, 5.0, "own_funds") == 7
    reason = P.credit_risk_measure_reason(4, 5.0, "own_funds")
    assert "CRM 7 above 6" in reason and "own_funds" in reason and "no SRI" in reason
    assert P.summary_risk_indicator_or_none(3, None) is None and P.summary_risk_indicator_or_none(3, 2) == P.summary_risk_indicator(3, 2)
    for bad in ((7, 5.0, "senior"), (-1, 5.0, "senior"), (2, 5.0, "junior"), (2, 0.0, "senior")):
        with pytest.raises(ValueError):
            P.credit_risk_measure(*bad)


def test_sri_table_is_that_of_point_52_and_monotone():
    for crm in range(1, 7):
        for mrm in range(1, 8):
            assert P.summary_risk_indicator(mrm, crm) == POINT_52[crm - 1][mrm - 1]
    t = np.array(POINT_52)
    assert (np.diff(t, axis=0) >= 0).all() and (np.diff(t, axis=1) >= 0).all()
    for bad in ((0, 1), (8, 1), (1, 0), (1, 7)):
        with pytest.raises(ValueError):
            P.summary_risk_indicator(*bad)


# Costs (Annex VI)
def test_annual_irr_and_reduction_in_yield_against_closed_forms():
    assert P.annual_irr(np.array([0.0, 1.0]), np.array([-1.0, 1.1])) == pytest.approx(0.1, abs=1e-12)
    assert P.reduction_in_yield(0.0, 5.0) == pytest.approx(0.0, abs=1e-12)
    for c, t, g in ((0.02, 5.0, 0.03), (0.046, 3.0, 0.0), (0.01, 10.0, -0.05)):
        # r = g; i solves (1 - c)(1 + i)^t = (1 + g)^t
        assert P.reduction_in_yield(c, t, g) == pytest.approx((1.0 + g) * ((1.0 - c) ** (-1.0 / t) - 1.0), abs=1e-10)
    assert P.entry_cost(1.0, 0.9797) == pytest.approx(0.0203, abs=1e-15)
    with pytest.raises(ValueError):
        P.reduction_in_yield(1.0, 5.0)


def test_costs_block_carries_the_model_value_error_and_the_point_71c_assumption():
    c = P.costs_block({"value": 0.98, "stderr": 0.0001}, None, 5.0)
    assert c["entry_cost"]["value"] == pytest.approx(0.02, abs=1e-15) and c["entry_cost"]["stderr"] == 0.0001
    assert c["riy_at_rhp"]["value"] == P.reduction_in_yield(c["entry_cost"]["value"], 5.0) and c["riy_at_rhp"]["performance_assumption"] == 0.03
    slope = 1.03 * (0.98 ** (-1.2)) / 5.0  # d/dc of 1.03 ((1 - c)^(-1/5) - 1)
    assert c["riy_at_rhp"]["stderr"] == pytest.approx(slope * 0.0001, rel=1e-6)
    none = P.costs_block(None, "no pricing", 5.0)
    assert none["entry_cost"] is None and none["riy_at_rhp"] is None and none["reason"] == "no pricing"
    above_par = P.costs_block({"value": 1.004, "stderr": 0.0001}, None, 5.0)  # model value above the issue price: no crash, RIY null with the reason
    assert above_par["entry_cost"]["value"] == pytest.approx(-0.004, abs=1e-15) and above_par["riy_at_rhp"] is None and "not computed" in above_par["reason"]


@pytest.mark.parametrize(
    "pricing, reason",
    [
        (None, "not found"),
        (synthetic_pricing(valuation_date="2026-10-30"), "not of the valuation date"),
        (synthetic_pricing(spec=asdict(BASE_SPEC.with_(protection_barrier=0.5))), "other terms"),
        (synthetic_pricing(price_at_quoted=None), "lacks a numeric"),
        (synthetic_pricing(coupon_quoted=True), "lacks a numeric"),
    ],
)
def test_pricing_inputs_refuse_a_missing_stale_or_different_file(pricing, reason):
    out = P.pricing_inputs(pricing, VAL, BASE_SPEC)
    assert out["coupon_quoted"] is None and out["model_value"] is None and reason in out["reason"]


def test_pricing_inputs_read_the_quoted_coupon_and_model_value():
    out = P.pricing_inputs(synthetic_pricing(), VAL, BASE_SPEC)
    assert out["reason"] is None and out["coupon_quoted"] == 0.067 and out["model_value"] == {"value": 0.9797, "stderr": 0.0001}


# The whole estimate
def test_run_priips_without_pricing_publishes_nulls_with_reasons():
    out = P.run_priips(FlatMarket(), synthetic_prices(), None, BASE_SPEC, 10_000, [1, 2], 2)
    assert out["market_risk"] is None and out["sri"] is None and "not found" in out["unavailable_reason"]
    assert out["costs"]["entry_cost"] is None and out["costs"]["reason"] == out["pricing_inputs"]["reason"]
    assert out["scenarios"]["status"] == "not_implemented" and out["label"] == P.LABEL and out["crm_assumption"]["crm"] == 2


def test_run_priips_with_a_crm_above_six_publishes_a_null_sri_with_the_reason():
    out = P.run_priips(FlatMarket(), synthetic_prices(seed=31), synthetic_pricing(), BASE_SPEC, 10_000, [7, 8], 5, rank="own_funds")
    crm, sri = out["crm_assumption"], out["sri"]
    assert crm["crm"] is None and "CRM 8 above 6" in crm["crm_reason"]
    assert sri["value"] is None and sri["crm"] is None and sri["reason"] == crm["crm_reason"] and sri["mrm_class"] == out["market_risk"]["mrm_class"]
    assert sri["at_mrm_class_minus_2se"] is None and sri["at_mrm_class_plus_2se"] is None
    by_step = sri["by_credit_quality_step"]
    assert by_step["0"] is not None and by_step["6"] is None  # own funds: + 3 classes; steps 0-1 give CRM 4, step 6 gives 9
    senior = P.run_priips(FlatMarket(), synthetic_prices(seed=31), synthetic_pricing(), BASE_SPEC, 10_000, [7, 8], 2)
    assert "crm_reason" not in senior["crm_assumption"] and "reason" not in senior["sri"]


def test_run_priips_with_a_stale_history_publishes_nulls_with_reasons():
    s = synthetic_prices(end=date(2026, 9, 30))
    out = P.run_priips(FlatMarket(), s, synthetic_pricing(), BASE_SPEC, 10_000, [1, 2], 2)
    assert out["market_risk"] is None and out["history_window"] is None and "history unusable" in out["unavailable_reason"]


def test_run_priips_on_synthetic_inputs_has_the_documented_blocks():
    out = P.run_priips(FlatMarket(), synthetic_prices(seed=31), synthetic_pricing(), BASE_SPEC, 10_000, [7, 8, 9], 2)
    mr, sri = out["market_risk"], out["sri"]
    assert set(out) >= {"label", "valuation_date", "rts_reference", "rhp", "crm_assumption", "scenarios", "history_window", "n_sims", "seeds", "market_risk", "sri", "costs", "interpretations"}
    assert "samples" not in mr and mr["coupon_rate"] == 0.067 and out["seeds"] == [7, 8, 9] and out["n_sims"] == 10_000
    assert sri["value"] == P.summary_risk_indicator(mr["mrm_class"], out["crm_assumption"]["crm"]) and sri["label"] == P.LABEL
    assert sri["by_credit_quality_step"]["2"] == sri["value"] and len(sri["by_credit_quality_step"]) == 7
    assert out["costs"]["entry_cost"]["value"] == pytest.approx(1.0 - 0.9797, abs=1e-15)
    diff = mr["mean_value_vs_pricing_model"]
    assert diff["bootstrap_mean_minus_local_vol_value"] == pytest.approx(mr["value_distribution_at_rhp"]["mean"]["value"] - 0.9797, abs=1e-15)
    assert out["rts_reference"]["eu_text"]["retrieved"] is False and out["rts_reference"]["text_used"]["annex_ii_url"].startswith("https://handbook.fca.org.uk/")


# The saved file
@pytest.fixture(scope="module")
def saved() -> dict:
    path = METRICS / "priips.json"
    if not path.exists():
        pytest.skip("results/metrics/priips.json not generated (run scripts/run_priips.py)")
    return json.loads(path.read_text())


def test_saved_file_has_the_documented_blocks_and_labels(saved):
    m = saved
    assert date.fromisoformat(m["valuation_date"]) and m["generated_by"] == "scripts/run_priips.py" and m["assumptions"] and m["settings"]
    assert m["label"] == P.LABEL and P.LABEL in m["assumptions"][0] and m["scenarios"]["status"] == "not_implemented"
    assert m["rts_reference"]["text_used"]["annex_ii_url"] == P.FCA_ANNEX_II_URL and m["rts_reference"]["eu_text"]["retrieved"] is False
    assert m["settings"]["n_sims_per_run"] >= P.MIN_SIMULATIONS and len(m["seeds"]) == m["settings"]["n_runs"] == len(set(m["seeds"]))
    assert m["interpretations"] == P.INTERPRETATIONS
    if m["history_window"] is not None:
        assert date.fromisoformat(m["history_window"]["last_close_date"]) <= date.fromisoformat(m["valuation_date"])
    for f in m["figures"]:
        assert f.startswith("results/figures/priips_") and (FIGURES / f.split("/")[-1]).exists()


def test_saved_market_risk_class_vev_and_sri_are_consistent(saved):
    mr = saved["market_risk"]
    if mr is None:
        assert saved["sri"] is None and saved["unavailable_reason"]
        return
    assert mr["label"] == P.LABEL and mr["n_runs"] == len(mr["vev_by_run"]) == saved["settings"]["n_runs"]
    assert mr["vev"] == pytest.approx(P.vev_from_var(mr["var_price_space"]["value"], mr["holding_years_used"]), rel=1e-12)
    assert mr["mrm_class"] == P.mrm_class(mr["vev"])
    v = np.array(mr["vev_by_run"])
    assert mr["vev_se"] == pytest.approx(v.std(ddof=1) / math.sqrt(v.size), rel=1e-9) and mr["vev_se_single_run"] == pytest.approx(v.std(ddof=1), rel=1e-9)
    for key, se in (("near_boundary", mr["vev_se"]), ("near_boundary_single_run", mr["vev_se_single_run"])):
        nb = mr[key]
        assert nb["within_2se_of_boundary"] == (nb["distance"] < 2.0 * se)
        assert nb["class_at_minus_2se"] == P.mrm_class(mr["vev"] - 2.0 * se) and nb["class_at_plus_2se"] == P.mrm_class(mr["vev"] + 2.0 * se)
    var_rows = [r for r in mr["value_distribution_at_rhp"]["quantiles"] if abs(r["quantile"] - (1.0 - P.VAR_CONFIDENCE)) < 1e-12]
    assert len(var_rows) == 1 and var_rows[0]["value"] == mr["var_price_space"]["value"]  # one convention for the VaR and the quantiles
    for r in mr["value_distribution_at_rhp"]["quantiles"]:
        lo, hi = r["interval_95"]
        assert lo <= r["value"] <= hi and r["interval_much_wider_than_stderr"] == (hi - lo > 2.0 * (2.0 * P.QUANTILE_INTERVAL_Z * r["stderr"]))
    crm = saved["crm_assumption"]
    assert crm["crm"] == P.credit_risk_measure(crm["credit_quality_step"], crm["maturity_years"], crm["rank"])
    assert saved["sri"]["value"] == P.summary_risk_indicator(mr["mrm_class"], crm["crm"]) == saved["sri"]["by_credit_quality_step"][str(crm["credit_quality_step"])]


def test_saved_costs_follow_the_pricing_file_of_the_same_date(saved):
    c = saved["costs"]
    if c["entry_cost"] is None or c["riy_at_rhp"] is None:
        assert c["reason"]
        return
    assert c["riy_at_rhp"]["value"] == pytest.approx(P.reduction_in_yield(c["entry_cost"]["value"], c["riy_at_rhp"]["holding_years"]), abs=1e-12)
    path = METRICS / "pricing.json"
    if not path.exists():
        pytest.skip("results/metrics/pricing.json not generated")
    p = json.loads(path.read_text())
    if p.get("valuation_date") != saved["valuation_date"]:
        pytest.skip("pricing.json is of another valuation date than priips.json")
    assert c["entry_cost"]["value"] == 1.0 - p["price_at_quoted"] and c["entry_cost"]["stderr"] == p["price_at_quoted_stderr"]
    assert saved["market_risk"] is None or saved["market_risk"]["coupon_rate"] == p["coupon_quoted"]
