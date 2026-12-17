import importlib
import json
import os
import sys
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from autocall.analysis import pricing as P
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.market import load_market
from autocall.market.snapshot import PROCESSED_PATH
from autocall.mc import price_note, simulate_black_scholes
from autocall.results import METRICS, ROOT

SPOT, RATE, DIV, SIGMA = 100.0, 0.03, 0.02, 0.20
SPEC = BASE_SPEC.with_(coupon_rate=0.07)
OBS = SPEC.obs_times()
DF = np.exp(-RATE * OBS)


def fwd(T):
    return SPOT * np.exp((RATE - DIV) * np.asarray(T, dtype=float))


@pytest.fixture(scope="module")
def paths() -> np.ndarray:
    return simulate_black_scholes(SIGMA, fwd, SPOT, OBS, 40_000, seed=11, antithetic=True)


@pytest.mark.parametrize(
    "coupon, expected",
    [
        (0.06756, 0.0675),
        (0.0675, 0.0675),
        (0.06750000000000001, 0.0675),  # float noise around a grid point
        (0.06749999999999999, 0.0675),
        (0.067499, 0.0670),
        (0.0679999, 0.0675),
        (0.0680, 0.0680),
        (0.1234, 0.1230),
        (0.0005, 0.0005),
        (0.0004999, 0.0),
        (0.0, 0.0),
    ],
)
def test_round_down_coupon(coupon, expected):
    assert P.round_down_coupon(coupon) == pytest.approx(expected, abs=1e-12)


def test_round_down_coupon_never_rounds_up_and_stays_on_the_grid():
    rng = np.random.default_rng(0)
    for c in rng.uniform(0.0, 0.2, 2000):
        q = P.round_down_coupon(c)
        assert q <= c + 1e-12
        assert c - q < 5e-4 + 1e-12
        assert abs(q * 1e4 / 5.0 - round(q * 1e4 / 5.0)) < 1e-9


def test_round_down_coupon_step_and_errors():
    assert P.round_down_coupon(0.0679, step_bp=25.0) == pytest.approx(0.0675, abs=1e-12)
    assert P.round_down_coupon(0.0679, step_bp=1.0) == pytest.approx(0.0679, abs=1e-12)
    with pytest.raises(ValueError):
        P.round_down_coupon(-0.001)
    with pytest.raises(ValueError):
        P.round_down_coupon(0.05, step_bp=0.0)


def test_rounding_stability_measures_the_distance_to_both_grid_points():
    s = P.rounding_stability(0.06756, 0.0675, 0.00007)
    assert s["distance_above_quoted_bp"] == pytest.approx(0.6)
    assert s["distance_below_next_grid_point_bp"] == pytest.approx(4.4)
    assert s["z_to_nearest_boundary"] == pytest.approx(0.6 / 0.7)
    assert s["resolution_threshold_z"] == P.ROUNDING_RESOLVED_Z and s["resolved"] is False
    far = P.rounding_stability(0.06775, 0.0675, 0.00005)  # 2.5 bp from both grid points, 0.5 bp standard error
    assert far["z_to_nearest_boundary"] == pytest.approx(5.0) and far["resolved"] is True


def test_escalated_paths_follows_the_inverse_square_rule_rounded_and_capped():
    # 4M paths at 1.5 bp for a 1 bp target: 4M x 2.25 x 1.1 = 9.9M, rounded up to 10M
    assert P.escalated_paths(4_000_000, 1.5, 1.0, 16_000_000, 1_000_000, 1.1) == 10_000_000
    # a standard error just above the target still adds at least one quantum
    assert P.escalated_paths(4_000_000, 1.0001, 1.0, 16_000_000, 1_000_000, 1.0) == 5_000_000
    # the cap binds
    assert P.escalated_paths(4_000_000, 3.0, 1.0, 16_000_000, 1_000_000, 1.1) == 16_000_000
    with pytest.raises(ValueError):
        P.escalated_paths(4_000_000, 0.0)
    with pytest.raises(ValueError):
        P.escalated_paths(0, 1.5)


def test_run_pricing_rejects_seeds_that_share_streams_before_simulating():
    # the guard runs before any use of the market: None is never touched
    with pytest.raises(ValueError, match="among timestep_extra_seeds"):
        P.run_pricing(None, BASE_SPEC, {**REFERENCE_MC, "seed": 7}, timestep_check_steps=52, timestep_extra_seeds=(7, 123))
    with pytest.raises(ValueError, match="repeat a seed"):
        P.run_pricing(None, BASE_SPEC, REFERENCE_MC, timestep_check_steps=52, timestep_extra_seeds=(7, 7))


def test_implied_flat_vol_recovers_the_root_of_a_monotone_function():
    f = lambda s: 0.02 + 0.3 * s + 2.0 * s**2
    assert P.implied_flat_vol(f, f(0.2063), 0.05, 0.6) == pytest.approx(0.2063, abs=1e-6)
    assert P.implied_flat_vol(f, f(0.05), 0.05, 0.6) == pytest.approx(0.05, abs=1e-6)  # root at the bracket end


def test_pool_estimates_is_the_inverse_variance_mean():
    p = P.pool_estimates([1.0, 3.0], [1.0, 1.0])
    assert p["value"] == pytest.approx(2.0) and p["stderr"] == pytest.approx(np.sqrt(0.5))
    assert p["chi2"] == pytest.approx(2.0) and p["dof"] == 1 and p["n_estimates"] == 2
    p = P.pool_estimates([1.0, 3.0], [1.0, 2.0])  # weights 1 and 1/4
    assert p["value"] == pytest.approx(1.4) and p["stderr"] == pytest.approx(1.0 / np.sqrt(1.25))
    single = P.pool_estimates([0.7], [0.2])
    assert single["value"] == 0.7 and single["stderr"] == 0.2 and single["chi2"] == 0.0 and single["dof"] == 0
    with pytest.raises(ValueError):
        P.pool_estimates([1.0, 2.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        P.pool_estimates([], [])


def test_static_view_is_generated_from_the_spec():
    v = P.static_view(BASE_SPEC)
    assert "80%" in v["client_long"][1] and "memory" not in v["client_long"][1]
    # with memory the catch-up is its own path-dependent leg, not part of the digital strip
    assert len(v["client_long"]) == 3 and "with memory" in v["client_long"][2] and "path-dependent" in v["client_long"][2]
    assert "no strip of European digitals replicates it" in v["client_long"][2]
    assert "without its memory, the note would be exactly" in v["text"] and "static_replication.local_vol.memory" in v["text"]
    assert "60% barrier" in v["client_short"][0] and "40% of a cash-or-nothing put at 60%" in v["client_short"][0]
    assert "from 1 to 4 (of 5)" in v["client_short"][1] and "100%" in v["client_short"][1]
    other = P.static_view(BASE_SPEC.with_(protection_barrier=0.5, coupon_barrier=0.7, memory=False, trigger_step_down=0.05))
    assert "50%-strike put plus 50% of a cash-or-nothing put at 50%" in other["client_short"][0]
    assert "70% coupon barrier" in other["client_long"][1] and "memory" not in other["client_long"][1]
    assert len(other["client_long"]) == 2 and "the note is exactly" in other["text"] and "memory leg" not in other["text"]
    assert "100% / 95% / 90% / 85%" in other["client_short"][1]


def test_implied_flat_vol_rejects_a_target_outside_the_bracket():
    f = lambda s: 0.02 + 0.3 * s
    with pytest.raises(ValueError):
        P.implied_flat_vol(f, f(0.05) - 0.01, 0.05, 0.6)
    with pytest.raises(ValueError):
        P.implied_flat_vol(f, f(0.6) + 0.01, 0.05, 0.6)


def test_implied_flat_vol_of_a_simulated_black_scholes_note_is_its_own_vol():
    def coupon(sigma):
        perf = simulate_black_scholes(sigma, fwd, SPOT, OBS, 20_000, seed=3, antithetic=True)  # same seed for every sigma
        return price_note(perf, BASE_SPEC, DF, True, TARGET_PRICE)["coupon"]

    assert P.implied_flat_vol(coupon, coupon(0.22), 0.10, 0.40) == pytest.approx(0.22, abs=1e-3)


def _counting(f):
    """`f` with the list of the arguments it was called with."""
    calls = []

    def g(s):
        calls.append(s)
        return f(s)

    return g, calls


def test_flat_vol_bracket_keeps_a_bracketing_sweep_range_and_reads_its_ends_only():
    f, calls = _counting(lambda s: 0.02 + 0.3 * s)
    for target in (f(0.2), f(0.1), f(0.3)):  # inside, and a root at either end
        calls.clear()
        out = P.flat_vol_bracket(f, target, 0.1, 0.3)
        assert out == {"lo": 0.1, "hi": 0.3, "bracketed": True, "widened": False, "evaluated": [0.1, 0.3]} and calls == [0.1, 0.3]


def test_flat_vol_bracket_widens_geometrically_on_the_side_that_misses():
    f = lambda s: 0.02 + 0.3 * s
    up = P.flat_vol_bracket(f, f(0.8), 0.1, 0.3)  # root above the sweep range: [0.3, 0.45], [0.45, 0.675], [0.675, 1.0125]
    assert (up["lo"], up["hi"], up["bracketed"], up["widened"]) == (0.675, 1.0125, True, True) and up["evaluated"] == [0.1, 0.3, 0.45, 0.675, 1.0125]
    assert P.implied_flat_vol(f, f(0.8), up["lo"], up["hi"]) == pytest.approx(0.8, abs=1e-6)
    down = P.flat_vol_bracket(f, f(0.03), 0.1, 0.3)  # below: [0.0667, 0.1], [0.0445, 0.0667], [0.0297, 0.0445] (ends rounded to 4 decimals)
    assert (down["lo"], down["hi"], down["bracketed"]) == (0.0297, 0.0445, True) and down["evaluated"] == [0.1, 0.3, 0.0667, 0.0445, 0.0297]
    edge = P.flat_vol_bracket(f, f(1.5), 0.1, 0.3)  # the root at the hard bound itself is found, never passed
    assert (edge["hi"], edge["bracketed"]) == (P.FLAT_VOL_HARD_RANGE[1], True)


def test_flat_vol_bracket_stops_at_the_hard_range_unbracketed():
    f = lambda s: 0.02 + 0.3 * s
    above = P.flat_vol_bracket(f, f(2.0), 0.1, 0.3)
    assert (above["lo"], above["hi"], above["bracketed"], above["widened"]) == (1.0125, 1.5, False, True) and above["evaluated"][-1] == 1.5
    below = P.flat_vol_bracket(f, f(0.005), 0.1, 0.3)
    assert (below["lo"], below["bracketed"]) == (0.01, False) and min(below["evaluated"]) == 0.01
    narrow = P.flat_vol_bracket(f, f(0.5), 0.1, 0.3, bounds=(0.1, 0.3))  # sweep range = hard range: nothing to widen
    assert narrow == {"lo": 0.1, "hi": 0.3, "bracketed": False, "widened": False, "evaluated": [0.1, 0.3]}
    odd = P.flat_vol_bracket(f, f(0.5), 0.1, 0.12, bounds=(0.1, 0.123444))  # a bound off the 4-decimal grid is reached, not looped on
    assert (odd["lo"], odd["hi"], odd["bracketed"]) == (0.12, 0.123444, False)


def test_coupon_curve_grid_is_the_default_grid_unless_a_coupon_falls_outside():
    default = P.coupon_curve_grid((0.0685, 0.0512))
    assert np.array_equal(default, np.linspace(0.0, 0.10, 101))  # bit for bit the default grid
    assert np.array_equal(P.coupon_curve_grid((0.0, 0.10, float("nan"))), np.linspace(0.0, 0.10, 101))  # ends inside; non-finite ignored
    high = P.coupon_curve_grid((0.1243, 0.0950))
    assert high[0] == 0.0 and high[-1] == pytest.approx(0.15) and high.size == 151 and np.allclose(np.diff(high), 0.001)
    low = P.coupon_curve_grid((-0.004, 0.03))
    assert low[0] == pytest.approx(-0.03) and low[-1] == 0.10 and np.allclose(np.diff(low), 0.001)


def test_coupon_with_influence_matches_price_note(paths):
    ref = price_note(paths, BASE_SPEC, DF, True, TARGET_PRICE)
    red, ann = P.leg_values(paths, BASE_SPEC, DF)
    c, se, influence = P.coupon_with_influence(red, ann, TARGET_PRICE, True)
    assert c == pytest.approx(ref["coupon"], abs=1e-14)
    assert se == pytest.approx(ref["coupon_stderr"], rel=1e-12)
    assert influence.mean() == pytest.approx(0.0, abs=1e-12)


def test_price_curve_matches_price_note_at_any_coupon(paths):
    red, ann = P.leg_values(paths, BASE_SPEC, DF)
    coupons = np.array([0.0, 0.03, 0.0675, 0.10])
    price, se = P.price_curve(red, ann, coupons, True)
    for c, p, s in zip(coupons, price, se):
        ref = price_note(paths, BASE_SPEC.with_(coupon_rate=float(c)), DF, True)
        assert p == pytest.approx(ref["price"], abs=1e-12)
        assert s == pytest.approx(ref["stderr"], rel=1e-9)


def test_ratio_estimate_of_proportional_samples_is_exact():
    den = np.random.default_rng(1).uniform(0.5, 1.5, 1000)
    r, se = P.ratio_estimate(2.0 * den, den, antithetic=False)
    assert r == pytest.approx(2.0, abs=1e-14) and se == pytest.approx(0.0, abs=1e-14)


def test_block_quantiles_estimate_and_standard_error():
    z = np.random.default_rng(2).standard_normal(20_000)
    v = np.concatenate([z, -z])  # antithetic layout
    mask = np.ones(v.size, dtype=bool)
    q, se = P.block_quantiles(v, mask, (0.5, 0.9), True)
    assert q[0] == pytest.approx(0.0, abs=1e-12)
    assert q[1] == pytest.approx(np.quantile(v, 0.9), abs=1e-14)
    assert 0.0 < se[1] < 0.05
    sub = v > 0.0
    q_sub, _ = P.block_quantiles(v, sub, (0.5,), True)
    assert q_sub[0] == pytest.approx(np.quantile(v[sub], 0.5), abs=1e-14)


def test_decomposition_identities(paths):
    d = P.decompose_note(paths, SPEC, DF, 0.07, True)
    ref = price_note(paths, SPEC, DF, True, TARGET_PRICE)
    assert d["price"]["value"] == pytest.approx(ref["price"], abs=1e-12)
    assert d["price"]["stderr"] == pytest.approx(ref["stderr"], rel=1e-9)
    assert d["redemption_leg"]["value"] == pytest.approx(ref["redemption_leg"], abs=1e-12)
    assert d["coupon_annuity"]["value"] == pytest.approx(ref["coupon_annuity"], abs=1e-12)
    assert d["pv_expected_coupons"]["value"] == pytest.approx(0.07 * ref["coupon_annuity"], abs=1e-12)

    red = d["pv_redemption"]
    early = sum(e["pv"]["value"] for e in red["early_by_year"])
    assert early == pytest.approx(red["early_total"]["value"], abs=1e-12)
    assert early + red["maturity_full"]["value"] + red["maturity_loss"]["value"] == pytest.approx(d["redemption_leg"]["value"], abs=1e-12)
    coupons = sum(c["pv"]["value"] for c in d["pv_coupons_by_year"])
    assert coupons == pytest.approx(d["pv_expected_coupons"]["value"], abs=1e-12)

    probs = [e["probability"]["value"] for e in d["end_probability_by_observation"]]
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(probs, ref["end_probability"], atol=1e-14)
    assert d["expected_life_years"]["value"] == pytest.approx(ref["expected_life_years"], abs=1e-12)

    mat = d["maturity"]
    alive = mat["p_alive_at_maturity"]["value"]
    assert alive == pytest.approx(probs[-1], abs=1e-14)
    assert mat["p_full_redemption"]["value"] + mat["p_capital_loss"]["value"] == pytest.approx(alive, abs=1e-12)
    cf_alive = np.asarray(paths)[:, -1]
    assert mat["p_capital_loss"]["value"] > 0.0
    assert mat["p_capital_loss"]["value"] < float((cf_alive < 0.6).mean()) + 1e-12  # the unconditional barrier probability bounds it from above
    assert 0.4 < mat["expected_loss_given_loss"]["value"] < 1.0
    assert mat["expected_loss_given_loss"]["value"] + mat["mean_terminal_perf_given_loss"]["value"] == pytest.approx(1.0, abs=1e-12)
    assert d["pv_redemption"]["par_at_end_date"]["value"] == pytest.approx(d["redemption_leg"]["value"] + mat["pv_principal_shortfall"]["value"], abs=1e-12)
    assert mat["pv_di_put_if_never_called"]["value"] >= mat["pv_principal_shortfall"]["value"]  # calling early cancels part of the put

    q = [r["value"] for r in d["terminal_perf_quantiles_alive"]]
    assert q == sorted(q) and all(r["stderr"] > 0.0 for r in d["terminal_perf_quantiles_alive"])
    assert all(v < 1e-12 for v in d["identity_checks"].values())


def test_decomposition_of_a_note_that_never_loses_capital():
    spec = BASE_SPEC.with_(coupon_rate=0.05, protection_barrier=0.01)
    perf = simulate_black_scholes(0.10, fwd, SPOT, OBS, 4000, seed=1, antithetic=True)
    d = P.decompose_note(perf, spec, DF, 0.05, True)
    assert d["maturity"]["p_capital_loss"]["value"] == 0.0
    assert d["maturity"]["expected_loss_given_loss"] is None


def test_coupon_attribution_is_an_exact_identity():
    est = lambda v: {"value": v, "stderr": 1e-4}
    lv = {"redemption_leg": est(0.8756), "coupon_annuity": est(1.545), "principal_shortfall": est(0.0571), "par_at_end_date": est(0.8756 + 0.0571)}
    bs = {"redemption_leg": est(0.8842), "coupon_annuity": est(1.767), "principal_shortfall": est(0.03657), "par_at_end_date": est(0.8842 + 0.03657)}
    a = P.coupon_attribution(lv, bs, 0.98)
    total = 1e4 * ((0.98 - 0.8756) / 1.545 - (0.98 - 0.8842) / 1.767)
    assert a["total_coupon_difference_bp"] == pytest.approx(total)
    parts = a["put_as_borne"]["coupon_bp"] + a["redemption_timing"]["coupon_bp"] + a["annuity"]["coupon_bp"]
    assert parts == pytest.approx(total, abs=1e-9)
    assert a["max_abs_reconstruction_error_bp"] < 1e-9
    assert a["put_as_borne"]["coupon_bp"] > 0.0  # a dearer put (larger shortfall) raises the coupon
    assert a["annuity"]["coupon_bp"] > 0.0  # a smaller annuity raises it


def test_terminal_cdf_vs_surface_on_a_flat_surface(paths):
    market = SimpleNamespace(
        spot=SPOT, fwd=fwd, df=lambda T: np.exp(-RATE * np.asarray(T, dtype=float)),
        surface=SimpleNamespace(implied_vol=lambda k, T: np.full(np.shape(k), SIGMA)),
    )  # fmt: skip
    T = float(OBS[-1])
    for row in P.terminal_cdf_vs_surface(market, paths, T, (-0.5, -1.0), True):
        expected = float(ndtr((row["log_moneyness"] + 0.5 * SIGMA**2 * T) / (SIGMA * np.sqrt(T))))
        assert row["surface_implied"] == pytest.approx(expected, rel=1e-6)
        assert abs(row["local_vol_mc"]["value"] - expected) < 4.0 * row["local_vol_mc"]["stderr"]


def test_lowest_quoted_moneyness_uses_the_nearest_expiry():
    q = SimpleNamespace(T=np.array([1.0, 1.0, 4.9, 4.9, 4.9, 9.0]), k=np.array([-0.4, 0.2, -1.3, -1.45, 0.5, -2.0]))
    assert P.lowest_quoted_moneyness(SimpleNamespace(quotes=q), 5.0) == pytest.approx(-1.45)
    assert P.lowest_quoted_moneyness(SimpleNamespace(quotes=q), 0.8) == pytest.approx(-0.4)


G = {
    "price": 0.98, "price_stderr": 0.001,
    "delta_per_1pct_spot": 0.006, "delta_stderr": 5e-5,
    "gamma_per_1pct_spot_squared": -5.8e-4, "gamma_stderr": 9.6e-5,
    "vega_per_vol_point": -0.00644, "vega_stderr": 4e-5,
    "rho_per_10bp": -0.00124, "rho_stderr": 1.8e-5,
    "dividend_per_10bp": -0.00062, "dividend_stderr": 1.8e-5,
    "bumps": {"spot": 0.01, "vol": 0.01, "rate": 0.001, "div": 0.001},
}  # fmt: skip


def test_greeks_table_scales_to_eur_and_reports_the_hedge_ratio():
    t = P.greeks_table(G, 10_000_000.0)
    assert t["delta"]["eur"] == pytest.approx(60_000.0) and t["delta"]["eur_stderr"] == pytest.approx(500.0)
    assert t["vega"]["eur"] == pytest.approx(-64_400.0)
    assert t["delta_equivalent_index_exposure_pct_of_notional"]["value"] == pytest.approx(60.0)
    assert set(t) >= {"delta", "gamma", "vega", "rho", "dividend", "price"}


def test_check_sign_compares_with_the_expected_sign_beyond_two_standard_errors():
    assert P.check_sign("delta", 0.006, 5e-5)["consistent"] is True
    assert P.check_sign("vega", -0.00644, 4e-5)["consistent"] is True
    assert P.check_sign("vega", +0.001, 4e-5)["consistent"] is False
    weak = P.check_sign("gamma", -1e-4, 9e-5)  # |z| < 2
    assert weak["measured_sign"] == "indistinguishable from 0" and weak["consistent"] is False
    assert P.check_sign("rho", -0.00124, 1.8e-5)["consistent"] is None  # no expectation recorded
    assert set(P.EXPECTED_SIGNS) == {"delta", "gamma", "vega", "rho", "dividend"}


TOP_KEYS = {
    "valuation_date", "spot", "spec", "target_price", "coupon_solved", "coupon_solved_stderr", "coupon_quoted",
    "price_at_quoted", "price_at_quoted_stderr", "mc", "decomposition", "flat_bs", "greeks", "funding_spread",
}  # fmt: skip
FILE_KEYS = TOP_KEYS | {"assumptions", "generated_by", "timestep_check"}
MC_KEYS = {"n_paths", "steps_per_year", "seed", "antithetic", "runtime_seconds"}


TINY_MC = {"n_paths": 20_000, "steps_per_year": 12, "seed": 5, "antithetic": True}
TINY_SWEEP = (0.14, 0.18, 0.22, 0.26)
# The tiny runs price load_market(). In the refresh gate (AUTOCALL_REFRESH_GATE=1) that is the date being refreshed, so most
# tests assert only what holds on any market; the regression values of the 2026-10-23 market are checked apart, outside the gate.
FROZEN_VALUATION_DATE = "2026-10-23"


def skip_unless_frozen_market(valuation_date: str) -> None:
    """Skip a regression check on the FROZEN_VALUATION_DATE values when the market priced is another one."""
    if os.environ.get("AUTOCALL_REFRESH_GATE") == "1":
        pytest.skip(f"refresh gate (AUTOCALL_REFRESH_GATE=1): the regression values of the {FROZEN_VALUATION_DATE} market are not asserted on the date being refreshed")
    if valuation_date != FROZEN_VALUATION_DATE:
        pytest.skip(f"the pointer names {valuation_date}: the regression values are those of the {FROZEN_VALUATION_DATE} market")


def _tiny_market():
    if not PROCESSED_PATH.exists():
        pytest.skip("no processed market file")
    market = load_market()
    if market.is_compact:
        pytest.skip(f"the pointer names the compact record of {market.valuation_date} (no quotes): run_pricing needs a full snapshot, which the refresh always points at")
    return market


def _tiny_pricing(market=None, **kwargs) -> P.PricingRun:
    market = _tiny_market() if market is None else market
    return P.run_pricing(market, BASE_SPEC, TINY_MC, include_greeks=False, **{"sweep_sigmas": TINY_SWEEP, **kwargs})


@pytest.fixture(scope="module")
def tiny_market():
    return _tiny_market()


@pytest.fixture(scope="module")
def tiny_run(tiny_market):
    return _tiny_pricing(tiny_market)


@pytest.fixture(scope="module")
def tiny_run_same_grid(tiny_market):
    """The same tiny run with the check grid equal to the headline grid: the time-step check must be skipped."""
    return _tiny_pricing(tiny_market, timestep_check_steps=TINY_MC["steps_per_year"])


def test_run_pricing_metrics_keys_and_quote_rule(tiny_run):
    m = tiny_run.metrics
    assert TOP_KEYS <= set(m) and MC_KEYS <= set(m["mc"])
    assert m["greeks"] is None
    assert m["coupon_quoted"] == P.round_down_coupon(m["coupon_solved"]) <= m["coupon_solved"]
    assert m["spec"]["coupon_rate"] == m["coupon_quoted"]
    # price is affine in the coupon on the same paths: price(quoted) = target - (solved - quoted) * annuity
    ann = m["legs_at_solved_coupon"]["coupon_annuity"]["value"]
    assert m["price_at_quoted"] == pytest.approx(m["target_price"] - (m["coupon_solved"] - m["coupon_quoted"]) * ann, abs=1e-12)
    assert m["price_at_quoted"] <= m["target_price"] + 1e-12
    assert m["issuer_margin_at_quoted"]["value"] >= 1.0 - m["target_price"] - 1e-12
    assert m["decomposition"]["price"]["value"] == pytest.approx(m["price_at_quoted"], abs=1e-12)


def test_run_pricing_flat_bs_funding_and_skew_blocks(tiny_run, tiny_market):
    """Holds on the market of any valuation date (the refresh gate runs it on the date being refreshed)."""
    m = tiny_run.metrics
    fb = m["flat_bs"]
    # the flat vols are the ATM-forward vols of the market priced, at the maturity named in the key
    assert fb["variants"]["5y_atm_forward_vol"]["flat_sigma"] == pytest.approx(P.atm_forward_vol(tiny_market, BASE_SPEC.maturity_years), rel=1e-12)
    assert fb["variants"]["1y_atm_forward_vol"]["flat_sigma"] == pytest.approx(P.atm_forward_vol(tiny_market, 1.0), rel=1e-12)
    assert [r["flat_sigma"] for r in fb["coupon_vs_flat_vol"]] == list(TINY_SWEEP)  # the sweep stays the one asked for, widened or not
    star = fb["implied_flat_vol_of_note"]
    atm = fb["variants"]["5y_atm_forward_vol"]
    if star["flat_sigma"] is None:  # no flat vol of the hard range reproduces the coupon: null with the reason
        assert star["unavailable_reason"] and star["stderr"] is None and star["bracket_widening"]["bracketed"] is False
        gap = fb["skew_effect"]["implied_flat_vol_minus_5y_atm_forward_vol_vol_points"]
        assert gap["value"] is None and gap["stderr"] is None and "unavailable_reason" in gap["reason"]
    else:
        assert star["coupon_at_root"]["value"] == pytest.approx(m["coupon_solved"], abs=1e-5)
        lo, hi = star["bracket_widening"]["bracket"] if "bracket_widening" in star else (min(TINY_SWEEP), max(TINY_SWEEP))
        assert lo <= star["flat_sigma"] <= hi and star["root_find"].startswith(f"Brent on [{lo}, {hi}]")
        # the coupon rises with the flat vol on common random numbers, so the implied flat vol is above the ATM-forward vol
        # exactly when the local-vol coupon is above the flat Black-Scholes one at that vol (on 2026-10-23 it is: the skew is paid for)
        assert (star["flat_sigma"] > atm["flat_sigma"]) == (m["coupon_solved"] > atm["coupon_solved"]["value"])
        gap = fb["skew_effect"]["implied_flat_vol_minus_5y_atm_forward_vol_vol_points"]
        assert gap["value"] == pytest.approx(100.0 * (star["flat_sigma"] - atm["flat_sigma"]), abs=1e-12) and gap["stderr"] == pytest.approx(100.0 * star["stderr"])
    coupons = [r["coupon"]["value"] for r in fb["coupon_vs_flat_vol"]]
    assert coupons == sorted(coupons)
    att = fb["skew_effect"]["attribution_of_the_coupon_difference"]
    assert att["max_abs_reconstruction_error_bp"] < 1e-6
    assert len(fb["skew_effect"]["explanation"]) == 4
    # the direction sentence compares solved with solved and gives the quoted local-vol coupon apart
    first = fb["skew_effect"]["explanation"][0]
    c_bs = fb["variants"]["5y_atm_forward_vol"]["coupon_solved"]["value"]
    assert "Both are SOLVED coupons" in first
    assert f"{100 * m['coupon_solved']:.2f}% under local vol against {100 * c_bs:.2f}% under flat Black-Scholes" in first
    assert f"The QUOTED local-vol coupon, the solved one rounded down to {P.QUOTE_STEP_BP:g} bp, is {100 * m['coupon_quoted']:.2f}%" in first

    rows = m["funding_spread"]["rows"]
    assert [r["spread_bp"] for r in rows] == [0.0, 25.0, 50.0, 100.0]
    c = [r["coupon_solved"]["value"] for r in rows]
    assert c == sorted(c) and rows[0]["difference_to_zero_spread_bp"]["value"] == 0.0
    assert rows[0]["coupon_solved"]["value"] == pytest.approx(m["coupon_solved"], abs=1e-14)


def test_run_pricing_timestep_check_is_a_paired_comparison(tiny_run):
    t = tiny_run.metrics["timestep_check"]
    assert (t["headline_steps_per_year"], t["check_steps_per_year"]) == (TINY_MC["steps_per_year"], P.TIMESTEP_CHECK_STEPS)
    d = t["difference_check_minus_headline_bp"]
    assert d["value"] == pytest.approx(1e4 * (t["coupon_solved_check"]["value"] - t["coupon_solved_headline"]["value"]), abs=1e-9)
    assert 0.0 < d["stderr"] < 1e4 * 2.0 * np.hypot(t["coupon_solved_headline"]["stderr"], t["coupon_solved_check"]["stderr"])
    assert t["coupon_quoted_on_check_grid"] == P.round_down_coupon(t["coupon_solved_check"]["value"])
    assert t["coupon_quoted_headline"] == tiny_run.metrics["coupon_quoted"]
    # independent seeds: each row is paired within its seed, the pool is the inverse-variance mean of all paired differences
    rows = t["independent_seeds"]
    assert [r["seed"] for r in rows] == list(P.TIMESTEP_EXTRA_SEEDS) and all(r["n_paths"] == 20_000 for r in rows)
    for r in rows:
        dd = r["difference_check_minus_headline_bp"]
        assert dd["value"] == pytest.approx(1e4 * (r["coupon_solved_check_grid"]["value"] - r["coupon_solved_headline_grid"]["value"]), abs=1e-9)
        assert 0.0 < dd["stderr"] < 1e4 * 2.0 * np.hypot(r["coupon_solved_headline_grid"]["stderr"], r["coupon_solved_check_grid"]["stderr"])
    pooled = t["pooled_difference_check_minus_headline_bp"]
    expected = P.pool_estimates([d["value"]] + [r["difference_check_minus_headline_bp"]["value"] for r in rows], [d["stderr"]] + [r["difference_check_minus_headline_bp"]["stderr"] for r in rows])
    assert pooled == expected and pooled["n_estimates"] == 1 + len(rows)
    head = t["pooled_coupon_solved_headline_grid"]
    assert head["coupon_quoted"] == P.round_down_coupon(head["value"]) and head["stderr"] < t["coupon_solved_headline"]["stderr"]
    assert t["reading"] == P.timestep_reading(t)
    # the comparison with the validation time-step fit is written later by run_validation, not by pricing
    assert "validation_fit_comparison" not in t and "timestep_convergence.pricing_check_comparison" in t["reading"]


def test_run_pricing_reads_no_validation_metrics():
    """No pricing <-> validation cycle: run_pricing takes no validation argument and its script reads backtest.json only."""
    import inspect

    assert "validation" not in inspect.signature(P.run_pricing).parameters
    src = (ROOT / "scripts" / "run_pricing.py").read_text()
    assert 'load_metrics("validation")' not in src and 'METRICS / "validation.json"' not in src
    assert 'load_metrics("backtest")' in src


def test_timestep_check_is_skipped_exactly_when_the_grids_are_equal(tiny_run, tiny_run_same_grid):
    # the default configuration runs the check: weekly check grid, daily headline and reference grids
    assert P.TIMESTEP_CHECK_STEPS == 52
    assert P.HEADLINE_MC["steps_per_year"] == REFERENCE_MC["steps_per_year"] != P.TIMESTEP_CHECK_STEPS
    assert tiny_run.metrics["timestep_check"] is not None  # 12-step headline, 52-step check
    assert tiny_run_same_grid.metrics["timestep_check"] is None  # 12-step headline, 12-step check
    # the check touches no other number: with or without it the rest of the metrics is identical
    a, b = tiny_run.metrics, tiny_run_same_grid.metrics
    for key in ("coupon_solved", "coupon_solved_stderr", "coupon_quoted", "price_at_quoted", "decomposition", "flat_bs", "funding_spread"):
        assert json.dumps(a[key], sort_keys=True, default=float) == json.dumps(b[key], sort_keys=True, default=float), key


def _fake_timestep_block(head: int, chk: int, n_extra_seeds: int = 2) -> dict:
    """Synthetic timestep_check block : coupon = 6.70% + 1% / steps, so the coarser grid is higher."""
    coupon = lambda steps: 0.067 + 0.01 / steps
    se = 7e-5
    d = 1e4 * (coupon(chk) - coupon(head))
    rows = [
        {
            "seed": int(seed),
            "n_paths": 1_000,
            "coupon_solved_headline_grid": {"value": coupon(head), "stderr": se},
            "coupon_solved_check_grid": {"value": coupon(chk), "stderr": se},
            "difference_check_minus_headline_bp": {"value": d + off, "stderr": 0.9},
        }
        for seed, off in list(zip(P.TIMESTEP_EXTRA_SEEDS, (0.3, -0.2)))[:n_extra_seeds]
    ]
    pooled = P.pool_estimates([d] + [r["difference_check_minus_headline_bp"]["value"] for r in rows], [0.8] + [0.9] * len(rows))
    block = {
        "headline_steps_per_year": head,
        "check_steps_per_year": chk,
        "n_paths": 2_000,
        "seed": 1,
        "coupon_solved_headline": {"value": coupon(head), "stderr": se},
        "coupon_solved_check": {"value": coupon(chk), "stderr": se},
        "difference_check_minus_headline_bp": {"value": d, "stderr": 0.8},
        "coupon_quoted_headline": P.round_down_coupon(coupon(head)),
        "coupon_quoted_on_check_grid": P.round_down_coupon(coupon(chk)),
        "independent_seeds": rows,
        "pooled_difference_check_minus_headline_bp": pooled,
        "pooled_coupon_solved_headline_grid": {**P.pool_estimates([coupon(head)] * (1 + len(rows)), [se] * (1 + len(rows))), "coupon_quoted": P.round_down_coupon(coupon(head))},
    }
    block["reading"] = P.timestep_reading(block)
    return block


@pytest.mark.parametrize("head, chk", [(252, 52), (52, 252), (12, 52)])
def test_timestep_reading_holds_for_a_coarser_or_finer_check_grid(head, chk):
    t = _fake_timestep_block(head, chk)
    text = t["reading"]
    coarse, fine = min(head, chk), max(head, chk)
    pooled = t["pooled_difference_check_minus_headline_bp"]
    coarse_minus_fine = pooled["value"] if chk == coarse else -pooled["value"]
    assert coarse_minus_fine > 0.0  # the synthetic coarser grid is higher by construction, whatever the orientation
    assert f"{chk} Euler steps per year, {'coarser' if chk == coarse else 'finer'} than the {head}-step headline grid" in text
    assert f"the {coarse}-step coupon minus the {fine}-step coupon, {coarse_minus_fine:+.2f} +- {pooled['stderr']:.2f} bp (pooled over the seeds)" in text
    assert f"what the move from {coarse} to {fine} steps per year buys" in text
    assert "validation.json (timestep_convergence)" in text and "validation.json: timestep_convergence.pricing_check_comparison" in text
    single = _fake_timestep_block(head, chk, n_extra_seeds=0)["reading"]
    assert "independent seed" not in single and "(headline seed)" in single
    with pytest.raises(ValueError):
        P.timestep_reading({**t, "check_steps_per_year": head})


def test_timestep_reading_summarises_many_seeds():
    t = _fake_timestep_block(252, 52)
    base = t["independent_seeds"][0]
    rows = [{**base, "seed": s, "difference_check_minus_headline_bp": {"value": 3.0 + 0.1 * i, "stderr": 1.26}} for i, s in enumerate(P.TIMESTEP_EXTRA_SEEDS)]
    text = P.timestep_reading({**t, "independent_seeds": rows})
    assert f"The same comparison on {len(rows)} independent seed(s)" in text and "differences from +3.00 to +4.10 bp, each with a standard error of 1.26 bp" in text
    assert f"(seeds {', '.join(str(s) for s in P.TIMESTEP_EXTRA_SEEDS)}; independent_seeds)" in text


def _run_pricing_script():
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module("run_pricing")


def _fake_pricing_metrics(head: int, timestep_check: dict | None, greeks_steps: int | None) -> dict:
    """Minimal synthetic metrics with the keys build_assumptions reads."""
    return {
        "target_price": TARGET_PRICE,
        "spec": {"protection_barrier": 0.6, "maturity_years": 5.0},
        "coupon_quoted": 0.067,
        "mc": {"n_paths": 4_000, "steps_per_year": head, "seed": 1, "coupon_stderr_bp": 0.7},
        "coupon_rounding_stability": {"distance_above_quoted_bp": 1.5, "distance_below_next_grid_point_bp": 3.5, "z_to_nearest_boundary": 2.1},
        "decomposition": {
            "maturity": {
                "lowest_quoted_log_moneyness": -1.4,
                "lowest_fitted_strike_over_initial_level": 0.28,
                "p_terminal_below_lowest_quoted_strike": {"value": 0.04, "stderr": 0.001},
            }
        },
        "terminal_distribution_vs_surface": {"max_relative_difference": 0.02},
        "timestep_check": timestep_check,
        "greeks": None if greeks_steps is None else {"mc": {**REFERENCE_MC, "steps_per_year": greeks_steps}},
        "issuer_economics": {"discount_curve_choice": [{"curve": "parity", "available": True}, {"curve": "ecb_aaa", "available": True}, {"curve": "ecb_all", "available": False}]},
        "levels_in_index_points": P.levels_in_index_points(BASE_SPEC, 6000.0),
        "observation_schedule": P.observation_schedule(BASE_SPEC, date(2026, 10, 23), 6000.0),
    }


REF_STEPS = REFERENCE_MC["steps_per_year"]


@pytest.mark.parametrize(
    "head, chk, greeks_steps",
    [(REF_STEPS, 52, REF_STEPS), (REF_STEPS, None, REF_STEPS), (52, REF_STEPS, REF_STEPS), (52, None, REF_STEPS), (12, 52, None)],
)
def test_build_assumptions_time_step_text_matches_the_grids(head, chk, greeks_steps):
    rp = _run_pricing_script()
    ts = None if chk is None else _fake_timestep_block(head, chk)
    m = _fake_pricing_metrics(head, ts, greeks_steps)
    texts = [a for a in rp.build_assumptions(m, {"n_launches": 100, "effective_independent_windows": 5.0}) if a.startswith("Time step:")]
    assert len(texts) == 1
    text = texts[0]
    if head == REF_STEPS:
        assert f"the headline runs on the {REF_STEPS} Euler steps per year of config.REFERENCE_MC" in text
        assert "of config.REFERENCE_MC (an off-reference grid" not in text and f"not on the {REF_STEPS} of config.REFERENCE_MC" not in text
    else:
        assert f"the headline runs on {head} Euler steps per year, not on the {REF_STEPS} of config.REFERENCE_MC" in text
    if greeks_steps is None:
        assert "Greeks" not in text
    elif greeks_steps == head:
        assert f"The Greeks run on the same {head}-step grid." in text and "cancels" not in text
    else:
        assert f"The Greeks run on {greeks_steps} steps per year (config.REFERENCE_MC), not on the {head}-step headline grid" in text
    if ts is None:
        assert "No time-step cross-check was run" in text and "validation.json (timestep_convergence)" in text
        assert ("equals the headline grid" in text) == (P.TIMESTEP_CHECK_STEPS == head)
    else:
        assert ts["reading"] in text and "No time-step cross-check" not in text
        assert f"repeats the headline solve on {chk} steps per year" in text


def test_rounding_assumption_follows_the_measured_z_and_the_target():
    rp = _run_pricing_script()
    m = _fake_pricing_metrics(REF_STEPS, None, None)
    text = rp.rounding_assumption(m)
    margin = f"{100 * (1.0 - TARGET_PRICE):g}%"
    assert f"the margin to par is at least {margin}" in text and f"margin of at least {margin}" in text
    assert "the rounding is resolved at the 2-standard-error threshold" in text  # z = 2.1
    weak = {**m, "coupon_rounding_stability": {**m["coupon_rounding_stability"], "z_to_nearest_boundary": 1.2}}
    assert "is not resolved at the 2-standard-error threshold" in rp.rounding_assumption(weak)
    other = {**m, "target_price": 0.97}
    assert "at least 3%" in rp.rounding_assumption(other) and "at least 2%" not in rp.rounding_assumption(other)


def test_issuer_and_schedule_assumptions_are_generated_and_appended_after_the_cited_ones():
    rp = _run_pricing_script()
    m = _fake_pricing_metrics(REF_STEPS, None, None)
    out = rp.build_assumptions(m, {"n_launches": 100, "effective_independent_windows": 5.0})
    # clause indexes are stable: new clauses are appended
    assert out[1].startswith("Reference note: BASE_SPEC.") and out[10].startswith("Wing of the surface") and out[16].startswith("Timings are wall-clock")
    assert out[-2] == rp.issuer_assumption(m) and out[-1] == rp.schedule_assumption(m) and len(out) == 19
    assert "sovereign proxies" in out[-2] and "overnight anchor" in out[-2] and "Not available on this valuation date: ecb_all" in out[-2]
    ok = {**m, "issuer_economics": {"discount_curve_choice": [{"curve": "parity", "available": True}]}}
    assert "Not available" not in rp.issuer_assumption(ok)
    assert "2026-10-23" in out[-1] and "6000.00 index points" in out[-1] and "payment lag is 0 business days" in out[-1] and "following TARGET business day" in out[-1]


def test_mc_assumption_reports_escalation_and_a_missed_target():
    rp = _run_pricing_script()
    base = {"n_paths": 4_000_000, "seed": 1, "coupon_stderr_bp": 0.7, "stderr_target_bp": 1.0, "stderr_target_met": True, "paths_escalated": False, "max_paths": 16_000_000}
    assert "raised" not in rp.mc_assumption(base) and "ABOVE" not in rp.mc_assumption(base)
    esc = {
        **base,
        "n_paths": 16_000_000,
        "n_paths_requested": 4_000_000,
        "paths_escalated": True,
        "coupon_stderr_bp": 1.2,
        "stderr_target_met": False,
        "escalation": [{"n_paths": 4_000_000, "coupon_stderr_bp": 2.4}, {"n_paths": 16_000_000, "coupon_stderr_bp": 1.2}],
    }
    text = rp.mc_assumption(esc)
    assert "raised from the 4,000,000 requested" in text and "4,000,000 paths, 2.40 bp; 16,000,000 paths, 1.20 bp" in text
    assert "ABOVE the 1 bp target at the 16,000,000-path cap" in text and "stderr_target_met false" in text


def test_wing_assumption_reads_the_barrier_of_the_spec():
    rp = _run_pricing_script()
    m = _fake_pricing_metrics(REF_STEPS, None, None)
    hist = {"n_launches": 100, "effective_independent_windows": 5.0}
    wing = [a for a in rp.build_assumptions(m, hist) if a.startswith("Wing of the surface")]
    assert len(wing) == 1 and "the 60% protection barrier lies above that strike" in wing[0] and "the put and the digital at the barrier" in wing[0]
    low = {**m, "spec": {"protection_barrier": 0.25, "maturity_years": 5.0}}
    wing = [a for a in rp.build_assumptions(low, hist) if a.startswith("Wing of the surface")]
    assert "The 25% protection barrier lies at or below that strike" in wing[0] and "rest on the extrapolated wing" in wing[0]


def test_timing_assumption_names_the_machine_of_the_run(monkeypatch, tmp_path):
    """The timing clause (assumptions[16]) describes the machine that ran the script: the macOS text names the Apple M4, a Linux runner reads Linux."""
    rp = _run_pricing_script()
    m, hist = _fake_pricing_metrics(REF_STEPS, None, None), {"n_launches": 100, "effective_independent_windows": 5.0}
    tail = " shared with other processes: indicative, and they vary from run to run."
    monkeypatch.setattr(rp.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(rp.platform, "machine", lambda: "arm64")
    commands = []
    monkeypatch.setattr(rp.subprocess, "run", lambda cmd, *a, **k: commands.append(cmd) or SimpleNamespace(stdout="Apple M4\n"))
    assert rp.build_assumptions(m, hist)[16] == "Timings are wall-clock on an Apple M4" + tail
    # by its absolute path: the launchd job's PATH (ops/launchd/com.autocall.refresh.plist) has no /usr/sbin, where sysctl lives
    assert commands and all(c[0] == "/usr/sbin/sysctl" for c in commands)

    def no_sysctl(*a, **k):
        raise OSError("no sysctl (test input)")

    monkeypatch.setattr(rp.subprocess, "run", no_sysctl)
    assert rp.build_assumptions(m, hist)[16] == "Timings are wall-clock on a Darwin arm64 machine" + tail
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 7763 64-Core Processor\n")
    monkeypatch.setattr(rp, "CPUINFO", cpuinfo)
    monkeypatch.setattr(rp.platform, "system", lambda: "Linux")
    monkeypatch.setattr(rp.platform, "machine", lambda: "x86_64")
    text = rp.build_assumptions(m, hist)[16]
    assert text == "Timings are wall-clock on a Linux x86_64 machine (AMD EPYC 7763 64-Core Processor)" + tail and "Apple" not in text
    monkeypatch.setattr(rp, "CPUINFO", tmp_path / "missing")
    assert rp.build_assumptions(m, hist)[16] == "Timings are wall-clock on a Linux x86_64 machine" + tail


def _fake_skew_metrics(lv: float, star: float | None, atm_sigma: float = 0.1775, atm_coupon: float = 0.0542) -> dict:
    """Synthetic metrics with the keys fig_skew_effect reads: a 10%-30% sweep whose coupon rises from 2.8% to 11.6%."""
    sweep = [{"flat_sigma": s, "coupon": {"value": 0.028 + 0.44 * (s - 0.10), "stderr": 7e-5}} for s in np.round(np.linspace(0.10, 0.30, 21), 4)]
    return {
        "target_price": TARGET_PRICE,
        "coupon_solved": lv,
        "coupon_solved_stderr": 7e-5,
        "flat_bs": {
            "coupon_vs_flat_vol": sweep,
            "implied_flat_vol_of_note": {"flat_sigma": star},
            "variants": {"5y_atm_forward_vol": {"flat_sigma": atm_sigma, "coupon_solved": {"value": atm_coupon}}},
        },
    }


def test_skew_figure_labels_carry_the_sign_of_the_differences(monkeypatch):
    """An implied flat vol below the ATM-forward vol and a local-vol coupon below the ATM one carry a true minus sign, never '+-'."""
    rp = _run_pricing_script()
    figs = _capture_figures(monkeypatch, rp)
    rp.fig_skew_effect(_fake_skew_metrics(lv=0.0500, star=0.1655), "pricing_skew_effect.png")
    texts = [t.get_text() for t in figs[0].axes[0].texts]
    assert "\u22121.20 vol points" in texts and "\u221242 bp\nof coupon" in texts and not any("+-" in t or f"-{d}" in t for t in texts for d in "0123456789")
    rp.fig_skew_effect(_fake_skew_metrics(lv=0.0671, star=0.2049), "pricing_skew_effect.png")
    texts = [t.get_text() for t in figs[1].axes[0].texts]
    assert "+2.74 vol points" in texts and "+129 bp\nof coupon" in texts  # positive differences keep their '+'
    plt_close(figs)


@pytest.mark.parametrize("lv", [0.1203, 0.1231, 0.0250])
def test_skew_figure_null_case_text_stays_inside_the_axes(monkeypatch, lv):
    """No implied flat vol: the reason printed next to the local-vol line stays inside the axes, also when the coupon tops the sweep or sits below it."""
    rp = _run_pricing_script()
    figs = _capture_figures(monkeypatch, rp)
    rp.fig_skew_effect(_fake_skew_metrics(lv=lv, star=None), "pricing_skew_effect.png")
    fig = figs[0]
    ax = fig.axes[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = ax.get_window_extent(renderer)
    note = [t for t in ax.texts if t.get_text().startswith("no flat vol of the range searched")]
    assert len(note) == 1
    tb = note[0].get_window_extent(renderer)
    assert box.x0 - 0.5 <= tb.x0 and tb.x1 <= box.x1 + 0.5 and box.y0 - 0.5 <= tb.y0 and tb.y1 <= box.y1 + 0.5, (tuple(tb.extents), tuple(box.extents))
    plt_close(figs)


def test_run_pricing_escalates_on_the_same_seed_up_to_the_cap():
    run = _tiny_pricing(max_paths=2 * TINY_MC["n_paths"], stderr_target_bp=0.01, timestep_check_steps=None)
    mc = run.metrics["mc"]
    assert mc["n_paths_requested"] == TINY_MC["n_paths"] and mc["n_paths"] == mc["max_paths"] == 2 * TINY_MC["n_paths"]
    assert mc["paths_escalated"] is True and mc["stderr_target_met"] is False and mc["seed"] == TINY_MC["seed"]
    assert [e["n_paths"] for e in mc["escalation"]] == [TINY_MC["n_paths"], 2 * TINY_MC["n_paths"]]
    assert mc["escalation"][1]["coupon_stderr_bp"] < mc["escalation"][0]["coupon_stderr_bp"]
    assert mc["coupon_stderr_bp"] == pytest.approx(mc["escalation"][-1]["coupon_stderr_bp"])
    assert "up to 40,000 paths" in mc["escalation_rule"]


def test_run_pricing_without_cap_keeps_the_requested_paths(tiny_run):
    mc = tiny_run.metrics["mc"]
    assert mc["max_paths"] is None and mc["paths_escalated"] is False and len(mc["escalation"]) == 1
    assert mc["stderr_target_met"] == (mc["coupon_stderr_bp"] <= mc["stderr_target_bp"])
    assert mc["escalation_rule"].startswith("fixed path count")


def test_run_pricing_arrays_for_the_figures(tiny_run):
    a, m = tiny_run.arrays, tiny_run.metrics
    # the notes alive at maturity are the paths that end at the last observation (any market; 0.21 on 2026-10-23, checked apart)
    p_last = m["decomposition"]["end_probability_by_observation"][-1]["probability"]["value"]
    assert a["terminal_perf_alive"].size == pytest.approx(p_last * a["n_paths"], abs=1e-6)
    assert a["price_lv"].shape == a["coupon_grid"].shape == a["price_bs_se"].shape
    assert np.all(np.diff(a["price_lv"]) > 0.0)
    # the coupon grid of the price-versus-coupon figure holds both solved coupons
    c_bs = m["flat_bs"]["variants"]["5y_atm_forward_vol"]["coupon_solved"]["value"]
    assert a["coupon_grid"][0] <= min(m["coupon_solved"], c_bs) and max(m["coupon_solved"], c_bs) <= a["coupon_grid"][-1]


def test_run_pricing_regression_on_the_frozen_market(tiny_run):
    """Values of the 2026-10-23 market (a frozen fixture date): checked on that market, outside the refresh gate, only."""
    m = tiny_run.metrics
    skip_unless_frozen_market(m["valuation_date"])
    fb = m["flat_bs"]
    assert fb["variants"]["5y_atm_forward_vol"]["flat_sigma"] == pytest.approx(0.1775, abs=2e-3)
    assert fb["variants"]["1y_atm_forward_vol"]["flat_sigma"] == pytest.approx(0.1777, abs=2e-3)
    star = fb["implied_flat_vol_of_note"]
    assert 0.14 <= star["flat_sigma"] <= 0.26 and "bracket_widening" not in star  # the fixture's sweep range brackets the root, no widening
    assert star["flat_sigma"] > fb["variants"]["5y_atm_forward_vol"]["flat_sigma"]  # the skew is paid for
    a = tiny_run.arrays
    assert a["terminal_perf_alive"].size == pytest.approx(0.21 * a["n_paths"], rel=0.15)
    assert a["coupon_grid"].size == 101 and a["coupon_grid"][-1] == 0.10  # the solved coupons lie inside the default grid


UNCHANGED_BY_THE_BRACKET = ("valuation_date", "coupon_solved", "coupon_solved_stderr", "coupon_quoted", "price_at_quoted", "decomposition", "funding_spread", "issuer_economics")


@pytest.fixture(scope="module")
def tiny_star(tiny_run) -> float:
    star = tiny_run.metrics["flat_bs"]["implied_flat_vol_of_note"]["flat_sigma"]
    if star is None:
        pytest.skip("no implied flat vol on this market (published null with its reason): the sweeps below are placed around it")
    return star


def _capture_figures(monkeypatch, rp) -> list:
    """Figures the script would save, kept open for inspection instead of written."""
    figs = []
    monkeypatch.setattr(rp, "save", lambda fig, name: figs.append(fig) or f"results/figures/{name}")
    return figs


@pytest.mark.parametrize("side", ["root above the sweep", "root below the sweep"])
def test_run_pricing_widens_the_bracket_when_the_sweep_misses_the_root(tiny_market, tiny_run, tiny_star, side, monkeypatch):
    """A sweep range that misses the root (what the default 10%-30% does in a high-vol market) does not raise: the bracket widens."""
    sweep = (round(tiny_star / 3, 4), round(tiny_star / 2, 4)) if side == "root above the sweep" else (round(2 * tiny_star, 4), round(3 * tiny_star, 4))
    run = _tiny_pricing(tiny_market, sweep_sigmas=sweep, timestep_check_steps=None)
    m = run.metrics
    star = m["flat_bs"]["implied_flat_vol_of_note"]
    # the same root up to the jitter of the Monte Carlo coupon curve: same seed, so the same curve in sigma, but each path's
    # barrier crossing makes it a staircase, and Brent from another bracket may stop at another crossing of the target
    # (1.7e-5 apart on the 23/10 market +20 vol points, 0.003 standard errors); a tenth of the root's standard error allows for
    # that and still catches a root of another bracket
    se = tiny_run.metrics["flat_bs"]["implied_flat_vol_of_note"]["stderr"]
    assert star["flat_sigma"] == pytest.approx(tiny_star, abs=0.1 * se)
    assert star["coupon_at_root"]["value"] == pytest.approx(m["coupon_solved"], abs=1e-5) and star["stderr"] > 0.0
    w = star["bracket_widening"]
    assert w["sweep_range"] == list(sweep) and w["bracketed"] is True and w["hard_range"] == list(P.FLAT_VOL_HARD_RANGE)
    assert w["bracket"][0] <= star["flat_sigma"] <= w["bracket"][1] and star["root_find"].startswith(f"Brent on [{w['bracket'][0]}, {w['bracket'][1]}]")
    assert "does not bracket the local-vol coupon, so the bracket was widened" in star["root_find"]
    ends = w["coupons_at_bracket_ends"]
    assert len(ends) >= 3 and all(e["coupon"]["stderr"] > 0.0 for e in ends) and [e["flat_sigma"] for e in ends[:2]] == list(sweep)
    assert [r["flat_sigma"] for r in m["flat_bs"]["coupon_vs_flat_vol"]] == list(sweep)  # the published sweep is not extended
    for key in UNCHANGED_BY_THE_BRACKET:  # nothing else depends on the bracket
        assert json.dumps(m[key], sort_keys=True, default=float) == json.dumps(tiny_run.metrics[key], sort_keys=True, default=float), key
    rp = _run_pricing_script()
    text = rp.flat_vol_assumption(m)
    assert text.startswith("Implied flat vol of the note: Brent root") and "did not bracket the local-vol coupon" in text and "the root lies in" in text
    figs = _capture_figures(monkeypatch, rp)
    rp.fig_skew_effect(m, "pricing_skew_effect.png")
    ax = figs[0].axes[0]
    lo, hi = ax.get_xlim()
    assert lo <= 100 * star["flat_sigma"] <= hi and ax.get_ylim()[0] <= 100 * m["coupon_solved"] <= ax.get_ylim()[1]  # the root stays on the figure
    plt_close(figs)


def test_run_pricing_publishes_the_implied_flat_vol_as_null_with_the_reason_outside_the_hard_range(tiny_market, tiny_run, tiny_star, monkeypatch):
    """No flat vol of the hard range reproduces the coupon: null numbers and the reason, and every other block is still written."""
    sweep = (round(tiny_star / 3, 4), round(tiny_star / 2, 4))
    bounds = (sweep[0], round(1.4 * sweep[1], 4))  # one widening step reaches the upper bound, still below the root
    run = _tiny_pricing(tiny_market, sweep_sigmas=sweep, timestep_check_steps=None, flat_vol_bounds=bounds)
    m = run.metrics
    star = m["flat_bs"]["implied_flat_vol_of_note"]
    assert {k: star[k] for k in ("flat_sigma", "stderr", "coupon_at_root", "slope_coupon_per_vol_point")} == dict.fromkeys(("flat_sigma", "stderr", "coupon_at_root", "slope_coupon_per_vol_point"))
    assert star["coupon_target_local_vol"] == {"value": m["coupon_solved"], "stderr": m["coupon_solved_stderr"]}
    assert "is above the flat Black-Scholes coupon" in star["unavailable_reason"] and f"sigma = {bounds[1]:g}" in star["unavailable_reason"]
    assert star["root_find"].startswith("no root") and star["bracket_widening"]["bracketed"] is False and star["bracket_widening"]["bracket"] == [sweep[1], bounds[1]]
    skew = m["flat_bs"]["skew_effect"]
    gap = skew["implied_flat_vol_minus_5y_atm_forward_vol_vol_points"]  # a null with its reason
    assert gap["value"] is None and gap["stderr"] is None and "flat_bs.implied_flat_vol_of_note.unavailable_reason" in gap["reason"]
    assert len(skew["explanation"]) == 4 and "the implied flat vol of the note is not computed" in skew["explanation"][0]
    assert skew["coupon_difference_bp"]["value"] == tiny_run.metrics["flat_bs"]["skew_effect"]["coupon_difference_bp"]["value"]
    for key in UNCHANGED_BY_THE_BRACKET:  # the headline, the quote, the funding rows: computed as usual
        assert json.dumps(m[key], sort_keys=True, default=float) == json.dumps(tiny_run.metrics[key], sort_keys=True, default=float), key
    json.dumps(m, allow_nan=False, default=float)  # a null, not a NaN
    rp = _run_pricing_script()
    assert "implied_flat_vol_of_note is null with its reason" in rp.flat_vol_assumption(m)
    figs = _capture_figures(monkeypatch, rp)
    rp.fig_skew_effect(m, "pricing_skew_effect.png")
    ax = figs[0].axes[0]
    assert any("no flat vol of the range searched" in t.get_text() for t in ax.texts) and not any("implied flat vol of the note" in t.get_text() for t in ax.texts)
    assert ax.get_ylim()[0] <= 100 * m["coupon_solved"] <= ax.get_ylim()[1]
    plt_close(figs)


def plt_close(figs: list) -> None:
    import matplotlib.pyplot as plt

    for fig in figs:
        plt.close(fig)


def test_saved_metrics_file_is_complete_and_coherent():
    path = METRICS / "pricing.json"
    if not path.exists():
        pytest.skip("results/metrics/pricing.json not generated (run scripts/run_pricing.py)")
    m = json.loads(path.read_text())
    assert FILE_KEYS <= set(m) and MC_KEYS <= set(m["mc"])
    assert m["generated_by"] == "scripts/run_pricing.py" and isinstance(m["assumptions"], list) and m["assumptions"]
    assert m["coupon_quoted"] == P.round_down_coupon(m["coupon_solved"])
    # the flag is published either way (above the path cap the file says so instead of failing)
    assert m["mc"]["stderr_target_met"] == (m["mc"]["coupon_stderr_bp"] <= m["mc"]["stderr_target_bp"])
    assert m["mc"]["n_paths"] >= m["mc"]["n_paths_requested"] and len(m["mc"]["escalation"]) >= 1
    rs = m["coupon_rounding_stability"]
    assert rs["resolved"] == (rs["z_to_nearest_boundary"] >= rs["resolution_threshold_z"])
    mat = m["decomposition"]["maturity"]
    assert 0.0 < mat["lowest_fitted_strike_over_initial_level"] < 1.0 and mat["lowest_fitted_strike_definition"]
    assert m["price_at_quoted"] <= m["target_price"] + 1e-12
    assert m["greeks"] is not None and {"sticky_moneyness", "sticky_strike", "sign_checks"} <= set(m["greeks"])
    probs = [e["probability"]["value"] for e in m["decomposition"]["end_probability_by_observation"]]
    assert sum(probs) == pytest.approx(1.0, abs=1e-9)
    assert [r["spread_bp"] for r in m["funding_spread"]["rows"]] == [0.0, 25.0, 50.0, 100.0]
    # the implied flat vol is a number with its standard error, or null with the reason
    star = m["flat_bs"]["implied_flat_vol_of_note"]
    gap = m["flat_bs"]["skew_effect"]["implied_flat_vol_minus_5y_atm_forward_vol_vol_points"]
    if star["flat_sigma"] is None:
        assert star["stderr"] is None and gap["value"] is None and star["unavailable_reason"] and star["bracket_widening"]["bracketed"] is False
    else:
        assert star["stderr"] > 0.0 and gap["value"] is not None and "unavailable_reason" not in star
    # generated texts follow the grids actually run
    assert m["greeks"]["price_note"] == P.greeks_price_note(m["greeks"]["mc"], m["mc"])
    if m["timestep_check"] is not None:
        t = m["timestep_check"]
        assert t["reading"] == P.timestep_reading(t)
        assert t["headline_steps_per_year"] == m["mc"]["steps_per_year"]
        assert "validation_fit_comparison" not in t


@pytest.mark.parametrize("head_steps, greeks_steps", [(252, 252), (252, 52), (52, 252)])
def test_greeks_price_note_follows_the_two_grids(head_steps, greeks_steps):
    head = {**REFERENCE_MC, "n_paths": 4_000_000, "steps_per_year": head_steps}
    g = {**REFERENCE_MC, "steps_per_year": greeks_steps}
    text = P.greeks_price_note(g, head)
    assert f"({g['n_paths']:,} paths, {greeks_steps} steps per year)" in text and f"{head['n_paths']:,} paths" in text
    if head_steps == greeks_steps:
        assert "Monte Carlo noise only" in text and "coarser" not in text and "relative to" not in text
    else:
        coarse, fine = sorted((head_steps, greeks_steps))
        assert f"time-step bias of the {coarse}-step grid relative to the {fine}-step grid" in text and "noise only" not in text
    assert "if the two Euler grids differ" in P.greeks_price_note(g)


class _FlatMarket:
    """Minimal market for the discounting-only functions: flat continuously compounded rate RATE, no surface."""

    valuation_date = date(2026, 10, 23)
    spot = SPOT

    def df(self, T):
        return np.exp(-RATE * np.asarray(T, dtype=float))


def _rates(day="2026-10-23", aaa=RATE - 0.005, estr=0.02442, tenors=(1.0, 2.0, 3.0, 4.0, 5.0, 10.0)):
    """A dict shaped like load_reference_rates, with a flat AAA curve."""
    return {
        "valuation_date": day,
        "aaa": {"available": True, "tenors": list(tenors), "zero_rates": [aaa] * len(tenors)},
        "all": {"available": True, "tenors": list(tenors), "zero_rates": [aaa + 0.01] * len(tenors)},
        "estr": {"available": True, "rate": estr},
    }


@pytest.fixture(scope="module")
def issuer(paths):
    return P.issuer_economics(paths, _FlatMarket(), SPEC, TARGET_PRICE, True, reference_rates=_rates())


def test_issuer_economics_risk_free_value_at_zero_spread_is_the_target_exactly(issuer):
    row0 = issuer["rows"][0]
    assert row0["spread_bp"] == 0.0
    assert row0["risk_free_value_at_coupon"] == {"value": TARGET_PRICE, "stderr": 0.0}
    assert row0["investor_credit_premium"] == {"value": 0.0, "stderr": 0.0}
    assert row0["difference_to_zero_spread_bp"] == {"value": 0.0, "stderr": 0.0}
    assert row0["margin_to_par_at_issuer_curve"] == 1.0 - TARGET_PRICE


def test_issuer_economics_rows_match_an_independent_solve_and_valuation(issuer, paths):
    """The coupon solved on the funding-spread curve, and the value of that note on the base curve."""
    spreads = [r["spread_bp"] for r in issuer["rows"]]
    assert spreads == [1e4 * s for s in P.FUNDING_SPREADS]
    for r in issuer["rows"]:
        s = r["spread_bp"] / 1e4
        solved = price_note(paths, SPEC, DF * np.exp(-s * OBS), True, target_price=TARGET_PRICE)
        assert r["coupon_solved"]["value"] == pytest.approx(solved["coupon"], abs=1e-12)
        assert r["coupon_solved"]["stderr"] == pytest.approx(solved["coupon_stderr"], abs=1e-12)
        held = price_note(paths, SPEC.with_(coupon_rate=solved["coupon"]), DF, True)  # that coupon, valued on the base curve
        assert r["risk_free_value_at_coupon"]["value"] == pytest.approx(held["price"], abs=1e-12)
        assert r["investor_credit_premium"]["value"] == pytest.approx(held["price"] - TARGET_PRICE, abs=1e-12)
        assert r["margin_to_par_at_risk_free_curve"]["value"] == pytest.approx(1.0 - held["price"], abs=1e-12)
        # par = target + credit premium + margin on the risk-free curve
        assert TARGET_PRICE + r["investor_credit_premium"]["value"] + r["margin_to_par_at_risk_free_curve"]["value"] == pytest.approx(1.0, abs=1e-12)


def test_issuer_economics_premium_grows_with_the_spread_and_carries_a_paired_standard_error(issuer):
    prem = [r["investor_credit_premium"] for r in issuer["rows"]]
    assert [p["value"] for p in prem] == sorted(p["value"] for p in prem) and prem[1]["value"] > 0.0
    se = [p["stderr"] for p in prem]
    assert se[0] == 0.0 and all(a < b for a, b in zip(se, se[1:])) and se[-1] < 2e-3  # paired: far below the 1e-3 level of a coupon standard error x annuity
    coupons = [r["coupon_solved"]["value"] for r in issuer["rows"]]
    assert coupons == sorted(coupons)
    d = issuer["rows"][-1]["difference_to_zero_spread_bp"]
    assert d["value"] == pytest.approx(1e4 * (coupons[-1] - coupons[0]), abs=1e-9) and 0.0 < d["stderr"] < 1.0


def test_issuer_economics_discount_curve_choice_reprices_the_same_paths_on_the_ecb_curve(issuer, paths):
    base, aaa, allc = issuer["discount_curve_choice"]
    assert base["curve"] == "parity" and base["minus_base_bp"] == {"value": 0.0, "stderr": 0.0} and not base["proxy"]
    assert aaa["curve"] == "ecb_aaa" and aaa["available"] and aaa["proxy"] and allc["curve"] == "ecb_all"
    direct = price_note(paths, SPEC, np.exp(-(RATE - 0.005) * OBS), True, target_price=TARGET_PRICE)["coupon"]
    assert aaa["coupon_solved"]["value"] == pytest.approx(direct, abs=1e-12)
    assert aaa["minus_base_bp"]["value"] == pytest.approx(1e4 * (direct - base["coupon_solved"]["value"]), abs=1e-9)
    assert aaa["minus_base_bp"]["value"] < 0.0 < allc["minus_base_bp"]["value"]  # lower discount rates, lower coupon; higher rates, higher coupon
    assert 0.0 < aaa["minus_base_bp"]["stderr"] < 0.5 and 0.0 < allc["minus_base_bp"]["stderr"] < 0.5


def test_issuer_economics_curve_spreads_from_the_valuation_date_row(issuer):
    cs = issuer["curve_spreads"]
    assert cs["parity_minus_estr_1y_bp"] == pytest.approx(1e4 * (RATE - 0.02442), abs=1e-9)
    assert cs["parity_minus_aaa_1y_bp"] == pytest.approx(50.0, abs=1e-9) and cs["parity_minus_aaa_5y_bp"] == pytest.approx(50.0, abs=1e-9)
    assert cs["unavailable_reasons"] == {} and cs["inputs"]["estr_rate"] == 0.02442
    assert issuer["valuation_date"] == "2026-10-23"


@pytest.mark.parametrize(
    "rates, why",
    [
        (None, "without reference_rates"),
        (_rates(day="2026-10-22"), "are those of 2026-10-22"),  # another date: not used
    ],
)
def test_issuer_economics_without_the_valuation_date_gives_null_with_a_reason(paths, rates, why):
    out = P.issuer_economics(paths, _FlatMarket(), SPEC, TARGET_PRICE, True, reference_rates=rates)
    for c in out["discount_curve_choice"][1:]:
        assert c["available"] is False and c["coupon_solved"] is None and c["minus_base_bp"] is None and why in c["reason"]
    cs = out["curve_spreads"]
    for key in ("parity_minus_estr_1y_bp", "parity_minus_aaa_1y_bp", "parity_minus_aaa_5y_bp"):
        assert cs[key] is None and why in cs["unavailable_reasons"][key]
    assert out["rows"][0]["risk_free_value_at_coupon"]["value"] == TARGET_PRICE  # the funding-spread rows need no ECB data


def test_issuer_economics_curve_outside_the_published_tenors_is_not_extrapolated(paths):
    out = P.issuer_economics(paths, _FlatMarket(), SPEC, TARGET_PRICE, True, reference_rates=_rates(tenors=(2.0, 10.0)))  # the 1y observation is below 2y
    aaa = out["discount_curve_choice"][1]
    assert aaa["available"] is False and "no extrapolation" in aaa["reason"]
    assert out["curve_spreads"]["parity_minus_aaa_1y_bp"] is None and out["curve_spreads"]["parity_minus_aaa_5y_bp"] == pytest.approx(50.0, abs=1e-9)


def _write_ecb(tmp_path, curve_days=("2026-10-22", "2026-10-23"), estr_days=("2026-10-22",)):
    rows = [f"{d},{c},{t:g},{z}\n" for d in curve_days for c, z in (("aaa", 0.03), ("all", 0.035)) for t in (1.0, 5.0)]
    (tmp_path / P.ECB_CURVE_FILE).write_text("date,curve,tenor_years,zero_rate\n" + "".join(rows))
    (tmp_path / P.ECB_ESTR_FILE).write_text("date,rate\n" + "".join(f"{d},0.0244\n" for d in estr_days))


def test_load_reference_rates_reads_the_valuation_date_only(tmp_path):
    _write_ecb(tmp_path)
    r = P.load_reference_rates(date(2026, 10, 23), tmp_path)
    assert r["valuation_date"] == "2026-10-23"
    assert r["aaa"] == {"available": True, "tenors": [1.0, 5.0], "zero_rates": [0.03, 0.03]}
    assert r["all"]["zero_rates"] == [0.035, 0.035]
    # the ESTR file stops the day before: no neighbouring date is used, the reason names the last date
    assert r["estr"]["available"] is False and "no row dated 2026-10-23" in r["estr"]["reason"] and "2026-10-22" in r["estr"]["reason"]
    assert P.load_reference_rates(date(2026, 10, 22), tmp_path)["estr"] == {"available": True, "rate": 0.0244}


def test_load_reference_rates_missing_date_or_file_gives_null_with_a_reason(tmp_path):
    _write_ecb(tmp_path, curve_days=("2026-10-20",))
    r = P.load_reference_rates(date(2026, 10, 23), tmp_path)
    for key in ("aaa", "all"):
        assert r[key]["available"] is False and "2026-10-20" in r[key]["reason"] and "never used" in r[key]["reason"]
    empty = P.load_reference_rates(date(2026, 10, 23), tmp_path / "absent")
    assert all(empty[k]["available"] is False and "not found" in empty[k]["reason"] for k in ("aaa", "all", "estr"))


def test_curve_zero_rate_interpolates_linearly_and_never_extrapolates():
    entry = {"available": True, "tenors": [1.0, 5.0], "zero_rates": [0.02, 0.04]}
    assert P.curve_zero_rate(entry, 1.0) == 0.02 and P.curve_zero_rate(entry, 5.0) == 0.04
    assert P.curve_zero_rate(entry, 3.0) == pytest.approx(0.03)
    assert P.curve_zero_rate(entry, 0.5) is None and P.curve_zero_rate(entry, 5.5) is None
    assert P.curve_zero_rate({"available": False, "reason": "x"}, 1.0) is None and P.curve_zero_rate(None, 1.0) is None


def test_parity_zero_rate_inverts_the_discount_factor():
    assert P.parity_zero_rate(_FlatMarket(), 5.0) == pytest.approx(RATE, abs=1e-12)


@pytest.mark.parametrize(
    "day, expected",
    [
        (date(2027, 10, 22), date(2027, 10, 22)),  # a Friday
        (date(2027, 10, 23), date(2027, 10, 25)),  # Saturday -> Monday
        (date(2027, 10, 24), date(2027, 10, 25)),  # Sunday -> Monday
        (date(2027, 3, 26), date(2027, 3, 30)),  # Good Friday, then the weekend and Easter Monday (3/29) are closed
        (date(2027, 3, 29), date(2027, 3, 30)),  # Easter Monday
        (date(2029, 3, 30), date(2029, 4, 3)),  # Good Friday 2029 and Easter Monday 4/2
        (date(2030, 5, 1), date(2030, 5, 2)),  # 1 May, a Wednesday
        (date(2027, 5, 1), date(2027, 5, 3)),  # 1 May on a Saturday
        (date(2028, 5, 1), date(2028, 5, 2)),  # 1 May on a Monday
        (date(2026, 12, 25), date(2026, 12, 28)),  # 25 December on a Friday, 26 on a Saturday
        (date(2028, 12, 31), date(2029, 1, 2)),  # Sunday, then 1 January (a Monday) is closed: the next year
        (date(2027, 12, 24), date(2027, 12, 24)),  # 24 December is a TARGET business day (the exchange may close early: not TARGET's rule)
    ],
)
def test_target_following_business_day(day, expected):
    assert P.target_following_business_day(day) == expected
    assert P.is_target_business_day(expected)


def test_target_business_day_agrees_with_the_data_layer_calendar_over_twenty_years():
    """One rule for the whole repo: the days the data layer drops (weekends and TARGET closing days) are exactly the non-business days here."""
    from autocall.data.build import drop_weekends_and_target_days

    idx = pd.date_range("2015-01-01", "2040-12-31")
    kept = set(drop_weekends_and_target_days(pd.Series(0.0, index=idx)).index)
    mine = {d for d in idx if P.is_target_business_day(d.date())}
    assert kept == mine


def test_add_target_business_days_skips_weekends_and_closing_days():
    assert P.add_target_business_days(date(2027, 10, 22), 0) == date(2027, 10, 22)
    assert P.add_target_business_days(date(2027, 10, 22), 1) == date(2027, 10, 25)  # Friday + 1 = Monday
    assert P.add_target_business_days(date(2027, 3, 25), 1) == date(2027, 3, 30)  # Thursday + 1: Good Friday, the weekend and Easter Monday are skipped
    assert P.add_target_business_days(date(2027, 3, 25), 2) == date(2027, 3, 31)
    with pytest.raises(ValueError):
        P.add_target_business_days(date(2027, 10, 22), -1)


def test_observation_schedule_of_the_reference_note():
    sch = P.observation_schedule(BASE_SPEC, date(2026, 10, 23), 6068.22)
    rows = sch["rows"]
    assert sch["strike_date"] == "2026-10-23" and sch["strike_weekday"] == "Friday" and len(rows) == BASE_SPEC.n_obs == 5
    assert [r["anniversary"] for r in rows] == ["2027-10-23", "2028-10-23", "2029-10-23", "2030-10-23", "2031-10-23"]
    assert [r["observation_date"] for r in rows] == ["2027-10-25", "2028-10-23", "2029-10-23", "2030-10-23", "2031-10-23"]  # 2027-10-23 is a Saturday
    assert [r["observation_weekday"] for r in rows] == ["Monday", "Monday", "Tuesday", "Wednesday", "Thursday"]
    assert [r["days_rolled_forward"] for r in rows] == [2, 0, 0, 0, 0]
    assert [r["k"] for r in rows] == [1, 2, 3, 4, 5] and [r["model_time_years"] for r in rows] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [r["is_maturity"] for r in rows] == [False] * 4 + [True]
    assert all(r["payment_date"] == r["observation_date"] for r in rows) and sch["payment_lag_business_days"] == 0 and "no payment lag" in sch["payment_lag_assumption"]
    assert rows[0]["act365_years_from_strike"] == pytest.approx(367 / 365)
    # the autocall trigger applies before maturity; the protection barrier only at maturity
    assert [r["autocall_trigger_pct"] for r in rows] == [1.0] * 4 + [None] and rows[-1]["autocall_trigger_level_points"] is None
    assert rows[0]["autocall_trigger_level_points"] == 6068.22 and rows[-1]["protection_barrier_level_points"] == 3640.93 and rows[0]["protection_barrier_level_points"] is None
    assert all(r["coupon_barrier_level_points"] == 4854.58 for r in rows)
    assert all(P.is_target_business_day(date.fromisoformat(r["observation_date"])) for r in rows)


def test_observation_schedule_step_down_levels_and_payment_lag():
    spec = BASE_SPEC.with_(trigger_step_down=0.05)
    sch = P.observation_schedule(spec, date(2026, 10, 23), 6000.0, payment_lag_business_days=2)
    trig = [r["autocall_trigger_pct"] for r in sch["rows"]]
    assert trig[:4] == pytest.approx([1.0, 0.95, 0.9, 0.85]) and trig[4] is None
    assert sch["rows"][0]["observation_date"] == "2027-10-25" and sch["rows"][0]["payment_date"] == "2027-10-27"  # Monday + 2 business days
    assert sch["payment_lag_business_days"] == 2 and "2 TARGET business days" in sch["payment_lag_assumption"]
    assert "payment_date is the observation date" not in sch["payment_lag_assumption"]  # the lag-0 wording does not survive a non-zero lag


def test_observation_schedule_quarterly_clips_month_ends_and_handles_leap_days():
    q = P.observation_schedule(BASE_SPEC.with_(obs_per_year=4, maturity_years=1), date(2026, 11, 30), 100.0)
    assert [r["anniversary"] for r in q["rows"]] == ["2027-02-28", "2027-05-30", "2027-08-30", "2027-11-30"]  # 30 Nov + 3 months: February has no 30th
    assert q["rows"][0]["observation_date"] == "2027-03-01" and q["rows"][0]["anniversary_weekday"] == "Sunday"  # Sunday -> Monday
    assert q["rows"][1]["observation_date"] == "2027-05-31" and q["rows"][1]["days_rolled_forward"] == 1  # 30 May 2027 is a Sunday
    leap = P.observation_schedule(BASE_SPEC.with_(maturity_years=4), date(2028, 2, 29), 100.0)
    assert [r["anniversary"] for r in leap["rows"]] == ["2029-02-28", "2030-02-28", "2031-02-28", "2032-02-29"]  # Feb 29 becomes Feb 28 in a common year and is kept in the next leap year
    with pytest.raises(ValueError):
        P.observation_schedule(BASE_SPEC.with_(obs_per_year=5), date(2026, 10, 23), 100.0)


def test_levels_in_index_points_are_the_percentages_times_the_strike_close():
    lv = P.levels_in_index_points(BASE_SPEC, 6068.22)
    assert lv["spot"]["points"] == 6068.22 and lv["trigger"]["points"] == 6068.22
    assert lv["coupon_barrier"] == {"pct": 0.8, "points": 4854.58, "exact": pytest.approx(4854.576)}  # 4854.576 prints as 4854.58
    assert lv["protection_barrier"]["points"] == 3640.93 and lv["protection_barrier"]["exact"] == pytest.approx(3640.932)
    assert lv["rounding"] == "nearest 0.01 index point" and lv["trigger_step_down_pct_per_observation"] == 0.0
    assert P.levels_in_index_points(BASE_SPEC.with_(coupon_barrier=0.7), 100.0, decimals=0)["coupon_barrier"]["points"] == 70.0


def test_run_pricing_carries_issuer_economics_levels_and_schedule(tiny_run):
    m = tiny_run.metrics
    ie = m["issuer_economics"]
    assert [r["spread_bp"] for r in ie["rows"]] == [r["spread_bp"] for r in m["funding_spread"]["rows"]]
    assert ie["checks"]["max_abs_coupon_difference_to_funding_spread_rows"] < 1e-12  # same paths, same coupons as the funding_spread rows
    assert ie["checks"]["risk_free_value_at_zero_spread_equals_target"] is True and ie["checks"]["credit_premium_rises_with_the_spread"] is True
    assert ie["rows"][0]["risk_free_value_at_coupon"] == {"value": m["target_price"], "stderr": 0.0}
    # no reference_rates passed: the ECB entries are null with the reason
    assert [c["available"] for c in ie["discount_curve_choice"]] == [True, False, False]
    assert ie["curve_spreads"]["parity_minus_estr_1y_bp"] is None
    assert m["levels_in_index_points"]["coupon_barrier"]["points"] == round(BASE_SPEC.coupon_barrier * m["spot"], 2)
    assert m["observation_schedule"]["strike_date"] == m["valuation_date"] and len(m["observation_schedule"]["rows"]) == BASE_SPEC.n_obs


def test_run_pricing_issuer_economics_with_reference_rates_on_the_calibrated_market():
    market = _tiny_market()
    rates = P.load_reference_rates(market.valuation_date)
    run = P.run_pricing(market, BASE_SPEC, TINY_MC, include_greeks=False, timestep_check_steps=None, sweep_sigmas=TINY_SWEEP, reference_rates=rates)
    ie = run.metrics["issuer_economics"]
    if not rates["aaa"]["available"]:
        pytest.skip("the processed ECB files hold no row for the valuation date")
    aaa = ie["discount_curve_choice"][1]
    assert aaa["available"] and aaa["minus_base_bp"]["stderr"] > 0.0
    # No market-dependent sign (this test runs in the refresh gate on every future valuation date): the curve spreads are the
    # parity zero rate minus the ECB zero rate of that date, and the coupon moves with the discount rates: when the ECB zero rate
    # is below (above) the parity one at every observation date, both legs are worth more (less) and the solved coupon is lower (higher).
    for tenor in P.CURVE_SPREAD_TENORS:
        expected = 1e4 * (P.parity_zero_rate(market, tenor) - P.curve_zero_rate(rates["aaa"], tenor))
        assert ie["curve_spreads"][f"parity_minus_aaa_{tenor:g}y_bp"] == pytest.approx(expected, abs=1e-9)
    gap = np.array([P.curve_zero_rate(rates["aaa"], float(t)) - P.parity_zero_rate(market, float(t)) for t in BASE_SPEC.obs_times()])
    if (gap < 0.0).all():
        assert aaa["minus_base_bp"]["value"] < 0.0
    elif (gap > 0.0).all():
        assert aaa["minus_base_bp"]["value"] > 0.0


def test_run_pricing_says_the_coupon_barrier_is_a_design_choice():
    script = (ROOT / "scripts" / "run_pricing.py").read_text()
    assert "The 80% coupon barrier is a design choice" in script


def test_saved_pricing_file_holds_the_issuer_economics_blocks():
    path = METRICS / "pricing.json"
    if not path.exists():
        pytest.skip("results/metrics/pricing.json not generated (run scripts/run_pricing.py)")
    m = json.loads(path.read_text())
    if "issuer_economics" not in m:
        pytest.skip("pricing.json predates issuer_economics (run scripts/run_pricing.py)")
    assert m["assumptions"][1].startswith("Reference note: BASE_SPEC.") and "design choice" in m["assumptions"][1]
    ie = m["issuer_economics"]
    assert [r["spread_bp"] for r in ie["rows"]] == [r["spread_bp"] for r in m["funding_spread"]["rows"]]
    assert ie["rows"][0]["risk_free_value_at_coupon"] == {"value": m["target_price"], "stderr": 0.0}
    for r in ie["rows"]:
        assert r["investor_credit_premium"]["value"] == pytest.approx(r["risk_free_value_at_coupon"]["value"] - m["target_price"], abs=1e-12)
        assert r["coupon_solved"]["value"] == pytest.approx(next(f for f in m["funding_spread"]["rows"] if f["spread_bp"] == r["spread_bp"])["coupon_solved"]["value"], abs=1e-12)
        assert r["risk_free_value_at_coupon"]["stderr"] >= 0.0
    for c in ie["discount_curve_choice"]:  # every difference carries a paired standard error, or the entry is null with its reason
        if c["available"]:
            assert c["minus_base_bp"]["stderr"] >= 0.0 and c["coupon_solved"]["stderr"] > 0.0 or c["curve"] == "parity"
        else:
            assert c["coupon_solved"] is None and c["minus_base_bp"] is None and c["reason"]
    cs = ie["curve_spreads"]
    for key in ("parity_minus_estr_1y_bp", "parity_minus_aaa_1y_bp", "parity_minus_aaa_5y_bp"):
        assert cs[key] is not None or cs["unavailable_reasons"][key]
    sch = m["observation_schedule"]
    again = P.observation_schedule(BASE_SPEC, date.fromisoformat(m["valuation_date"]), m["spot"], sch["payment_lag_business_days"])
    assert sch == again
    assert m["levels_in_index_points"] == P.levels_in_index_points(BASE_SPEC, m["spot"])
    assert all(P.is_target_business_day(date.fromisoformat(r["observation_date"])) for r in sch["rows"])

