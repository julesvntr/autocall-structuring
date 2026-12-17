import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
from conftest import assert_json_close
from scipy.special import ndtr

from autocall.analysis import validation as V
from autocall.analysis.config import BASE_SPEC, REFERENCE_MC, TARGET_PRICE
from autocall.market.implied import black76_price, black76_vega
from autocall.market.ssvi import SVIThetaParams, SVIThetaSurface
from autocall.mc import simulate_black_scholes
from autocall.product import AutocallSpec, mc_estimate, path_values
from autocall.results import METRICS


def _svi_theta() -> SVIThetaSurface:
    """Synthetic skewed surface."""
    times = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    theta = 0.18**2 * times * (1 + 0.02 * np.arange(5))
    return SVIThetaSurface(SVIThetaParams(times, theta, 1.6, 0.58, 4.0, 0.55, -0.01, -0.25, -0.19, 0.03))


def test_surface_vol_skew_matches_finite_difference_of_the_implied_vol():
    s = _svi_theta()
    k, T = np.linspace(-0.6, 0.3, 7), 1.5
    sigma, dsig_dk = V.surface_vol_skew(s, k, T)
    h = 1e-6
    fd = (s.implied_vol(k + h, T) - s.implied_vol(k - h, T)) / (2 * h)
    np.testing.assert_allclose(sigma, s.implied_vol(k, T), rtol=1e-12)
    np.testing.assert_allclose(dsig_dk, fd, rtol=1e-6, atol=1e-10)
    assert np.all(dsig_dk < 0)


@pytest.mark.parametrize("T", [0.5, 1.0, 3.0])
def test_skew_digital_is_the_strike_derivative_of_the_black_price_on_an_svi_slice(T):
    s = _svi_theta()
    F, df = 1.02, 0.95

    def price(K, is_call):
        return black76_price(F, K, T, s.implied_vol(np.log(K / F), T), df, is_call)

    h = 1e-5
    for K in (0.6, 0.8, 1.0, 1.2):
        sigma, dsig_dk = V.surface_vol_skew(s, np.log(K / F), T)
        dsig_dK = dsig_dk / K
        fd_call = -(price(K + h, True) - price(K - h, True)) / (2 * h)
        fd_put = (price(K + h, False) - price(K - h, False)) / (2 * h)
        dcall = float(V.skew_digital(F, K, T, sigma, dsig_dK, df, True))
        dput = float(V.skew_digital(F, K, T, sigma, dsig_dK, df, False))
        assert dcall == pytest.approx(float(fd_call), rel=1e-6, abs=1e-9)
        assert dput == pytest.approx(float(fd_put), rel=1e-6, abs=1e-9)
        assert dcall + dput == pytest.approx(df, rel=1e-12)
    # The correction is material: with a negative skew the 80% digital call is worth more than DF N(d2).
    from autocall.mc import black_digital_call

    K = 0.8
    sigma, dsig_dk = V.surface_vol_skew(s, np.log(K / F), T)
    assert float(V.skew_digital(F, K, T, sigma, dsig_dk / K, df, True)) > float(black_digital_call(F, K, T, sigma, df)) + 1e-3


def test_skew_digital_without_skew_is_the_black_digital():
    from autocall.mc import black_digital_call, black_digital_put

    F, K, T, sigma, df = np.array([0.98, 1.05]), 0.9, 2.0, 0.21, 0.93
    np.testing.assert_allclose(V.skew_digital(F, K, T, sigma, 0.0, df, True), black_digital_call(F, K, T, sigma, df), rtol=1e-14)
    np.testing.assert_allclose(V.skew_digital(F, K, T, sigma, 0.0, df, False), black_digital_put(F, K, T, sigma, df), rtol=1e-14)
    # |d N(d2)/dsigma| against a finite difference
    h = 1e-6
    fd = np.abs(black_digital_call(F, K, T, sigma + h, df) - black_digital_call(F, K, T, sigma - h, df)) / (2 * h)
    np.testing.assert_allclose(V.digital_vol_sensitivity(F, K, T, sigma, df), fd, rtol=1e-6)


HAND_PATHS = np.array(
    [
        [1.10, 1.20, 1.30, 1.40, 1.50],  # every coupon, full redemption
        [0.90, 0.70, 0.85, 0.79, 0.61],  # coupons at 1 and 3; above the protection barrier at maturity
        [0.50, 0.50, 0.50, 0.50, 0.55],  # no coupon, capital loss 45%
        [0.81, 0.79, 0.80, 0.60, 0.59],  # barrier equality cases: 0.80 pays, 0.60 does not lose, 0.59 loses
        [1.00, 0.30, 0.95, 1.20, 0.40],  # recovers then loses 60%
        [0.79, 0.79, 0.79, 0.79, 0.60],  # no coupon, no loss (perf = barrier)
    ]
)


@pytest.mark.parametrize("obs_per_year", [1, 2])
def test_static_legs_sum_to_the_path_values_on_hand_made_paths(obs_per_year):
    spec = AutocallSpec(maturity_years=5, obs_per_year=obs_per_year, autocall_trigger=np.inf, memory=False, coupon_rate=0.0675)
    perf = HAND_PATHS if obs_per_year == 1 else np.hstack([HAND_PATHS, HAND_PATHS[:, ::-1]])
    df = 0.97 ** spec.obs_times()
    legs = V.static_leg_paths(perf, spec, df)
    assert set(legs) == {"zero_coupon", "coupons", "put", "digital_put"}
    total = sum(legs.values())
    np.testing.assert_allclose(total, path_values(perf, spec, df), rtol=0, atol=1e-14)
    assert np.all(legs["zero_coupon"] == df[-1])
    assert np.all(legs["put"] <= 0) and np.all(legs["digital_put"] <= 0) and np.all(legs["coupons"] >= 0)


def test_static_legs_hand_values():
    spec = AutocallSpec(autocall_trigger=np.inf, memory=False, coupon_rate=0.0675)
    df = 0.97 ** spec.obs_times()
    legs = V.static_leg_paths(HAND_PATHS, spec, df)
    c = 0.0675
    assert legs["coupons"][0] == pytest.approx(c * df.sum())
    assert legs["coupons"][1] == pytest.approx(c * (df[0] + df[2]))
    assert legs["coupons"][2] == 0.0 and legs["coupons"][5] == 0.0
    assert legs["coupons"][3] == pytest.approx(c * (df[0] + df[2]))  # 0.80 >= barrier pays
    assert legs["put"][2] == pytest.approx(-df[-1] * (0.6 - 0.55)) and legs["digital_put"][2] == pytest.approx(-df[-1] * 0.4)
    assert legs["put"][3] == pytest.approx(-df[-1] * 0.01) and legs["digital_put"][3] == pytest.approx(-df[-1] * 0.4)
    assert legs["put"][5] == 0.0 and legs["digital_put"][5] == 0.0  # perf = barrier: no loss
    assert legs["put"][0] == 0.0 and legs["digital_put"][1] == 0.0


def test_static_legs_reject_autocallable_or_memory_specs():
    df = 0.97 ** np.arange(1, 6)
    with pytest.raises(ValueError):
        V.static_leg_paths(HAND_PATHS, AutocallSpec(memory=False), df)
    with pytest.raises(ValueError):
        V.static_leg_paths(HAND_PATHS, AutocallSpec(autocall_trigger=np.inf, memory=True), df)
    with pytest.raises(ValueError):
        V.static_leg_paths(HAND_PATHS[:, :4], AutocallSpec(autocall_trigger=np.inf, memory=False), df)


def test_static_replication_mc_matches_closed_forms_under_flat_black_scholes():
    class Market:  # the three attributes the analytic legs need
        spot = 6068.22
        fwd = staticmethod(lambda T: 6068.22 * np.exp(0.005 * np.asarray(T, dtype=float)))
        df = staticmethod(lambda T: np.exp(-0.025 * np.asarray(T, dtype=float)))

    spec = AutocallSpec(autocall_trigger=np.inf, memory=False, coupon_rate=0.0675)
    t = spec.obs_times()
    df = Market.df(t)
    sigma = 0.2
    analytic = V.static_replication_analytic(Market, spec, df, "flat_bs", sigma)
    assert analytic["total"] == pytest.approx(sum(analytic[k] for k in ("zero_coupon", "coupons", "put", "digital_put")))
    perf = simulate_black_scholes(sigma, Market.fwd, Market.spot, t, 400_000, seed=5)
    mc = V.static_replication_mc(perf, spec, df)
    for name in ("zero_coupon", "coupons", "put", "digital_put", "total"):
        assert abs(mc[name] - analytic[name]) <= 4 * mc[name + "_stderr"] + 1e-15, name
    m, s = mc_estimate(path_values(perf, spec, df), True)
    assert mc["total"] == pytest.approx(m, rel=1e-12) and mc["total_stderr"] == pytest.approx(s, rel=1e-12)
    with pytest.raises(ValueError):
        V.static_replication_analytic(Market, spec, df, "flat_bs")  # flat_sigma required


class _FlatSurface:
    """Flat implied vol: w = sigma^2 T, no skew."""

    def __init__(self, sigma: float):
        self.sigma = sigma

    def implied_vol(self, k, T):
        return np.full(np.shape(np.asarray(k, dtype=float)), self.sigma)

    def derivatives(self, k, T):
        k = np.asarray(k, dtype=float)
        return np.full(k.shape, self.sigma**2 * T), np.zeros(k.shape), np.zeros(k.shape), np.full(k.shape, self.sigma**2)


class _FlatMarket:
    spot = 6068.22
    surface = _FlatSurface(0.2)

    @staticmethod
    def fwd(T):
        return 6068.22 * np.exp(0.01 * np.asarray(T, dtype=float))

    @staticmethod
    def df(T):
        return np.exp(-0.025 * np.asarray(T, dtype=float))


def test_vanilla_rows_pass_on_exact_black_scholes_paths():
    """End to end on a flat surface: exact sampler, so every row must pass and the digitals have no skew term."""
    mkt = _FlatMarket()
    T = 2.0
    perf = simulate_black_scholes(mkt.surface.sigma, mkt.fwd, mkt.spot, np.array([1.0, T]), 400_000, seed=11)
    rows = V.vanilla_rows(perf[:, 1], mkt, T)
    kinds = [r["kind"] for r in rows]
    assert kinds[0] == "forward" and kinds.count("call") == len(V.MONEYNESS) == kinds.count("put") and kinds[-2:] == ["digital_call", "digital_put"]
    F, df = float(mkt.fwd(T)) / mkt.spot, float(mkt.df(T))
    for r in rows:
        assert r["mc_stderr"] > 0 and r["stderr_bp"] == pytest.approx(1e4 * r["mc_stderr"]) and r["z"] == pytest.approx(r["error_bp"] / r["stderr_bp"])
        assert abs(r["z"]) < 4.0, r
        assert r["passed"], r
        if r["kind"] in ("call", "put"):
            assert r["iv_surface"] == pytest.approx(0.2)
            assert r["otm"] == ((r["kind"] == "call") == (r["strike"] >= F))
            if r["otm"]:
                assert abs(r["iv_error_vp"]) < 3.5 * r["iv_mc_stderr_vp"] + 1e-9
            assert r["tolerance_bp"] == pytest.approx(1e4 * 0.001 * black76_vega(F, r["strike"], T, 0.2, df))
    dc = next(r for r in rows if r["kind"] == "digital_call")
    assert dc["reference"] == pytest.approx(dc["reference_naive"]) and dc["strike"] == V.DIGITAL_CALL_STRIKE
    assert dc["tolerance_bp"] == pytest.approx(1e4 * 0.001 * float(V.digital_vol_sensitivity(F, 0.8, T, 0.2, df)))
    # put-call parity of the Monte Carlo rows at every strike (same paths): C - P = DF (F_mc - K)
    fwd_mc = rows[0]["mc"]
    for m in V.MONEYNESS:
        c = next(r for r in rows if r["kind"] == "call" and r["moneyness"] == m)
        p = next(r for r in rows if r["kind"] == "put" and r["moneyness"] == m)
        assert c["mc"] - p["mc"] == pytest.approx(df * (fwd_mc - c["strike"]), abs=1e-12)
    s = V.summarize_rows(rows)
    assert s["passed"] and s["n_failed_inside_2sd"] == 0 and s["n_rows"] == len(rows)
    assert s["n_inside_2sd"] == sum(r["inside_2sd"] for r in rows)
    # the band is |ln(K/F)| <= 2 sigma sqrt(T) = 0.566 at 2y: 60% (k = -0.53) is inside, the digital put at 60% of spot too
    assert all(r["inside_2sd"] for r in rows)


def _chain(T=1.0):
    from datetime import date

    from autocall.market.eurex import OptionChain

    strikes = np.array([3000.0, 4000.0, 5000.0, 5500.0, 6000.0, 6500.0, 7000.0, 8000.0])
    call = np.array([np.nan, np.nan, 1200.0, 800.0, 420.0, 170.0, 50.0, 5.0])
    put = np.array([2.0, 30.0, 120.0, 230.0, 400.0, np.nan, np.nan, np.nan])
    oi = np.arange(1.0, 9.0)
    return OptionChain(expiry=date(2027, 10, 15), T=T, strikes=strikes, call=call, put=put, call_oi=oi, put_oi=10 * oi)


def test_eurex_targets_pick_the_nearest_listed_strike_on_the_quoted_otm_side():
    F = 6100.0
    tg = V.eurex_targets(_chain(), F, moneyness=(0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2))
    picked = {t["target_moneyness"]: t for t in tg}
    # 0.6 F = 3660 -> 4000 (put quoted); 0.7 F = 4270 -> 4000 again: duplicate dropped
    assert [t["strike"] for t in tg] == [4000.0, 5000.0, 5500.0, 6000.0, 6500.0, 7000.0]
    assert 0.7 not in picked
    assert all(t["is_call"] == (t["strike"] >= F) for t in tg)
    assert picked[0.6]["settle"] == 30.0 and picked[0.6]["open_interest"] == 20.0  # put side, put OI
    assert picked[1.1]["settle"] == 170.0 and picked[1.1]["open_interest"] == 6.0  # call side, call OI
    assert picked[1.0]["strike"] == 6000.0 and not picked[1.0]["is_call"]  # 6000 < F: put side
    assert picked[1.0]["moneyness"] == pytest.approx(6000.0 / F)


def test_eurex_rows_separate_simulation_error_from_calibration_error():
    """Settlements made from the surface vol + 0.3 vol point: the MC matches the surface, not the settlement."""
    from types import SimpleNamespace

    mkt = _FlatMarket()
    T = 1.0
    F, df = float(mkt.fwd(T)), float(mkt.df(T))
    chain = _chain(T)
    shift = 0.003
    call = black76_price(F, chain.strikes, T, mkt.surface.sigma + shift, df, True)
    put = black76_price(F, chain.strikes, T, mkt.surface.sigma + shift, df, False)
    chain = chain.__class__(chain.expiry, T, chain.strikes, np.where(np.isfinite(chain.call), call, np.nan), np.where(np.isfinite(chain.put), put, np.nan), chain.call_oi, chain.put_oi)
    mkt.quotes = SimpleNamespace(T=np.full(3, T), K=np.array([5000.0, 6000.0, 7000.0]))
    perf = simulate_black_scholes(mkt.surface.sigma, mkt.fwd, mkt.spot, np.array([T]), 400_000, seed=12)
    rows = V.eurex_rows(perf[:, 0], mkt, chain, V.eurex_targets(chain, F))
    assert len(rows) == 6
    for r in rows:
        assert r["iv_surface"] == pytest.approx(0.2) and r["iv_eurex"] == pytest.approx(0.2 + shift, abs=1e-6)
        assert r["fit_residual_vp"] == pytest.approx(-100 * shift, abs=1e-4)
        assert r["iv_error_vp"] == pytest.approx(r["mc_vs_surface_vp"] + r["fit_residual_vp"], abs=1e-9)
        assert r["tolerance_vp"] == pytest.approx(max(3 * r["iv_mc_stderr_vp"], 0.1))
        assert r["used_in_fit"] == (r["strike"] in (5000.0, 6000.0, 7000.0))
        assert r["passed"] == r["passed_vs_settlement"]
        if r["inside_2sd"]:
            assert r["passed_vs_surface"], r
            assert not r["passed_vs_settlement"], r  # 0.3 vol point off, resolved by 400k paths
    s = V.summarize_eurex_rows(rows)
    assert s["passed_vs_surface"] and not s["passed_vs_settlement"] and s["passed"] == s["passed_vs_settlement"]
    assert s["n_failed_vs_settlement_inside_2sd"] == s["n_inside_2sd"] > 0 and s["n_failed_vs_surface_inside_2sd"] == 0
    assert s["max_abs_fit_residual_vp_inside_2sd"] == pytest.approx(100 * shift, abs=1e-4)
    assert s["rmse_mc_vs_surface_vp_inside_2sd"] < 0.1


def test_within_tolerance():
    assert V.within_tolerance(0.0, 0.0)
    assert V.within_tolerance(2.9, 1.0) and not V.within_tolerance(3.1, 1.0)
    assert V.within_tolerance(-2.9, 1.0) and not V.within_tolerance(-3.1, 1.0)
    assert V.within_tolerance(0.09, 0.01, abs_tol=0.1) and not V.within_tolerance(0.11, 0.01, abs_tol=0.1)
    assert V.within_tolerance(5.0, 1.0, n_se=6.0)
    assert not V.within_tolerance(np.nan, 1.0) and not V.within_tolerance(np.inf, 1.0, abs_tol=1e300)


def test_recommended_steps_requires_agreement_from_the_grid_upwards():
    se = 1e-4
    rows = [
        {"steps_per_year": 12, "coupon": 0.0690, "coupon_stderr": se},
        {"steps_per_year": 26, "coupon": 0.0677, "coupon_stderr": se},  # agrees by chance
        {"steps_per_year": 52, "coupon": 0.0683, "coupon_stderr": se},  # does not
        {"steps_per_year": 104, "coupon": 0.06775, "coupon_stderr": se},
        {"steps_per_year": 252, "coupon": 0.0677, "coupon_stderr": se},
    ]
    rec, annotated = V.recommended_steps(rows, reference_steps=252)
    assert rec == 104
    by = {r["steps_per_year"]: r for r in annotated}
    assert by[26]["agrees_with_reference"] and not by[52]["agrees_with_reference"]
    assert by[252]["coupon_minus_reference"] == 0.0 and by[252]["threshold"] == pytest.approx(max(1e-4, 2 * np.hypot(se, se)))
    # with a tiny standard error the 1 bp floor is the threshold
    rows2 = [{"steps_per_year": s, "coupon": 0.0677 + d, "coupon_stderr": 1e-6} for s, d in ((12, 0.00009), (52, -0.00005), (252, 0.0))]
    rec2, ann2 = V.recommended_steps(rows2, reference_steps=252)
    assert rec2 == 12 and all(r["threshold"] == 1e-4 for r in ann2)
    rows3 = [{"steps_per_year": s, "coupon": 0.0677 + d, "coupon_stderr": 1e-6} for s, d in ((12, 0.001), (52, 0.001), (252, 0.0))]
    assert V.recommended_steps(rows3, reference_steps=252)[0] == 252


def test_extrapolate_dt_zero_recovers_a_linear_weak_error():
    steps = np.array([52, 252, 1008])
    a, b = -0.0010, 0.30  # error = a + b dt
    exact = a + b / steps
    fit = V.extrapolate_dt_zero(exact, np.full(3, 1e-4), steps)
    assert fit["limit"] == pytest.approx(a, abs=1e-12) and fit["slope_per_unit_dt"] == pytest.approx(b, abs=1e-9)
    assert fit["chi2"] == pytest.approx(0.0, abs=1e-12) and fit["dof"] == 1
    np.testing.assert_allclose(fit["bias_at_grid"], b / steps, rtol=1e-9)
    # weights: a very precise point pins the fit; standard errors follow the weights
    se = np.array([1e-4, 1e-4, 1e-8])
    fit = V.extrapolate_dt_zero(exact + np.array([5e-5, -5e-5, 0.0]), se, steps)
    assert abs(fit["limit"] - a) < 3 * fit["limit_stderr"]
    assert fit["limit_stderr"] < 2e-4 and fit["dof"] == 1
    # two grids: exact linear extrapolation
    fit2 = V.extrapolate_dt_zero(exact[:2], [1e-4, 1e-4], steps[:2])
    assert fit2["limit"] == pytest.approx(a, abs=1e-12) and fit2["dof"] == 0
    assert fit2["limit_stderr"] == pytest.approx(np.hypot(252 * 1e-4, 52 * 1e-4) / 200)
    with pytest.raises(ValueError):
        V.extrapolate_dt_zero([1.0, 2.0], [1.0, 1.0], [52, 52])


def test_dispersion_ratio_and_paths_for_stderr():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0677, 2e-4, 400)
    d = V.dispersion_ratio(x, np.full(400, 2e-4))
    assert d["ratio_empirical_over_reported"] == pytest.approx(1.0, abs=0.15)
    assert d["ratio_stderr"] == pytest.approx(d["ratio_empirical_over_reported"] / np.sqrt(2 * 399))
    assert V.paths_for_stderr(400_000, 2e-4, 1e-4) == 1_600_000
    with pytest.raises(ValueError):
        V.dispersion_ratio([1.0], [1.0])


def test_leg_statistics_reproduce_the_delta_method_coupon_stderr():
    from autocall.mc import price_note

    spec = AutocallSpec()
    t = spec.obs_times()
    fwd = lambda T: 6068.22 * np.exp(0.005 * np.asarray(T, dtype=float))
    df = np.exp(-0.025 * t)
    perf = simulate_black_scholes(0.2, fwd, 6068.22, t, 50_000, seed=3)
    res = price_note(perf, spec, df, antithetic=True, target_price=0.98)
    legs = V.leg_statistics(perf, spec, df, 0.98, antithetic=True)
    assert legs["coupon"] == pytest.approx(res["coupon"], rel=1e-12)
    assert legs["coupon_stderr_delta_method"] == pytest.approx(res["coupon_stderr"], rel=1e-9)
    assert -1.0 < legs["correlation_redemption_annuity"] < 1.0
    assert legs["n_pairs"] == 25_000


def test_validation_metrics_keys_and_standard_errors():
    path = METRICS / "validation.json"
    if not path.exists():
        pytest.skip("results/metrics/validation.json not written yet: run scripts/run_validation.py")
    d = json.loads(path.read_text())
    assert set(V.REQUIRED_METRIC_KEYS) <= set(d)
    assert d["generated_by"] == "scripts/run_validation.py"
    assert isinstance(d["assumptions"], list) and all(isinstance(a, str) for a in d["assumptions"]) and d["assumptions"]
    assert isinstance(d["checks"], dict) and all(isinstance(v, bool) for v in d["checks"].values())
    assert d["all_passed"] == all(d["checks"].values())
    assert d["recommended_steps_per_year"] is None or isinstance(d["recommended_steps_per_year"], int)
    for section in ("vanilla_repricing", "vanilla_repricing_252", "vanilla_repricing_1008"):
        sec = d[section]
        for key in ("model", "n_paths", "steps_per_year", "seed", "rows", "passed"):
            assert key in sec, (section, key)
        for row in sec["rows"]:
            assert {"mc", "mc_stderr", "reference", "error_bp", "stderr_bp", "z", "passed", "inside_2sd"} <= set(row)
            assert row["mc_stderr"] > 0 and row["stderr_bp"] == pytest.approx(1e4 * row["mc_stderr"])
    ext = d["discretisation_extrapolation"]
    assert all({"limit_error_bp", "limit_stderr_bp", "steps_per_year", "passed", "inside_2sd"} <= set(r) for r in ext["rows"])
    assert all(len(r["steps_per_year"]) >= 2 for r in ext["rows"])
    for section in ("eurex_repricing", "eurex_repricing_252"):
        sec = d[section]
        assert {"steps_per_year", "n_paths", "seed", "passed", "passed_vs_settlement", "passed_vs_surface", "n_failed_vs_settlement_inside_2sd", "n_failed_vs_surface_inside_2sd"} <= set(sec)
        assert sec["passed"] == sec["passed_vs_settlement"]
        for row in sec["rows"]:
            assert {"expiry", "strike", "mc", "mc_stderr", "settle", "iv_mc", "iv_eurex", "iv_surface", "iv_error_vp", "mc_vs_surface_vp", "fit_residual_vp", "tolerance_vp", "passed", "passed_vs_settlement", "passed_vs_surface"} <= set(row)
            assert row["iv_error_vp"] == pytest.approx(row["mc_vs_surface_vp"] + row["fit_residual_vp"], abs=1e-9)
    assert d["eurex_repricing"]["steps_per_year"] == 52 and d["eurex_repricing_252"]["steps_per_year"] == 252
    assert d["recommended_steps_per_year_fitted_bias_below_1bp"] is None or isinstance(d["recommended_steps_per_year_fitted_bias_below_1bp"], int)
    for model in ("local_vol", "flat_bs"):
        sec = d["static_replication"][model]
        assert {"analytic", "runs", "legs", "memory", "passed"} <= set(sec)
        assert all({"price", "stderr", "difference", "z", "passed"} <= set(r) for r in sec["runs"])
        assert sec["memory"]["memory_value_stderr"] > 0
    conv = d["mc_convergence"]
    assert [r["n_paths"] for r in conv["rows"]] == sorted(r["n_paths"] for r in conv["rows"])
    assert all(r["coupon_stderr"] > 0 for r in conv["rows"])
    assert "ratio_empirical_over_reported" in conv["seeds_at_reference_n_paths"]["coupon"]
    ts = d["timestep_convergence"]
    assert all({"steps_per_year", "coupon", "coupon_stderr", "agrees_with_reference", "threshold"} <= set(r) for r in ts["rows"])
    assert ts["recommended_steps_per_year"] == d["recommended_steps_per_year"]
    assert d["antithetic"]["variance_ratio_paired_over_independent_run"] > 0


def _load_script(name: str):
    """Import scripts/<name>.py as a module (its main() is not run)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _timestep_block(rec, rec_fit) -> dict:
    steps = [12, 26, 52, 104, 252]
    return {
        "recommended_steps_per_year": rec, "reference_steps_per_year": 252, "n_paths": 1_600_000,
        "rows": [{"steps_per_year": s, "threshold": 3.2e-4} for s in steps],
        "dt_extrapolation": {
            "coupon": {"steps_per_year": steps, "bias_at_grid": [0.01 / s for s in steps], "bias_at_grid_stderr": [0.002 / s for s in steps]},
            "smallest_steps_with_fitted_coupon_bias_below_1bp": rec_fit,
            "coupon_bias_bp_at_reference_steps": 0.4, "coupon_bias_bp_at_reference_steps_stderr": 0.07,
            "price_bias_bp_at_reference_steps": -0.6, "price_bias_bp_at_reference_steps_stderr": 0.1,
        },
    }


def test_recommended_steps_note_keeps_reference_mc_and_warns_only_when_it_fails():
    rv = _load_script("run_validation")
    ref_mc = REFERENCE_MC["steps_per_year"]
    note = rv.recommended_steps_note(_timestep_block(12, 12))  # 12 <= any reference grid: no warning
    assert "the project's time-step criterion" in note and "recommended_steps_per_year_fitted_bias_below_1bp" in note
    assert f"config.REFERENCE_MC's {ref_mc} steps/y as its time grid" in note and "WARNING" not in note
    assert "about 3 bp, not 1 bp" in note
    failed = rv.recommended_steps_note(_timestep_block(None, None))
    assert failed.count("WARNING") == 2 and "is null" in failed


def test_validation_metrics_labels_follow_the_grids_run():
    """A check named after a step count tests a run on that grid; REFERENCE_MC is named only with its own grid."""
    path = METRICS / "validation.json"
    if not path.exists():
        pytest.skip("results/metrics/validation.json not written yet: run scripts/run_validation.py")
    d = json.loads(path.read_text())
    ref_mc = d["reference_mc"]["steps_per_year"]
    assert ref_mc == REFERENCE_MC["steps_per_year"]
    checks = d["checks"]
    assert {"timestep_fitted_coupon_bias_at_reference_mc_below_1bp", "static_replication_local_vol_reference_mc_steps"} <= set(checks)
    assert checks["static_replication_local_vol_reference_mc_steps"] == d["static_replication"]["local_vol"]["passed"]
    # every listed check can fail: the time-step criterion is a check only when its comparison grid is finer than
    # REFERENCE_MC's, and the 252-step static check only when it is not the REFERENCE_MC one on the same runs
    ts = d["timestep_convergence"]
    testable = ref_mc < ts["reference_steps_per_year"]
    assert ts["reference_mc_tested_by_criterion"] is testable
    assert ("timestep_reference_mc_adequate_by_criterion" in checks) is testable
    assert (ts["passed"] is None) is (not testable) and (ts["reference_mc_steps_agree"] is None) is (not testable)
    if testable:
        assert checks["timestep_reference_mc_adequate_by_criterion"] == ts["passed"]
    else:
        assert "cannot fail" in ts["reference_mc_criterion_note"] and any("cannot fail for REFERENCE_MC" in a for a in d["assumptions"])
    runs = d["static_replication"]["local_vol"]["runs"]
    assert len({json.dumps(r["mc"], sort_keys=True) for r in runs}) == len(runs)
    assert ("static_replication_local_vol_252_steps" in checks) is (ref_mc != 252)
    families = {
        "vanilla_repricing": {d[s]["steps_per_year"] for s in ("vanilla_repricing", "vanilla_repricing_252", "vanilla_repricing_1008")},
        "eurex_vs_": {d[s]["steps_per_year"] for s in ("eurex_repricing", "eurex_repricing_252")},
        "static_replication_local_vol": {r["mc"]["steps_per_year"] for r in d["static_replication"]["local_vol"]["runs"]},
    }
    for key in checks:
        m = re.search(r"_(\d+)_steps", key)
        if m:
            family = next(f for f in families if key.startswith(f))
            assert int(m.group(1)) in families[family], key
    text = " ".join(d["assumptions"]) + " " + d["recommended_steps_per_year_note"]
    assert all(int(s) == ref_mc for s in re.findall(r"(\d+) steps/y \(REFERENCE_MC\)", text))
    assert f"config.REFERENCE_MC uses {ref_mc}" in text and f"config.REFERENCE_MC's {ref_mc} steps/y" in d["recommended_steps_per_year_note"]


def _write_eurex_folder(archive: Path, folder: str, expiry: str) -> None:
    """Synthetic Eurex archive folder (overview.json and one expiry)."""
    d = archive / folder
    d.mkdir(parents=True)
    (d / "overview.json").write_text(json.dumps({"header": {"underlyingClosingPrice": 5000.0}}))
    rows_c = [{"strike": 5000.0, "dSettle": 400.0}, {"strike": 5500.0, "dSettle": 200.0}]
    rows_p = [{"strike": 4500.0, "dSettle": 250.0}, {"strike": 5000.0, "dSettle": 380.0}]
    (d / f"oesx_{expiry}.json").write_text(json.dumps({"dataRowsCall": rows_c, "dataRowsPut": rows_p}))


def test_eurex_for_market_reads_the_snapshot_date_not_the_newest_archive(tmp_path):
    from datetime import date
    from types import SimpleNamespace

    rv = _load_script("run_validation")
    _write_eurex_folder(tmp_path, "20261023", "20271217")
    _write_eurex_folder(tmp_path, "20261030", "20281215")  # newer archive: must not be used for a 2026-10-23 snapshot
    data = rv.eurex_for_market(SimpleNamespace(valuation_date=date(2026, 10, 23)), archive=tmp_path)
    assert data.valuation_date == date(2026, 10, 23) and [c.expiry for c in data.chains] == [date(2027, 12, 17)]


def test_eurex_for_market_names_the_fetch_command_when_the_raw_archive_is_absent(tmp_path):
    from datetime import date
    from types import SimpleNamespace

    rv = _load_script("run_validation")
    _write_eurex_folder(tmp_path, "20261022", "20271217")  # another date is archived, the snapshot's is not
    with pytest.raises(FileNotFoundError) as err:
        rv.eurex_for_market(SimpleNamespace(valuation_date=date(2026, 10, 23)), archive=tmp_path)
    msg = str(err.value)
    assert "2026-10-23" in msg and "scripts/fetch_data.py fetch --source eurex --as-of 20261023" in msg
    assert "21 business days" in msg and "archived Eurex dates: 2026-10-22" in msg and "No metrics were written" in msg


def test_main_stops_before_any_simulation_without_the_raw_eurex_archive(tmp_path, monkeypatch):
    """Bare checkout: run_validation exits with the fetch command, runs no check and writes no metrics."""
    from datetime import date
    from types import SimpleNamespace

    rv = _load_script("run_validation")
    original = rv.eurex_for_market
    monkeypatch.setattr(rv, "load_market", lambda: SimpleNamespace(valuation_date=date(2026, 10, 23)))
    monkeypatch.setattr(rv, "eurex_for_market", lambda market: original(market, archive=tmp_path))

    def forbidden(*args, **kwargs):
        raise AssertionError("must not run without the Eurex archive")

    for name in ("check_vanillas", "check_eurex", "check_static", "check_mc_convergence", "check_timestep", "check_antithetic", "save_metrics"):
        monkeypatch.setattr(rv, name, forbidden)
    with pytest.raises(SystemExit) as err:
        rv.main()
    assert str(err.value).startswith("error: run_validation needs the raw Eurex OESX settlements") and "--as-of 20261023" in str(err.value)


def test_reference_grid_outside_the_timestep_sweep_is_an_explicit_error(monkeypatch):
    rv = _load_script("run_validation")
    rv.check_reference_grid_in_timesteps()  # the shipped configuration passes
    assert REFERENCE_MC["steps_per_year"] in rv.TIMESTEPS
    monkeypatch.setattr(rv, "TIMESTEPS", tuple(s for s in rv.TIMESTEPS if s != REFERENCE_MC["steps_per_year"]))
    with pytest.raises(ValueError, match=r"is not one of run_validation\.TIMESTEPS"):
        rv.check_reference_grid_in_timesteps()
    with pytest.raises(ValueError, match="add it to TIMESTEPS"):
        rv.check_timestep(market=None)  # raises before any simulation


FAKE_VD, FAKE_SPOT, FAKE_ATM_VOL_5Y = "2026-10-23", 6068.22, 0.1775  # synthetic market fingerprint
FIT_STEPS = [12, 26, 52, 104, 252]


def _fake_pricing(head: int = 252, chk: int = 52, seed: int = 1, extra_seeds: tuple[int, ...] = (7, 123), **over) -> dict:
    """Synthetic pricing.json with the keys pricing_check_comparison reads.

    Coupons are 6.70% + 1% dt, so the exact slope per unit of dt is 0.01 and the check minus headline difference is
    1e4 * 0.01 * (1/chk - 1/head) bp; the per-seed differences scatter around it.
    """
    from autocall.analysis import pricing as P

    d = 1e4 * 0.01 * (1.0 / chk - 1.0 / head)
    diffs = [d] + [d + off for off in (0.3, -0.2)[: len(extra_seeds)]]
    pooled = P.pool_estimates(diffs, [0.8] + [0.9] * len(extra_seeds))
    out = {
        "valuation_date": FAKE_VD,
        "spot": FAKE_SPOT,
        "model": "local_vol",
        "target_price": TARGET_PRICE,
        "spec": {**{k: getattr(BASE_SPEC, k) for k in V.SPEC_TERMS}, "coupon_rate": 0.067},
        "market_summary": {"atm_forward_vol_by_maturity": {"1y": 0.17, "5y": FAKE_ATM_VOL_5Y}},
        "timestep_check": {
            "headline_steps_per_year": head,
            "check_steps_per_year": chk,
            "seed": seed,
            "independent_seeds": [{"seed": s, "difference_check_minus_headline_bp": {"value": v, "stderr": 0.9}} for s, v in zip(extra_seeds, diffs[1:])],
            "pooled_difference_check_minus_headline_bp": pooled,
        },
    }
    return _override(out, over)


def _fake_fit(slope: float = 0.01, slope_se: float = 0.001, **over) -> tuple[dict, dict, dict]:
    """Synthetic (timestep_convergence, market, base_spec) blocks of validation.json."""
    blocks = {
        "timestep": {
            "model": "local_vol",
            "rows": [{"steps_per_year": s, "seed": REFERENCE_MC["seed"] + s, "coupon_stderr": 1.1e-4} for s in FIT_STEPS],
            "dt_extrapolation": {"coupon": {"steps_per_year": FIT_STEPS, "slope_per_unit_dt": slope, "slope_stderr": slope_se, "chi2": 2.0, "dof": 3, "limit": 0.067}},
        },
        "market": {"valuation_date": FAKE_VD, "spot": FAKE_SPOT, "surface": "svi_theta", "atm_forward_vol_5y": FAKE_ATM_VOL_5Y},
        "base_spec": {**{k: getattr(BASE_SPEC, k) for k in V.SPEC_TERMS}, "coupon_rate": BASE_SPEC.coupon_rate, "target_price": TARGET_PRICE},
    }
    blocks = _override(blocks, over)
    return blocks["timestep"], blocks["market"], blocks["base_spec"]


def _override(d: dict, over: dict) -> dict:
    d = json.loads(json.dumps(d))
    for path, value in over.items():
        node = d
        *parents, leaf = path.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return d


@pytest.mark.parametrize("head, chk", [(252, 52), (52, 252)])
def test_pricing_check_comparison_implied_difference_and_verdict(head, chk):
    pricing = _fake_pricing(head, chk)
    c = V.pricing_check_comparison(pricing, *_fake_fit())
    delta = 1.0 / chk - 1.0 / head
    assert c["compared"] is True and c["dt_check_minus_dt_headline_years"] == pytest.approx(delta, rel=1e-15)
    assert (c["headline_steps_per_year"], c["check_steps_per_year"], c["pricing_valuation_date"]) == (head, chk, FAKE_VD)
    implied = c["implied_difference_check_minus_headline_bp"]
    assert implied["value"] == pytest.approx(1e4 * 0.01 * delta, rel=1e-12) and implied["stderr"] == pytest.approx(1e4 * 0.001 * abs(delta), rel=1e-12)
    pooled = pricing["timestep_check"]["pooled_difference_check_minus_headline_bp"]
    assert c["measured_difference_check_minus_headline_bp"] == {"value": pooled["value"], "stderr": pooled["stderr"]}
    d = c["measured_minus_implied_bp"]
    assert d["value"] == pytest.approx(pooled["value"] - implied["value"], abs=1e-12) and d["stderr"] == pytest.approx(np.hypot(pooled["stderr"], implied["stderr"]), rel=1e-12)
    assert c["z"] == pytest.approx(d["value"] / d["stderr"], rel=1e-12) and c["agree"] is (abs(c["z"]) <= V.TIMESTEP_AGREEMENT_Z) is True
    assert c["p_value_two_sided"] == pytest.approx(2.0 * ndtr(-abs(c["z"])), rel=1e-12)
    assert c["fit_coupon_stderr_bp_by_grid"] == pytest.approx([1.1] * 5, rel=1e-12) and c["pricing_seeds"] == [1, 7, 123]
    assert c["reading"] == V.pricing_check_reading(c)
    assert f"implies a {chk}-step minus {head}-step coupon of {implied['value']:+.2f} +- {implied['stderr']:.2f} bp" in c["reading"]
    assert (
        f"(z = {c['z']:+.2f}, independent estimates; Monte Carlo noise alone gives a gap at least this large with probability "
        f"{c['p_value_two_sided']:.3f}, two-sided): the two agree within 2 standard errors."
    ) in c["reading"]
    # a fit with no time-step bias and a tight slope contradicts the synthetic difference
    flat = V.pricing_check_comparison(pricing, *_fake_fit(slope=0.0, slope_se=1e-5))
    assert flat["compared"] is True and flat["agree"] is False and abs(flat["z"]) > V.TIMESTEP_AGREEMENT_Z and flat["p_value_two_sided"] < 0.05
    assert "the two do NOT agree within 2 standard errors" in flat["reading"]
    # both grids of the check are fit grids: the text says so and names the per-grid noise
    assert "the fit's chi-square includes the 52- and 252-step grids, but with a coupon standard error of 1.10 bp per grid" in flat["reading"]
    assert f"of the size of this gap ({abs(flat['measured_minus_implied_bp']['value']):.2f} bp)." in flat["reading"]


def test_pricing_check_comparison_text_when_a_grid_is_not_a_fit_grid():
    """A check grid inside the fitted range but not one of its grids: the text says the fit spans it, not that it includes it."""
    c = V.pricing_check_comparison(_fake_pricing(252, 200), *_fake_fit(slope=-0.5, slope_se=1e-5))
    assert c["compared"] is True and c["agree"] is False
    assert "spans the 200- and 252-step grids (they are not both among its grids)" in c["reading"] and "includes the 200-" not in c["reading"]


@pytest.mark.parametrize(
    "pricing, fit, reason",
    [
        (None, {}, "pricing.json is absent"),
        (_fake_pricing(timestep_check=None), {}, "no timestep_check"),
        (_fake_pricing(**{"timestep_check.pooled_difference_check_minus_headline_bp": {}}), {}, "timestep_check is incomplete"),
        (_fake_pricing(valuation_date="2026-10-30"), {}, "describes the market of 2026-10-30"),
        (_fake_pricing(spot=6000.0), {}, "spot 6000.0"),
        (_fake_pricing(**{"market_summary.atm_forward_vol_by_maturity.5y": FAKE_ATM_VOL_5Y + 1e-6}), {}, "another surface of 2026-10-23"),
        (_fake_pricing(market_summary={}), {}, "another surface of 2026-10-23"),
        (_fake_pricing(**{"spec.protection_barrier": 0.5}), {}, "protection_barrier"),
        (_fake_pricing(**{"spec.first_call_obs": 2}), {}, "first_call_obs"),
        (_fake_pricing(**{"spec.trigger_step_down": 0.05}), {}, "trigger_step_down"),
        (_fake_pricing(target_price=0.97), {}, "target_price"),
        (_fake_pricing(model="flat_bs"), {}, "not both local_vol"),
        (_fake_pricing(), {"timestep.model": "flat_bs"}, "not both local_vol"),
        (_fake_pricing(), {"timestep.dt_extrapolation.coupon.steps_per_year": [104, 252]}, "fitted range 104-252"),
        (_fake_pricing(), {"timestep.rows": [{"seed": 1}]}, "independence not established"),
        (_fake_pricing(), {"timestep.rows": []}, "independence not established"),
        (_fake_pricing(seed=REFERENCE_MC["seed"] + 52), {}, "shared with the pricing check"),
        (_fake_pricing(), {"timestep.rows": [{"steps_per_year": s, "seed": 1000 + s} for s in FIT_STEPS]}, "lack a positive coupon_stderr"),
        (_fake_pricing(), {"timestep.dt_extrapolation.coupon.slope_stderr": None}, "no complete coupon fit"),
    ],
)
def test_pricing_check_comparison_states_why_it_does_not_compare(pricing, fit, reason):
    """pricing.json absent or of another market, note, model, grid range or shared seeds: no number, the reason in the block and its reading."""
    c = V.pricing_check_comparison(pricing, *_fake_fit(**fit))
    assert c["compared"] is False and reason in c["reason"], c["reason"]
    assert set(c) == {"compared", "source", "reason", "reading"} and c["source"] == V.PRICING_CHECK_SOURCE
    assert c["reading"] == f"Not compared with the time-step cross-check of pricing.json: {c['reason']}."


def test_spec_terms_cover_every_term_that_changes_the_note():
    """A note with another first call date or trigger step-down is another note: both terms are compared and published."""
    assert {"maturity_years", "obs_per_year", "autocall_trigger", "trigger_step_down", "first_call_obs", "coupon_barrier", "memory", "protection_barrier"} <= set(V.SPEC_TERMS)
    path = METRICS / "validation.json"
    if not path.exists():
        pytest.skip("results/metrics/validation.json not written yet: run scripts/run_validation.py")
    base = json.loads(path.read_text())["base_spec"]
    assert set(V.SPEC_TERMS) <= set(base) and {"coupon_rate", "target_price"} <= set(base)


def test_saved_validation_compares_the_pricing_check_of_the_same_market():
    """validation.json carries the comparison; when pricing.json describes the same market it is compared and coherent with both files."""
    path = METRICS / "validation.json"
    if not path.exists():
        pytest.skip("results/metrics/validation.json not written yet: run scripts/run_validation.py")
    d = json.loads(path.read_text())
    ts = d["timestep_convergence"]
    c = ts["pricing_check_comparison"]
    assert c["reading"] == V.pricing_check_reading(c)
    pricing_path = METRICS / "pricing.json"
    if not c["compared"]:
        assert c["reason"] and set(c) == {"compared", "source", "reason", "reading"}
        return
    fit = ts["dt_extrapolation"]["coupon"]
    assert c["fit_steps_per_year"] == fit["steps_per_year"] and c["slope_coupon_per_unit_dt"] == {"value": fit["slope_per_unit_dt"], "stderr": fit["slope_stderr"]}
    assert c["pricing_valuation_date"] == d["market"]["valuation_date"]
    delta = 1.0 / c["check_steps_per_year"] - 1.0 / c["headline_steps_per_year"]
    assert c["dt_check_minus_dt_headline_years"] == pytest.approx(delta, rel=1e-15)
    assert c["agree"] is (abs(c["z"]) <= c["agreement_threshold_abs_z"])
    assert not set(c["fit_seeds"]) & set(c["pricing_seeds"])
    if pricing_path.exists():
        p = json.loads(pricing_path.read_text())
        if p.get("valuation_date") == d["market"]["valuation_date"] and p.get("spot") == d["market"]["spot"] and p.get("timestep_check"):
            # recomputed from the two files on disk: the same block (pricing.json is not newer than validation.json in a refresh)
            assert_json_close(V.pricing_check_comparison(p, ts, d["market"], d["base_spec"]), c)
