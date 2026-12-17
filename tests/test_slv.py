"""Tests of the stochastic local vol simulator (`autocall.mc.slv`): local-vol limit, random-number contract, QE scheme, leverage calibration, repricing gate."""

import json
from datetime import date

import numpy as np
import pytest
from scipy import integrate
from scipy.special import ndtri
from scipy.stats import ncx2

import autocall.mc as mc
from autocall.analysis.config import BASE_SPEC
from autocall.market import load_market
from autocall.market.heston import HestonParams
from autocall.mc import simulate_black_scholes, simulate_local_vol
from autocall.mc.slv import (
    DIGITAL_TOL,
    GAMMA1,
    GAMMA2,
    GATE_V2_RULE,
    PSI_C,
    VANILLA_Z,
    VOL_TOL,
    Leverage,
    VarianceFactor,
    _simulate,
    bonferroni_z,
    calibrate_leverage,
    conditional_mean,
    digital_check,
    forward_start_vols,
    gate_v2_points,
    qe_log_increment,
    qe_step_constants,
    qe_variance_step,
    repricing_gate_v2,
    simulate_heston,
    simulate_slv,
    strike_vanilla_check,
    summarize_checks,
    vanilla_check,
)
from autocall.product import mc_estimate
from autocall.results import METRICS

# Heston fit of the 2026-10-23 Eurex surface, rounded; Feller ratio 0.22
HESTON = HestonParams(kappa=1.2003, theta=0.05315, xi=0.76066, rho=-0.69819, v0=0.04458)
FACTOR = VarianceFactor.from_heston(HESTON)
MODEL_RISK = METRICS / "model_risk.json"  # follows AUTOCALL_RESULTS_DIR (staged metrics in the refresh gate)
MARKET_DATE = "2026-10-23"


@pytest.fixture(scope="module")
def market():
    m = load_market(MARKET_DATE)
    _ = m.local_vol_model
    return m


def skew_vol(k, t):
    """Toy smooth skewed local vol, finite everywhere."""
    return 0.2 - 0.1 * np.tanh(np.asarray(k)) + 0.02 * np.sqrt(t)


def flat_fwd(T):
    return np.full_like(np.asarray(T, dtype=float), 100.0)


# eta = 0: the local-vol engine, path for path


@pytest.mark.parametrize("scheme", ["qe", "full_truncation"])
@pytest.mark.parametrize(
    "n_paths, batch_size, antithetic, y0",
    [(40_000, 50_000, True, 1.0), (40_000, 3_000, True, 1.01), (30_001, 4_000, False, 0.97)],
)
def test_eta_zero_reproduces_simulate_local_vol_bit_for_bit(market, n_paths, batch_size, antithetic, y0, scheme):
    obs = np.array([0.5, 1.0, 2.0])
    for lv in (market.local_vol, skew_vol):
        ref = simulate_local_vol(lv, market.fwd, market.spot, obs, n_paths, 52, seed=7, antithetic=antithetic, y0=y0, batch_size=batch_size)
        out = simulate_slv(lv, FACTOR, 0.0, market.fwd, market.spot, obs, n_paths, 52, seed=7, antithetic=antithetic, y0=y0, batch_size=batch_size, scheme=scheme)
        assert np.array_equal(out, ref)


def test_calibrated_leverage_at_eta_zero_is_the_local_vol_and_reproduces_it(market):
    obs = np.array([1.0, 2.0])
    lev = calibrate_leverage(market, HESTON, 0.0, 20_000, 5, obs, 52, batch_size=6_000, return_paths=True)
    table = market.local_vol_model.table
    for t in lev.table.t_grid[:-1]:
        assert np.array_equal(lev.table.row(t)[0], table.row(t)[0])
    assert lev.vol_cap is None and lev.diagnostics["mean_variance_factor_min"] == 1.0 and lev.scheme == "qe"
    ref = simulate_local_vol(market.local_vol, market.fwd, market.spot, obs, 20_000, 52, seed=5, batch_size=6_000)
    assert np.array_equal(lev.particle_perf, ref)
    out = simulate_slv(lev, FACTOR, 0.0, market.fwd, market.spot, obs, 20_000, 52, seed=5, batch_size=6_000)
    assert np.array_equal(out, ref)


# Random-number contract and positivity


@pytest.mark.parametrize("scheme", ["qe", "full_truncation"])
def test_common_random_numbers_across_mixing_fractions(market, scheme):
    obs = np.array([1.0, 2.0])
    common = dict(fwd=market.fwd, spot=market.spot, obs_times=obs, n_paths=20_000, steps_per_year=52, seed=3, return_variance=True, scheme=scheme)
    # Z1 and Z_perp do not depend on eta: equal vol of vol eta * xi gives the same paths, bit for bit
    a = simulate_slv(market.local_vol, VarianceFactor(1.2, 2.0, -0.7), 0.5, **common)
    b = simulate_slv(market.local_vol, VarianceFactor(1.2, 1.0, -0.7), 1.0, **common)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_vanishing_vol_of_vol_stays_on_the_local_vol_paths(market):
    """Z1 is the local-vol engine's in both schemes: as eta -> 0 the X paths tend to simulate_local_vol's.
    QE rebuilds the X shock from (Z_V, Z_X), a rotation of (Z1, Z_perp): its step variance differs from the log-Euler one by the
    trapezoid rule on int V dt, a relative O((kappa dt)^2) term that does not vanish with eta (exact with kappa -> 0)."""
    obs = np.array([1.0, 2.0])
    lv = simulate_local_vol(market.local_vol, market.fwd, market.spot, obs, 20_000, 52, seed=3)
    tiny_ft = simulate_slv(market.local_vol, FACTOR, 1e-10, market.fwd, market.spot, obs, 20_000, 52, seed=3, scheme="full_truncation")
    assert np.max(np.abs(tiny_ft - lv)) < 1e-6 and not np.array_equal(tiny_ft, lv)
    tiny_qe = simulate_slv(market.local_vol, FACTOR, 1e-10, market.fwd, market.spot, obs, 20_000, 52, seed=3)
    assert 0.0 < np.max(np.abs(tiny_qe - lv)) < 5e-4  # (kappa dt)^2 / 12 = 4.4e-5 relative per step at 52 steps per year
    slow = VarianceFactor(kappa=1e-7, xi=FACTOR.xi, rho=FACTOR.rho)
    tiny_slow = simulate_slv(market.local_vol, slow, 1e-10, market.fwd, market.spot, obs, 20_000, 52, seed=3)
    assert np.max(np.abs(tiny_slow - lv)) < 1e-7


def test_full_truncation_keeps_the_variance_used_non_negative(market):
    factor = VarianceFactor(kappa=0.5, xi=2.0, rho=-0.7)
    assert factor.feller_ratio() < 1.0  # the factor reaches zero
    seen = []

    def hook(n, t, x, vp):
        seen.append((float(vp.min()), int(np.count_nonzero(vp == 0.0))))
        return 0.2

    perf, var = _simulate(None, factor, 1.0, 1.0, market.fwd, market.spot, np.array([1.0, 2.0]), 20_000, 52, 3, True, 1.0, 50_000, hook, True, scheme="full_truncation")
    assert min(v for v, _ in seen) == 0.0
    assert sum(c for _, c in seen) > 0
    assert var.min() >= 0.0 and np.isfinite(perf).all()


def test_qe_variance_is_never_negative_and_has_an_atom_at_zero(market):
    factor = VarianceFactor(kappa=0.5, xi=2.0, rho=-0.7)
    seen = []

    def hook(n, t, x, v):
        seen.append((float(v.min()), int(np.count_nonzero(v == 0.0))))
        return 0.2

    stats: dict = {}
    perf, var = _simulate(None, factor, 1.0, 1.0, market.fwd, market.spot, np.array([1.0, 2.0]), 20_000, 52, 3, True, 1.0, 50_000, hook, True, None, stats)
    assert min(v for v, _ in seen) == 0.0 and sum(c for _, c in seen) > 0  # exponential branch: P(V = 0) = p > 0
    assert var.min() >= 0.0 and np.isfinite(perf).all()
    assert stats["scheme"] == "qe" and stats["qe_exponential_branch"] > 0 and stats["martingale_correction_fallback"] == 0


def test_simulate_heston_returns_the_heston_variance(market):
    perf, var = simulate_heston(HESTON, market.fwd, market.spot, np.array([0.5, 1.0]), 20_000, 52, seed=4, return_variance=True)
    perf2 = simulate_heston(HESTON, market.fwd, market.spot, np.array([0.5, 1.0]), 20_000, 52, seed=4)
    assert np.array_equal(perf, perf2) and var.min() >= 0.0
    expected = HESTON.theta + (HESTON.v0 - HESTON.theta) * np.exp(-HESTON.kappa * 1.0)
    mean, se = mc_estimate(var[:, 1], True)
    assert abs(mean - expected) <= 4.0 * se


# Andersen QE: moments, K form, martingale correction


@pytest.mark.parametrize("steps_per_year", [4, 52])
def test_qe_matches_the_exact_cir_moments_at_three_horizons(steps_per_year):
    """E[v_T] and Var[v_T] of QE paths against the non-central chi-square law (scipy), Feller 0.22, 400k paths.
    Each QE step matches the conditional mean and variance, which are linear in v_n, so the unconditional moments are exact on
    any grid. Every |z| <= 3."""
    T = (0.25, 1.0, 5.0)
    _, var = simulate_heston(HESTON, flat_fwd, 100.0, np.array(T), 400_000, steps_per_year, seed=17, return_variance=True)
    for i, t in enumerate(T):
        e = np.exp(-HESTON.kappa * t)
        c = HESTON.xi**2 * (1.0 - e) / (4.0 * HESTON.kappa)
        ref_mean, ref_var = ncx2.stats(4.0 * HESTON.kappa * HESTON.theta / HESTON.xi**2, HESTON.v0 * e / c, moments="mv")
        mean, se = mc_estimate(var[:, i], True)
        sq, se_sq = mc_estimate((var[:, i] - mean) ** 2, True)
        z_mean, z_var = (mean - c * float(ref_mean)) / se, (sq - c * c * float(ref_var)) / se_sq
        assert abs(z_mean) <= 3.0 and abs(z_var) <= 3.0, (t, z_mean, z_var)
        assert var[:, i].min() >= 0.0


def _k_form(v, q, lev, z_x, kappa, eps, rho, dt):
    """Andersen's form: K0* + K1 V + K2 V' + sqrt(K3 V + K4 V') Z, K0* = -ln M - (K1 + K3 / 2) V (direct formulas)."""
    k1 = GAMMA1 * dt * (kappa * rho * lev / eps - 0.5 * lev**2) - rho * lev / eps
    k2 = GAMMA2 * dt * (kappa * rho * lev / eps - 0.5 * lev**2) + rho * lev / eps
    k3 = GAMMA1 * dt * (1.0 - rho**2) * lev**2
    k4 = GAMMA2 * dt * (1.0 - rho**2) * lev**2
    A = k2 + 0.5 * k4
    quad = np.ones(v.size, dtype=bool)
    quad[q.exp_idx] = False
    M = np.empty(v.size)
    a, b2 = q.a[quad], q.b2[quad]
    M[quad] = np.exp(A[quad] * b2 * a / (1.0 - 2.0 * A[quad] * a)) / np.sqrt(1.0 - 2.0 * A[quad] * a)
    M[q.exp_idx] = q.p + q.beta * (1.0 - q.p) / (q.beta - A[q.exp_idx])
    k0 = -np.log(M) - (k1 + 0.5 * k3) * v
    return k0 + k1 * v + k2 * q.v_next + np.sqrt(k3 * v + k4 * q.v_next) * z_x


def test_qe_log_step_equals_the_k_form_and_both_branches_run():
    rng = np.random.default_rng(5)
    kappa, eps, rho, dt = 1.2, 3.3, -0.7, 1.0 / 52
    v = np.concatenate([rng.gamma(0.22, 1.0 / 0.22, 50_000), np.zeros(100), np.full(100, 1e-6)])
    lev = 0.1 + 0.3 * rng.random(v.size)
    z_v, z_x = rng.standard_normal(v.size), rng.standard_normal(v.size)
    c = qe_step_constants(dt, kappa, eps, rho)
    q = qe_variance_step(v, z_v, c)
    assert 0 < q.exp_idx.size < v.size and q.v_next.min() >= 0.0
    dx, bad = qe_log_increment(v, q, lev, z_x, c)
    assert bad == 0
    np.testing.assert_allclose(dx, _k_form(v, q, lev, z_x, kappa, eps, rho, dt), rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(q.d, q.v_next - q.m, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("v0", [1.0, 0.3, 0.02, 0.0])
def test_qe_martingale_correction_by_quadrature(v0):
    """E[exp(X_{n+1} - X_n) | V_n] = 1 by numerical integration over Z_V (Z_X integrated in closed form).
    Independent of the closed forms of M: the QE map V_{n+1}(Z_V) is integrated with scipy.integrate.quad, split at the
    exponential branch's atom boundary N^-1(p)."""
    kappa, eps, rho, dt, lev = 1.2, 3.3, -0.7, 1.0 / 12, 0.25
    c = qe_step_constants(dt, kappa, eps, rho)
    v = np.array([v0])

    def integrand(z: float) -> float:
        q = qe_variance_step(v, np.array([z]), c)
        dx, _ = qe_log_increment(v, q, np.array([lev]), np.array([0.0]), c)
        var = c["w"] * lev**2 * (GAMMA1 * v0 + GAMMA2 * q.v_next[0])
        return float(np.exp(dx[0] + 0.5 * var - 0.5 * z * z) / np.sqrt(2.0 * np.pi))

    q0 = qe_variance_step(v, np.array([0.0]), c)
    psi = float(q0.s2[0] / q0.m[0] ** 2)
    points = [float(ndtri((psi - 1.0) / (psi + 1.0)))] if psi > PSI_C else [0.0]
    lo = integrate.quad(integrand, -np.inf, points[0], epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    hi = integrate.quad(integrand, points[0], np.inf, epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    assert lo + hi == pytest.approx(1.0, abs=1e-8), (psi, lo + hi)


def test_qe_heston_paths_are_martingales_and_slv_scheme_switch(market):
    perf = simulate_heston(HESTON, flat_fwd, 100.0, np.array([1.0, 5.0]), 200_000, 12, seed=8)
    for i in range(2):
        mean, se = mc_estimate(perf[:, i], True)
        assert abs(mean - 1.0) <= 3.0 * se
    obs = np.array([1.0])
    lev = calibrate_leverage(market, HESTON, 0.5, 20_000, 9, obs, 52, batch_size=8_000, scheme="full_truncation")
    assert lev.scheme == "full_truncation" and lev.summary()["variance_scheme"] == "full_truncation"
    with pytest.raises(ValueError):
        simulate_slv(lev, FACTOR, 0.5, market.fwd, market.spot, obs, 20_000, 52, seed=9, scheme="qe")
    with pytest.raises(ValueError):
        simulate_heston(HESTON, flat_fwd, 100.0, obs, 100, 52, scheme="euler")


# Leverage calibration


@pytest.fixture(scope="module")
def calibrated(market):
    """eta = 1 leverage on 200k particles and 252 steps per year."""
    obs = np.array([1.0, 2.0])
    lev = calibrate_leverage(market, HESTON, 1.0, 200_000, 11, obs, 252)
    perf = simulate_slv(lev, FACTOR, 1.0, market.fwd, market.spot, obs, 200_000, 252, seed=12)
    ref = simulate_local_vol(market.local_vol, market.fwd, market.spot, obs, 200_000, 252, seed=12)
    raw = simulate_slv(market.local_vol, FACTOR, 1.0, market.fwd, market.spot, obs, 200_000, 252, seed=12, vol_cap=1.5)  # L = sigma_LV, no correction
    return obs, lev, perf, ref, raw


def test_leverage_reprices_the_local_vol_marginals(market, calibrated):
    """Loose bounds at this small particle count; without the leverage correction the errors are an order of
    magnitude larger."""
    obs, lev, perf, ref, raw = calibrated
    z = (-2.0, -1.0, 0.0, 1.0)
    dig = digital_check(perf, ref, obs, (0.8, 1.0))
    van = vanilla_check(perf, ref, market, obs, z_grid=z)
    assert max(abs(r["error_pct_points"]) for r in dig) < 0.6
    assert max(abs(r["error_vol_points"]) for r in van) < 0.5
    dig_raw = digital_check(raw, ref, obs, (0.8, 1.0))
    van_raw = vanilla_check(raw, ref, market, obs, z_grid=z)
    assert max(abs(r["error_pct_points"]) for r in dig_raw) > 2.0
    assert max(abs(r["error_vol_points"]) for r in van_raw) > 1.0
    assert isinstance(lev, Leverage) and lev.table.values.shape == (lev.table.t_grid.size, market.local_vol_model.table.k_grid.size)
    assert np.all(lev.table.values > 0.0) and np.all(lev.table.values <= market.local_vol_model.settings.cap)
    summary = lev.summary()
    assert summary["n_particles"] == 200_000 and "bandwidth_rule" in summary and summary["vol_cap"] == market.local_vol_model.settings.cap
    assert summary["variance_scheme"] == "qe" and summary["martingale_correction_fallback_path_steps"] == 0
    assert 0.0 < summary["qe_exponential_branch_share_of_path_steps"] < 1.0


def test_slv_paths_are_martingales(market, calibrated):
    obs, _, perf, _, _ = calibrated
    for i, T in enumerate(obs):
        mean, se = mc_estimate(perf[:, i], True)
        assert abs(mean - float(market.fwd(T)) / market.spot) <= 3.0 * se


def test_pricing_pass_on_the_calibration_seed_reproduces_the_particles(market):
    obs = np.array([1.0])
    lev = calibrate_leverage(market, HESTON, 0.5, 20_000, 9, obs, 52, batch_size=8_000, return_paths=True)
    out = simulate_slv(lev, FACTOR, 0.5, market.fwd, market.spot, obs, 20_000, 52, seed=9, batch_size=8_000)
    assert np.array_equal(out, lev.particle_perf)
    with pytest.raises(ValueError):
        simulate_slv(lev, FACTOR, 1.0, market.fwd, market.spot, obs, 20_000, 52, seed=9)  # not the calibrated eta


def test_conditional_mean_local_linear_and_shrinkage():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200_000) * 0.2 - 0.02
    k = np.linspace(-0.5, 0.4, 19)
    exact, _ = conditional_mean(x, 1.0 + 0.5 * x, k, -0.02, 0.2, shrinkage=0.0)
    assert np.allclose(exact, 1.0 + 0.5 * k, rtol=0.0, atol=1e-4)  # local-linear: exact on linear data up to binning
    m, info = conditional_mean(x, 1.0 + 0.5 * x, k, -0.02, 0.2)
    inner = np.abs(k + 0.02) <= 0.3  # 1.5 sd: shrinkage weight lambda / (S0 + lambda) below 0.2%
    assert np.allclose(m[inner], 1.0 + 0.5 * k[inner], rtol=0.0, atol=4e-4)
    assert m[0] - (1.0 + 0.5 * k[0]) > 0.0 and m[-1] - (1.0 + 0.5 * k[-1]) < 0.0  # wings pulled toward m_bar = 0.99
    assert info["bandwidth"] == pytest.approx(1.06 * 0.2 * 200_000 ** (-0.2))
    m_const, _ = conditional_mean(x, np.full(x.size, 0.7), k, -0.02, 0.2)
    assert np.allclose(m_const, 0.7, rtol=0.0, atol=1e-12)
    # an empty region falls back to the unconditional mean
    v = np.where(x > 0.0, 2.0, 1.0)
    far = np.array([-1.9])  # inside the binning range, no particle within many bandwidths
    m_far, info = conditional_mean(x, v, far, -0.02, 0.2)
    assert m_far[0] == pytest.approx(info["m_bar"], abs=1e-9)


# Checks, forward-start vols, validation, exports


def test_repricing_checks_pass_on_identical_samples_and_fail_on_a_shift(market):
    obs = np.array([1.0, 2.0])
    perf = simulate_local_vol(market.local_vol, market.fwd, market.spot, obs, 100_000, 52, seed=1)
    same = summarize_checks(digital_check(perf, perf, obs, market=market), vanilla_check(perf, perf, market, obs, z_grid=(-1.0, 0.0, 1.0)))
    assert same["passed"]
    assert all(r["max_abs_error_pct_points"] == 0.0 for r in same["digital_max_abs_error_pct_points"])
    shifted = perf * 1.02
    moved = summarize_checks(digital_check(shifted, perf, obs), vanilla_check(shifted, perf, market, obs, z_grid=(-1.0, 0.0, 1.0)))
    assert not moved["passed"]
    assert [r["T"] for r in moved["vanilla_max_abs_error_vol_points_4sd"]] == [1.0, 2.0]
    rows = vanilla_check(shifted, perf, market, obs, z_grid=(4.0,))
    assert all(0 <= r["n_paths_in_the_money"] < 1_000 for r in rows)
    assert all("n_failed_unresolved" in r for r in moved["vanilla_max_abs_error_vol_points_4sd"])


def test_strike_vanilla_check_prices_the_product_strikes(market):
    obs = np.array([1.0, 5.0])
    perf = simulate_local_vol(market.local_vol, market.fwd, market.spot, obs, 100_000, 52, seed=1)
    rows = strike_vanilla_check(perf, perf, market, obs)
    assert [(r["T"], r["strike"]) for r in rows] == [(1.0, 0.6), (1.0, 1.0), (5.0, 0.6), (5.0, 1.0)]
    for r in rows:
        F = float(market.fwd(r["T"])) / market.spot
        assert r["k"] == pytest.approx(np.log(r["strike"] / F)) and r["kind"] == ("put" if r["k"] < 0.0 else "call")
        assert r["error_vol_points"] == 0.0 and r["stderr_vol_points"] == 0.0
    # the same point as vanilla_check at that z
    z = rows[0]["z"]
    twin = vanilla_check(perf * 1.01, perf, market, obs[:1], z_grid=(z,))[0]
    mine = strike_vanilla_check(perf * 1.01, perf, market, obs[:1], strikes=(0.6,))[0]
    assert mine["error_vol_points"] == pytest.approx(twin["error_vol_points"], rel=1e-9)


def test_forward_start_vols_are_flat_under_black_scholes():
    obs = np.array([1.0, 2.0])
    perf = simulate_black_scholes(0.2, flat_fwd, 100.0, obs, 400_000, seed=8)
    rows = forward_start_vols(perf, 1.0, 1.0, 0, 1, 1.0, (0.8, 0.9, 1.0, 1.1, 1.2))
    for r in rows:
        assert abs(r["vol"] - 0.2) <= 3.0 * r["stderr"] + 1e-4


def test_input_validation_and_exports(market):
    with pytest.raises(ValueError):
        VarianceFactor(kappa=0.0, xi=1.0, rho=0.0)
    with pytest.raises(ValueError):
        VarianceFactor(kappa=1.0, xi=1.0, rho=1.0)
    with pytest.raises(ValueError):
        simulate_slv(market.local_vol, FACTOR, -0.1, market.fwd, market.spot, [1.0], 10, 52)
    with pytest.raises(ValueError):
        simulate_slv(market.local_vol, FACTOR, 0.5, market.fwd, market.spot, [1.0], 11, 52)
    with pytest.raises(ValueError):
        simulate_slv(market.local_vol, FACTOR, 0.5, market.fwd, market.spot, [1.0], 10, 52, scheme="euler")
    assert FACTOR.xi == pytest.approx(HESTON.xi / np.sqrt(HESTON.theta))
    assert FACTOR.feller_ratio(0.0) == float("inf")
    for name in ("simulate_slv", "calibrate_leverage", "Leverage", "VarianceFactor", "simulate_heston", "summarize_checks"):
        assert name in mc.__all__ and getattr(mc, name) is not None
    with pytest.raises(AttributeError):
        mc.no_such_name  # noqa: B018


# Repricing gate v2 on synthetic point sets


OBS = (1.0, 2.0, 3.0, 4.0, 5.0)
D_TOL, V_TOL = 100.0 * DIGITAL_TOL, 100.0 * VOL_TOL  # percentage points, vol points


def synthetic_rows(n_total: int = 200, se_divisor: float = 3.0):
    """Row sets covering every product strike at every date, all resolved (SE = tolerance / se_divisor), zero errors.

    5 dates x (3 digitals + 2 product-strike vanillas) = 25 coverage points plus z-grid vanillas up to n_total points.
    """
    dig = [{"T": T, "strike": K, "error_pct_points": 0.0, "stderr_pct_points": D_TOL / se_divisor, "n_paths_in_the_money": 1000} for T in OBS for K in (0.6, 0.8, 1.0)]
    strikes = [
        {"T": T, "strike": K, "z": -2.0 if K == 0.6 else 0.1, "kind": "put" if K == 0.6 else "call", "error_vol_points": 0.0, "stderr_vol_points": V_TOL / se_divisor, "n_paths_in_the_money": 1000}
        for T in OBS
        for K in (0.6, 1.0)
    ]
    n_grid = n_total - len(dig) - len(strikes)
    van = [
        {"T": OBS[i % 5], "z": -4.0 + 8.0 * i / n_grid, "kind": "put", "error_vol_points": 0.0, "stderr_vol_points": V_TOL / se_divisor, "n_paths_in_the_money": 1000}
        for i in range(n_grid)
    ]
    return dig, van, strikes


def test_gate_v2_a_four_se_excursion_among_200_resolved_points_passes():
    dig, van, strikes = synthetic_rows(200)
    se = van[7]["stderr_vol_points"]
    van[7]["error_vol_points"] = 4.0 * se  # a resolved point 4 SE away
    pts = gate_v2_points(dig, van, strikes)
    out = repricing_gate_v2(pts, OBS)
    assert out["m"] == 200 and out["z_B"] == pytest.approx(float(ndtri(1.0 - 0.025 / 200)))
    assert 3.6 < out["z_B"] < 3.7
    assert out["passed"] is True and out["reason"] is None and out["coverage"]["met"] is True
    assert out["failing_points"] == [] and out["n_unresolved"] == 0 and out["rule_text"] == GATE_V2_RULE


def test_gate_v2_a_resolved_point_at_tolerance_plus_six_se_fails():
    dig, van, strikes = synthetic_rows(200)
    se = dig[4]["stderr_pct_points"]
    dig[4]["error_pct_points"] = -(D_TOL + 6.0 * se)
    out = repricing_gate_v2(gate_v2_points(dig, van, strikes), OBS)
    assert out["passed"] is False and out["coverage"]["met"] is True
    assert len(out["failing_points"]) == 1
    f = out["failing_points"][0]
    assert f["kind"] == "digital" and f["T"] == dig[4]["T"] and f["strike"] == dig[4]["strike"]
    assert f["threshold"] == pytest.approx(D_TOL + out["z_B"] * se) and f["z_score"] == pytest.approx(-(D_TOL + 6.0 * se) / se)
    assert "resolved point" in out["reason"]
    # a failing z-grid vanilla keeps its moneyness z (the z-score is z_score)
    dig, van, strikes = synthetic_rows(200)
    se = van[7]["stderr_vol_points"]
    van[7]["error_vol_points"] = V_TOL + 6.0 * se
    out = repricing_gate_v2(gate_v2_points(dig, van, strikes), OBS)
    f = out["failing_points"][0]
    assert len(out["failing_points"]) == 1 and f["strike"] is None and f["z"] == van[7]["z"]
    assert f["z_score"] == pytest.approx((V_TOL + 6.0 * se) / se) and f["threshold"] == pytest.approx(V_TOL + out["z_B"] * se)


def test_gate_v2_a_missing_sixty_percent_strike_fails_coverage_and_unresolved_points_neither_pass_nor_fail():
    dig, van, strikes = synthetic_rows(200)
    put60 = next(r for r in strikes if r["T"] == 3.0 and r["strike"] == 0.6)
    put60["stderr_vol_points"] = 0.5 * V_TOL  # not resolved (> tolerance / 3)
    put60["error_vol_points"] = 10.0  # would fail if it were resolved
    van[0]["stderr_vol_points"], van[0]["error_vol_points"] = None, None  # no implied vol: unresolved
    out = repricing_gate_v2(gate_v2_points(dig, van, strikes), OBS)
    assert out["passed"] is False and out["failing_points"] == []
    assert out["coverage"]["met"] is False and out["coverage"]["missing"] == [{"T": 3.0, "group": "vanilla", "strike": 0.6}]
    assert out["reason"].startswith("insufficient coverage")
    assert out["m"] == 198 and out["n_unresolved"] == 2
    listed = {(p["T"], p["strike"], p["kind"]) for p in out["unresolved_points"]}
    assert (3.0, 0.6, "put") in listed and all("n_paths_in_the_money" in p for p in out["unresolved_points"])
    # a digital at 80% missing at one date also breaks coverage
    dig2, van2, strikes2 = synthetic_rows(200)
    dig2 = [r for r in dig2 if not (r["T"] == 1.0 and r["strike"] == 0.8)]
    out2 = repricing_gate_v2(gate_v2_points(dig2, van2, strikes2), OBS)
    assert out2["coverage"]["missing"] == [{"T": 1.0, "group": "digital", "strike": 0.8}] and out2["passed"] is False


def test_gate_v2_resolution_boundary_and_empty_runs():
    assert bonferroni_z(0) is None and bonferroni_z(1) == pytest.approx(float(ndtri(0.975)))
    dig, van, strikes = synthetic_rows(100, se_divisor=3.0)
    out = repricing_gate_v2(gate_v2_points(dig, van, strikes), OBS)
    assert out["m"] == 100
    out = repricing_gate_v2(gate_v2_points(*synthetic_rows(100, se_divisor=2.99)), OBS)
    assert out["m"] == 0 and out["z_B"] is None and out["passed"] is False and out["coverage"]["met"] is False


def test_published_model_risk_is_consistent():
    """model_risk.json: both gate verdicts published, quotable = gate v2, every difference with a paired SE."""
    if not MODEL_RISK.exists():
        pytest.skip("results/metrics/model_risk.json not generated (run scripts/run_model_risk.py)")
    d = json.loads(MODEL_RISK.read_text())
    for key in (
        "valuation_date", "generated_by", "settings", "assumptions", "heston", "leverage", "coupon_by_mixing", "local_vol_reference",
        "band_bp", "heston_pure", "parameter_sensitivity", "grid_check", "calibration_noise_check", "calibration_noise", "scheme_check",
        "forward_skew", "runtime_seconds",
    ):
        assert key in d, key
    assert d["generated_by"] == "scripts/run_model_risk.py" and date.fromisoformat(d["valuation_date"])
    assert any("do not identify the mixing fraction" in a for a in d["assumptions"])
    assert any(a.startswith("Settings history") for a in d["assumptions"])
    assert {"params", "feller_ratio", "rmse_vol_points", "per_expiry"} <= set(d["heston"])
    assert d["settings"]["variance_scheme"].startswith("qe")

    gate = d["leverage"]["repricing_check"]
    obs = [float(t) for t in BASE_SPEC.obs_times()]
    assert [r["T"] for r in gate["digital_max_abs_error_pct_points"]] == obs
    assert [r["T"] for r in gate["vanilla_max_abs_error_vol_points_4sd"]] == obs
    assert isinstance(gate["passed"], bool)
    assert gate["passed"] == (not gate["failing_points"] and gate["eta_0_bitwise_equal_to_local_vol"])

    v2 = d["leverage"]["repricing_check_v2"]
    assert v2["rule_text"] == GATE_V2_RULE == d["settings"]["pass_rule_v2"]
    etas = [str(r["eta"]) for r in d["coupon_by_mixing"] if r["eta"] > 0.0]
    assert sorted(v2["by_eta"]) == sorted(etas) and set(v2["m_by_eta"]) == set(etas) and set(v2["z_B_by_eta"]) == set(etas)
    for e in etas:
        run = v2["by_eta"][e]
        assert run["m"] == v2["m_by_eta"][e] and run["z_B"] == v2["z_B_by_eta"][e]
        if run["m"]:
            assert run["z_B"] == pytest.approx(float(ndtri(1.0 - 0.025 / run["m"])), rel=1e-12)
        assert run["coverage_met"] is v2["coverage"][e]["met"] and run["coverage_met"] is (not v2["coverage"][e]["missing"])
        n_failing = sum(1 for p in v2["failing_points"] if p["eta"] == e)
        assert run["n_failing"] == n_failing and run["passed"] == (run["coverage_met"] and n_failing == 0)
        assert run["n_unresolved"] == sum(1 for p in v2["unresolved_points"] if p["eta"] == e)
        assert run["m"] + run["n_unresolved"] == run["n_points"]
    tolerance = {"percentage points": 100.0 * DIGITAL_TOL, "vol points": 100.0 * VOL_TOL}
    for p in v2["failing_points"]:  # z is the moneyness of z-grid vanillas, z_score the standardised error
        assert (p["z"] in VANILLA_Z) if p["strike"] is None else True
        tol = tolerance[p["units"]]
        assert p["stderr"] <= tol / 3.0  # only resolved points can fail
        assert p["threshold"] == pytest.approx(tol + v2["z_B_by_eta"][p["eta"]] * p["stderr"], rel=1e-12)
        assert p["z_score"] == pytest.approx(p["error"] / p["stderr"]) and abs(p["error"]) > p["threshold"]
    for p in v2["unresolved_points"]:  # unresolved: no standard error, or one above tolerance / 3
        assert p["stderr"] is None or p["error"] is None or p["stderr"] > tolerance[p["units"]] / 3.0
    assert v2["passed"] == (all(v2["by_eta"][e]["passed"] for e in etas) and v2["eta_0_bitwise_equal_to_local_vol"])
    assert isinstance(v2["failing_points"], list) and isinstance(v2["unresolved_points"], list) and "coverage" in v2

    band = d["band_bp"]
    assert band["quotable"] is v2["passed"] and band["rule"] == "repricing_check_v2"
    assert ("passed" if gate["passed"] else "failed") in band["reason"] and ("passed" if v2["passed"] else "failed") in band["reason"]

    rows = d["coupon_by_mixing"]
    assert [r["eta"] for r in rows] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert rows[0]["minus_lv_bp"] == {"value": 0.0, "paired_stderr": 0.0} and rows[0]["coupon"] == d["local_vol_reference"]["coupon"]
    assert d["local_vol_reference"]["eta_0_bitwise_equal"] is True
    assert all(r["stderr"] > 0.0 and r["minus_lv_bp"]["paired_stderr"] > 0.0 for r in rows[1:])
    values = [r["minus_lv_bp"]["value"] for r in rows]
    assert band["min"] == min(values) and band["max"] == max(values)

    assert {s["name"] for s in d["parameter_sensitivity"]} == {"rho_plus_0.2", "rho_minus_0.2", "kappa_x0.5", "kappa_x2"}
    # a bump outside the HestonParams domain or the calibration bounds is not run: computed false, a reason, null results
    run = [s for s in d["parameter_sensitivity"] if s.get("computed", True)]
    for s in d["parameter_sensitivity"]:
        if s not in run:
            assert s["computed"] is False and isinstance(s["reason"], str) and s["reason"] and s["verdict"] == "not run"
            assert all(s[k] is None for k in ("heston_params", "factor", "coupon", "stderr", "minus_lv_bp", "minus_base_eta_1_bp", "repricing", "repricing_v2", "quotable"))
    for entry in (*run, d["calibration_noise_check"]):
        assert entry["minus_lv_bp"]["paired_stderr"] > 0.0 and entry["minus_base_eta_1_bp"]["paired_stderr"] > 0.0
        assert isinstance(entry["repricing"]["passed"], bool)
    for s in (*run, d["grid_check"], d["scheme_check"]):
        v = s["repricing_v2"]
        assert isinstance(v["passed"], bool) and s["quotable"] is v["passed"] and v["passed"] == (v["coverage_met"] and v["n_failing"] == 0)
        assert s["verdict"] == ("quotable" if s["quotable"] else "not quotable") and len(v["failing_points"]) == v["n_failing"]
    assert d["calibration_noise_check"]["calibration_seed"] != d["leverage"]["seed"]
    for key in ("minus_lv_bp", "lv_coupon_minus_main_grid_bp", "slv_coupon_minus_main_grid_bp"):
        assert d["grid_check"][key]["paired_stderr"] > 0.0

    noise = d["calibration_noise"]
    assert set(noise["by_eta"]) == {"0.5", "1.0"} and "not a standard error" in noise["note"]
    for e, block in noise["by_eta"].items():
        reps = block["replicates"]
        assert len(reps) == 2 and len({r["calibration_seed"] for r in reps} | {block["base_calibration_seed"]}) == 3
        assert block["spread_bp"]["value"] == pytest.approx(abs(reps[0]["coupon"] - reps[1]["coupon"]) * 1e4, rel=1e-12)
        assert block["spread_bp"]["paired_stderr"] > 0.0
        for r in reps:
            assert r["minus_base_bp"]["paired_stderr"] > 0.0 and isinstance(r["repricing_v2"]["passed"], bool)

    sc = d["scheme_check"]
    assert sc["scheme"] == "full_truncation" and sc["qe_minus_full_truncation_bp"]["paired_stderr"] > 0.0

    fs = d["forward_skew"]
    assert len(fs["moneyness"]) == len(fs["lv_vol"]) == len(fs["slv_vol"]) and fs["start_years"] < fs["expiry_years"]
