"""Tests for the CEV local-volatility teacher (`autocall.surrogate.teachers.cev`).

Monte Carlo checks use fixed seeds and tolerances in standard errors on antithetic pair averages. The reference
law is the numpy engine `simulate_local_vol` on a tabulated local volatility; the references write that local
volatility from the levels S / F (`windowed_cev`) instead of calling the module under test.
"""

import json
import math
import re
import warnings

import numpy as np
import pytest
import torch

from autocall.market.implied import black76_vega, implied_vol
from autocall.market.localvol import LocalVolTable
from autocall.mc.engine import black_digital_call, black_put, simulate_local_vol
from autocall.product import mc_estimate
from autocall.surrogate import data as legacy
from autocall.surrogate.data import N_ASSETS, sobol_params
from autocall.surrogate.model import Architecture
from autocall.surrogate.teachers import BS_FEATURES, CORRELATION_LIMITS, LEG_KEYS, TeacherMLP, cev, design, get_teacher, mc_legs, path_diagnostics, training_labels
from autocall.surrogate.teachers.cev import CEV_STEPS_PER_YEAR, LOCAL_VOL_CAP, LOCAL_VOL_FLOOR, LOG_MONEYNESS_WINDOW

CEV = get_teacher("cev")
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available on this machine")

N_SE = 5.0  # tolerance in standard errors; seeds are fixed
# Moderate base point of the surrogate with a skew.
BASE = {"sigma": 0.25, "rho": 0.5, "rate": 0.02, "div": 0.025, "barrier": 0.60, "beta": -0.5, "maturity": 5}
STRIKES = (0.4, 0.6, 0.8, 1.0)  # range of the protection barrier, coupon barrier, autocall trigger
# The window of the design, as levels S / F(t): CEV form between half and double the forward, flat outside.
HALF, DOUBLE = 0.5, 2.0
# Two points outside the domain of the teacher, where a guard binds inside the window: (sigma, beta).
CAP_POINT = (0.45, -1.5)  # the cap, below about 55 % of the forward
FLOOR_POINT = (0.10, -1.5)  # the floor, above about 190 % of the forward

# Reference engine: grid of the tabulated local volatility and time grid.
K_GRID = np.linspace(math.log(HALF), math.log(DOUBLE), 1601)  # k = ln(S / F) over the window only, dk about 0.0009
T_GRID = np.array([0.0, 10.0])  # years: two equal rows, the local volatility does not depend on time
ENGINE_STEPS = 252  # steps per year of the daily reference grid
# Allowances for the discretisation bias of the default step count against the daily grid at the moderate
# point (bias of the scheme, not noise): about 1.5 times the largest gap seen over the dates and strikes below.
DIGITAL_ALLOWANCE = 0.0016  # on P(S_t / S_0 >= K)
PUT_ALLOWANCE = 0.0006  # on the undiscounted put E[(K - S_t / S_0)^+]
SKEW_TOLERANCE = 0.10  # relative: the short-maturity skew formula is an approximation at one year
MIN_SHARE = 0.10  # share of path-steps outside the window (at the cap) above which a hard point tests the frozen or the capped volatility


def rows(**overrides) -> np.ndarray:
    """Rows of the teacher: the base point with the given columns replaced (scalars or arrays)."""
    return CEV.rows(**{**BASE, **overrides})


def gen(seed: int, device: str = "cpu") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def asset_paths(x: np.ndarray, n_obs: int, n_paths: int, seed: int, **scheme) -> np.ndarray:
    """Per-asset performances (3, n_points, n_paths, n_obs), float64 on the CPU, as numpy."""
    return cev.sample_assets(torch.as_tensor(x), n_obs, n_paths, gen(seed), **scheme).numpy()


def log_moneyness(perf: np.ndarray, carry: float) -> np.ndarray:
    """X = ln(S / F(t)) at the annual dates from performances whose last axis is the dates t = 1, 2, ..."""
    return np.log(perf) - carry * np.arange(1.0, perf.shape[-1] + 1)


def asset_estimate(values: np.ndarray) -> tuple[float, float]:
    """Mean and standard error of a single-asset quantity from the three assets of one point, values (3, n_paths).

    The assets share their law, so they are averaged path by path and then over antithetic pairs.
    """
    return mc_estimate(values.mean(axis=0), antithetic=True)


def assert_close(estimate: tuple[float, float], expected: float, allowance: float = 0.0, other_se: float = 0.0) -> None:
    mean, se = estimate
    assert se > 0.0
    tol = N_SE * np.hypot(se, other_se) + allowance
    assert abs(mean - expected) <= tol, f"{mean:.6f} vs {expected:.6f}: {(mean - expected) / np.hypot(se, other_se):+.2f} se, allowance {allowance}"


def digital(perf: np.ndarray, strike: float) -> np.ndarray:
    return (perf >= strike).astype(float)


def put(perf: np.ndarray, strike: float) -> np.ndarray:
    return np.maximum(strike - perf, 0.0)


def windowed_cev(level, sigma, beta) -> np.ndarray:
    """Local volatility of the design at the level S / F(t), written from the levels, not from the module.

    sigma (S / F)^(beta - 1) with the level held at half the forward below it and at double above it,
    kept within [LOCAL_VOL_FLOOR, LOCAL_VOL_CAP]. Arguments broadcast.
    """
    held = np.clip(np.asarray(level, dtype=float), HALF, DOUBLE)
    return np.clip(sigma * held ** (np.asarray(beta, dtype=float) - 1.0), LOCAL_VOL_FLOOR, LOCAL_VOL_CAP)


def engine_paths(sigma: float, beta: float, rate: float, div: float, n_obs: int, n_paths: int, steps_per_year: int, seed: int) -> np.ndarray:
    """Single-asset performances (n_paths, n_obs) of the numpy engine under the windowed CEV local volatility.

    `windowed_cev` is tabulated on `K_GRID`, which spans the window only. Beyond the grid a `LocalVolTable`
    keeps the edge value, which is the flat extrapolation the teacher uses. The forward is exp((r - q) t), spot 1.
    """
    row = windowed_cev(np.exp(K_GRID), sigma, beta)
    table = LocalVolTable(K_GRID, T_GRID, np.stack([row, row]))

    def fwd(t):
        return np.exp((rate - div) * np.asarray(t, dtype=float))

    return simulate_local_vol(table, fwd, 1.0, np.arange(1.0, n_obs + 1), n_paths, steps_per_year=steps_per_year, seed=seed)


def scheme_step_sums(x: np.ndarray, n_obs: int, n_paths: int, seed: int, steps_per_year: int, antithetic: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-Euler scheme in numpy on the normals the sampler draws: (variance, covariance, X).

    (n_points, n_paths) sums over the steps, sigma_a read at the start of the step: mean over the assets of sigma_a^2 dt,
    and rho times the mean over the pairs of sigma_a sigma_b dt. X (3, n_points, n_paths): ln(S / F) after n_obs years.
    """
    sigma, rho, beta = (v[:, None] for v in CEV.columns(x, "sigma", "rho", "beta"))
    n_points = x.shape[0]
    generator = gen(seed)
    dt = 1.0 / steps_per_year
    state = np.zeros((N_ASSETS, n_points, n_paths))
    variance, covariance = np.zeros((n_points, n_paths)), np.zeros((n_points, n_paths))
    for _ in range(n_obs * steps_per_year):
        z = torch.randn((N_ASSETS, n_points, n_paths // 2 if antithetic else n_paths), generator=generator, dtype=torch.float64).numpy()
        mean = z.mean(axis=0)
        e = np.sqrt(1.0 - rho) * (z - mean) + np.sqrt(1.0 + (N_ASSETS - 1) * rho) * mean  # unit variance, pairwise correlation rho
        if antithetic:
            e = np.concatenate([e, -e], axis=2)
        vol = windowed_cev(np.exp(state), sigma, beta)
        variance += (vol[0] ** 2 + vol[1] ** 2 + vol[2] ** 2) / 3.0 * dt
        covariance += rho * (vol[0] * vol[1] + vol[0] * vol[2] + vol[1] * vol[2]) / 3.0 * dt
        state += vol * math.sqrt(dt) * e - 0.5 * vol**2 * dt
    return variance, covariance, state


# Local volatility function


def test_local_vol_is_the_cev_form_inside_the_window_and_constant_outside():
    sigma, beta = 0.3, -0.5
    inside = np.array([HALF, 0.55, 0.7, 0.9, 1.0, 1.3, 1.7, 1.95, DOUBLE])
    below, above = np.array([1e-6, 0.1, 0.3, 0.49]), np.array([2.05, 3.0, 10.0, 1e6])
    assert cev.local_vol(0.0, sigma, -0.7) == sigma
    np.testing.assert_array_equal(cev.local_vol(np.linspace(-3.0, 3.0, 13), sigma, 1.0), np.full(13, sigma))

    v = cev.local_vol(np.log(inside), sigma, beta)
    np.testing.assert_allclose(v, sigma * inside ** (beta - 1.0), rtol=1e-12)
    assert np.all(np.diff(v) < 0.0)
    low, high = cev.local_vol(np.log(below), sigma, beta), cev.local_vol(np.log(above), sigma, beta)
    assert np.ptp(low) == 0.0 and np.ptp(high) == 0.0
    assert low[0] == pytest.approx(sigma * HALF ** (beta - 1.0), rel=1e-12) and high[0] == pytest.approx(sigma * DOUBLE ** (beta - 1.0), rel=1e-12)
    reverse = cev.local_vol(np.log(np.concatenate([below, inside, above])), sigma, 1.5)  # above 1 the volatility rises with the stock
    assert np.all(np.diff(reverse[below.size : below.size + inside.size]) > 0.0) and np.ptp(reverse[: below.size]) == 0.0 and np.ptp(reverse[-above.size :]) == 0.0

    # the guards: an elasticity far below the domain reaches them inside the window; the function stays the windowed form between them
    levels = np.concatenate([below, inside, above])
    for s, b in ((sigma, beta), (sigma, 1.5), CAP_POINT, FLOOR_POINT, (CEV.hi[CEV.column("sigma")], CEV.lo[CEV.column("beta")])):
        np.testing.assert_allclose(cev.local_vol(np.log(levels), s, b), windowed_cev(levels, s, b), rtol=1e-12)
    assert cev.local_vol(np.log(0.6), *CAP_POINT) < LOCAL_VOL_CAP == cev.local_vol(np.log(0.55), *CAP_POINT) == cev.local_vol(np.log(0.01), *CAP_POINT)
    assert cev.local_vol(np.log(1.8), *FLOOR_POINT) > LOCAL_VOL_FLOOR == cev.local_vol(np.log(1.95), *FLOOR_POINT) == cev.local_vol(np.log(100.0), *FLOOR_POINT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an overflowing exponential is clipped like any large value, with no warning
        assert cev.local_vol(-1.0, 0.3, -2000.0) == LOCAL_VOL_CAP and cev.local_vol(1.0, 0.3, -2000.0) == LOCAL_VOL_FLOOR

    # the torch function of the sampler, on a state shaped (assets, points, paths) with per-point columns
    k = np.log(levels)
    sig, bet = np.array([[CAP_POINT[0]], [FLOOR_POINT[0]], [0.30]]), np.array([[CAP_POINT[1]], [FLOOR_POINT[1]], [0.5]])
    expected = np.broadcast_to(cev.local_vol(k, sig, bet), (N_ASSETS, 3, k.size))
    assert expected.max() == LOCAL_VOL_CAP and expected.min() == LOCAL_VOL_FLOOR  # both guards and both sides of the window are in the comparison
    state = torch.as_tensor(np.broadcast_to(k, (N_ASSETS, 3, k.size)).copy())
    before = state.clone()
    twin = cev._local_vol(state, torch.as_tensor(sig), torch.as_tensor(bet) - 1.0)
    assert torch.equal(state, before)
    np.testing.assert_allclose(twin.numpy(), expected, rtol=1e-12)
    single = cev._local_vol(state.float(), torch.as_tensor(sig).float(), torch.as_tensor(bet).float() - 1.0)
    assert single.dtype == torch.float32
    np.testing.assert_allclose(single.numpy(), expected, rtol=1e-5)


def test_guards_do_not_bind_over_the_domain_nor_over_the_training_box():
    """Floor and cap are guards: for the parameters the network sees, the windowed form stays strictly between them at every level."""
    far = np.array([-50.0, 50.0])[:, None, None]  # k = ln(S / F) far beyond both edges: the two extreme values of the function
    for widen in (0.0, 0.05):  # the domain, then the training box (5 % of each range per side)
        lo, hi = (dict(zip(CEV.names, v)) for v in CEV.box(widen))
        extremes = cev.local_vol(far, np.array([lo["sigma"], hi["sigma"]])[:, None], np.array([lo["beta"], hi["beta"]]))
        assert LOCAL_VOL_FLOOR < extremes.min() and extremes.max() < LOCAL_VOL_CAP, widen
    lo, hi = (dict(zip(CEV.names, v)) for v in CEV.box(0.25))  # the box of the points outside the domain: there they do bind
    assert cev.local_vol(far[0, 0, 0], hi["sigma"], lo["beta"]) == LOCAL_VOL_CAP


def test_each_step_reads_the_local_volatility_at_the_state_it_starts_from():
    """Noise-free, one step a year: each annual log-increment is -sigma_n^2 / 2 + sigma_n e_n, sigma_n = local_vol(X_n).

    The normals e_n are read off a constant-volatility run on the same seed. The states X_n lie inside the
    window and beyond both of its edges.
    """
    sigma, rate, div, n_obs, n = 0.45, 0.02, 0.01, 8, 4_000
    flat = log_moneyness(asset_paths(rows(sigma=sigma, rate=rate, div=div, beta=1.0), n_obs, n, 81, steps_per_year=1)[:, 0], rate - div)  # (3, n, n_obs)
    e = (np.diff(flat, axis=-1, prepend=0.0) + 0.5 * sigma**2) / sigma
    assert abs(e.mean()) < 0.05 and abs(e.std() - 1.0) < 0.05
    for beta in (CEV.lo[CEV.column("beta")], 1.5):
        end = log_moneyness(asset_paths(rows(sigma=sigma, rate=rate, div=div, beta=beta), n_obs, n, 81, steps_per_year=1)[:, 0], rate - div)
        start = np.concatenate([np.zeros((N_ASSETS, n, 1)), end[:, :, :-1]], axis=2)
        vol = cev.local_vol(start, sigma, beta)
        np.testing.assert_allclose(end - start, -0.5 * vol**2 + vol * e, rtol=0.0, atol=1e-11)
        shares = [(start < math.log(HALF)).mean(), (np.abs(start) <= math.log(DOUBLE)).mean(), (start > math.log(DOUBLE)).mean()]
        assert min(shares) > 0.01, (beta, shares)


# beta = 1: the Black-Scholes law


@pytest.mark.parametrize("steps_per_year", [1, CEV_STEPS_PER_YEAR])
def test_beta_one_is_the_black_scholes_law_at_any_step_count(steps_per_year):
    sigma, rate, div, n_obs, n = 0.30, 0.03, 0.01, 4, 200_000
    perf = asset_paths(rows(sigma=sigma, rho=0.3, rate=rate, div=div, beta=1.0), n_obs, n, 11, steps_per_year=steps_per_year)[:, 0]
    t = np.arange(1.0, n_obs + 1)
    # noise-free: every step is log-normal with volatility sigma, so the logs of an antithetic pair sum to 2 (r - q) t - sigma^2 t
    logs = np.log(perf)
    pair_sum = logs[:, : n // 2] + logs[:, n // 2 :]
    # each log level carries the rounding of its steps, and the comparison bears on the largest error over all the pairs
    np.testing.assert_allclose(pair_sum, np.broadcast_to((2.0 * (rate - div) - sigma**2) * t, pair_sum.shape), rtol=0.0, atol=1e-11)
    for i in (0, n_obs - 1):
        f_t = np.exp((rate - div) * t[i])
        assert_close(asset_estimate(perf[:, :, i]), f_t)
        for strike in (0.6, 0.8, 1.0, 1.2):
            assert_close(asset_estimate(put(perf[:, :, i], strike)), black_put(f_t, strike, t[i], sigma))
            assert_close(asset_estimate(digital(perf[:, :, i], strike)), black_digital_call(f_t, strike, t[i], sigma))


def test_beta_one_worst_of_legs_match_the_published_black_scholes_sampler():
    x_bs = sobol_params(4, 5)
    ours = mc_legs(CEV, cev.bs_limit(x_bs), 50_000, 300)
    ref = legacy.mc_legs(x_bs, 400_000, 700)
    assert tuple(ours) == LEG_KEYS
    for leg in ("A", "K"):
        z = (ours[leg] - ref[leg]) / np.sqrt(ours[f"var_{leg}"] + ref[f"var_{leg}"])
        assert np.all(ours[f"var_{leg}"] > 0) and np.all(np.abs(z) <= N_SE), (leg, z)


def test_bs_limit_sets_beta_to_one_and_keeps_the_other_columns():
    x_bs = sobol_params(8, 1)
    x = cev.bs_limit(x_bs)
    assert x.shape == (8, CEV.dim) and np.all(x[:, CEV.column("beta")] == 1.0)
    for name in BS_FEATURES:
        assert np.array_equal(x[:, CEV.column(name)], x_bs[:, BS_FEATURES.index(name)])
    assert CEV.contains(x).all()  # beta = 1 is the upper edge of the domain
    assert cev.bs_limit(x_bs[0]).shape == (1, CEV.dim)
    too_quiet = x_bs.copy()
    too_quiet[0, BS_FEATURES.index("sigma")] = 0.5 * LOCAL_VOL_FLOOR  # the floor would bind: not the Black-Scholes law
    with pytest.raises(ValueError, match="no Black-Scholes limit"):
        cev.bs_limit(too_quiet)


# Martingale


def _forward_z_scores(x: np.ndarray, n_obs: int, n_paths: int, seed: int, **scheme) -> np.ndarray:
    """(mean - forward) / standard error of every asset's performance, shape (3, n_points, n_obs)."""
    perf = asset_paths(x, n_obs, n_paths, seed, **scheme)
    half = n_paths // 2
    pairs = 0.5 * (perf[:, :, :half] + perf[:, :, half:])
    se = pairs.std(axis=2, ddof=1) / np.sqrt(half)
    assert np.all(se > 0.0)
    rate, div = CEV.columns(x, "rate", "div")
    fwd = np.exp((rate - div)[:, None] * np.arange(1.0, n_obs + 1))
    return (pairs.mean(axis=2) - fwd) / se


def test_each_asset_is_a_martingale_on_the_forward():
    lo, hi = (dict(zip(CEV.names, v)) for v in CEV.box())
    wide_lo, wide_hi = (dict(zip(CEV.names, v)) for v in CEV.box(0.05))
    x = rows(
        sigma=[hi["sigma"], BASE["sigma"], lo["sigma"], wide_hi["sigma"], 0.30, CAP_POINT[0], FLOOR_POINT[0]],
        beta=[lo["beta"], BASE["beta"], lo["beta"], wide_lo["beta"], wide_hi["beta"], CAP_POINT[1], FLOOR_POINT[1]],  # the fifth one is above 1: reverse skew
        rho=[0.0, 0.5, 0.9, 0.3, 0.5, 0.2, 0.7],
        rate=[0.05, 0.02, -0.01, 0.0, 0.03, 0.01, 0.04],
        div=[0.0, 0.025, 0.05, 0.02, 0.0, 0.03, 0.0],
    )
    assert x[0, CEV.column("sigma")] == 0.45 and x[0, CEV.column("beta")] == -0.75  # highest volatility, steepest skew of the domain
    z = _forward_z_scores(x, 5, 50_000, 21)
    assert z.shape == (N_ASSETS, 7, 5) and np.all(np.abs(z) <= N_SE), np.abs(z).max(axis=(0, 2))


@pytest.mark.parametrize("steps_per_year", [1, 2])
def test_the_martingale_holds_step_by_step_not_only_for_small_steps(steps_per_year):
    # one or two steps a year: a drift correct only to first order in the step would show here
    x = rows(sigma=[0.30, 0.20], beta=[-1.0, 0.0], rate=[0.04, 0.0], div=[0.01, 0.03])
    z = _forward_z_scores(x, 2, 400_000, 31 + steps_per_year, steps_per_year=steps_per_year)
    assert np.all(np.abs(z) <= N_SE), z


# Reference engine


def test_single_asset_law_matches_the_numpy_engine_at_the_moderate_point():
    """Digitals P(S_t / S_0 >= K) and puts at barrier-like strikes, default step count against the engine.

    On the sampler's own time grid the two laws are identical, so only standard errors are allowed. Against the
    daily grid the gap is the discretisation bias of the default step count: standard errors plus the allowances.
    """
    sigma, beta, rate, div, n_obs = (BASE[k] for k in ("sigma", "beta", "rate", "div", "maturity"))
    ours = asset_paths(rows(rho=0.0), n_obs, 200_000, 41)[:, 0]  # three independent assets, (3, n, n_obs)
    same_grid = engine_paths(sigma, beta, rate, div, n_obs, 400_000, CEV_STEPS_PER_YEAR, 42)
    daily = engine_paths(sigma, beta, rate, div, n_obs, 300_000, ENGINE_STEPS, 43)
    for i in (0, 2, n_obs - 1):
        for strike in STRIKES:
            for payoff, allowance in ((digital, DIGITAL_ALLOWANCE), (put, PUT_ALLOWANCE)):
                est = asset_estimate(payoff(ours[:, :, i], strike))
                ref, ref_se = mc_estimate(payoff(same_grid[:, i], strike), antithetic=True)
                assert_close(est, ref, other_se=ref_se)
                ref, ref_se = mc_estimate(payoff(daily[:, i], strike), antithetic=True)
                assert_close(est, ref, allowance=allowance, other_se=ref_se)


@pytest.mark.parametrize(
    ("sigma", "beta", "share", "seed"),
    [(CEV.hi[CEV.column("sigma")], CEV.lo[CEV.column("beta")], cev.window_share, 50), (*CAP_POINT, cev.cap_share, 60)],
    ids=["window", "cap"],
)
def test_single_asset_law_matches_the_numpy_engine_where_the_window_or_the_cap_binds(sigma, beta, share, seed):
    """Two hard points: the corner of the domain with the highest volatility and the steepest skew, where paths
    spend time outside the window, and a point outside the domain where the cap sits inside the range of the barriers.

    Same time grid on both sides: standard errors only.
    """
    rate, div, n_obs = 0.0, 0.03, 4
    x = rows(sigma=sigma, beta=beta, rate=rate, div=div, rho=0.0)
    assert share(torch.as_tensor(x), n_obs, 20_000, gen(seed))[0].item() > MIN_SHARE  # the frozen or capped volatility matters at this point
    ours = asset_paths(x, n_obs, 200_000, seed + 1)[:, 0]
    same_grid = engine_paths(sigma, beta, rate, div, n_obs, 400_000, CEV_STEPS_PER_YEAR, seed + 2)
    for i in (0, n_obs - 1):
        for strike in STRIKES:
            for payoff in (digital, put):
                ref, ref_se = mc_estimate(payoff(same_grid[:, i], strike), antithetic=True)
                assert_close(asset_estimate(payoff(ours[:, :, i], strike)), ref, other_se=ref_se)


# Skew


def _implied_vols(beta: float, sigma: float, strikes: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One-year Black implied vols of the single-asset law at forward moneyness `strikes`, with standard errors.

    Zero rate and dividend yield (forward 1); out-of-the-money options: puts below the forward, calls from it up.
    """
    perf = asset_paths(rows(sigma=sigma, beta=beta, rate=0.0, div=0.0, rho=0.0), 1, 200_000, seed)[:, 0, :, 0]  # (3, n)
    iv, se = np.empty(strikes.size), np.empty(strikes.size)
    for j, strike in enumerate(strikes):
        is_call = strike >= 1.0
        price, price_se = asset_estimate(np.maximum(perf - strike, 0.0) if is_call else put(perf, strike))
        iv[j] = implied_vol(price, 1.0, strike, 1.0, 1.0, is_call)
        se[j] = price_se / black76_vega(1.0, strike, 1.0, iv[j])
    assert np.all(np.isfinite(iv)) and np.all(se > 0.0)
    return iv, se


def test_beta_below_one_gives_a_negative_skew_of_the_expected_size():
    sigma, strikes = 0.20, np.array([0.8, 1.0, 1.2])  # strikes well inside the window: the frozen volatility plays no part in the formula below
    low, mid, high = 0, 1, 2

    flat, flat_se = _implied_vols(1.0, sigma, strikes, 61)
    assert np.all(np.abs(flat - sigma) <= N_SE * flat_se), (flat - sigma) / flat_se

    skews = {}
    for beta, seed in ((0.0, 62), (-1.0, 63)):
        iv, se = _implied_vols(beta, sigma, strikes, seed)
        assert iv[low] - iv[mid] > N_SE * np.hypot(se[low], se[mid])
        assert iv[mid] - iv[high] > N_SE * np.hypot(se[mid], se[high])
        # size: short-maturity implied vol of a local volatility, k / int_0^k dx / sigma_loc(x) = sigma c k / (1 - exp(-c k)), c = beta - 1
        ck = (beta - 1.0) * np.log(strikes[[low, high]])
        expected = sigma * (ck[0] / -np.expm1(-ck[0]) - ck[1] / -np.expm1(-ck[1]))
        skews[beta], skew_se = iv[low] - iv[high], np.hypot(se[low], se[high])
        assert expected > 0.0 and abs(skews[beta] - expected) <= SKEW_TOLERANCE * expected + N_SE * skew_se, (beta, skews[beta], expected)
    assert skews[-1.0] > skews[0.0]

    reverse, reverse_se = _implied_vols(1.5, sigma, strikes, 64)  # above 1 the volatility rises with the stock
    assert reverse[high] - reverse[low] > N_SE * np.hypot(reverse_se[low], reverse_se[high])




def test_shares_count_the_path_steps_outside_the_window_and_at_the_cap_on_the_paths_of_the_sampler():
    sigmas, betas, rate, div, n, n_obs = np.array([CAP_POINT[0], 0.30]), np.array([CAP_POINT[1], 1.0]), 0.03, 0.01, 20_000, 4
    x = torch.as_tensor(rows(sigma=sigmas, beta=betas, rate=rate, div=div))
    window = cev.window_share(x, n_obs, n, gen(4), steps_per_year=1)
    cap = cev.cap_share(x, n_obs, n, gen(4), steps_per_year=1)
    for share in (window, cap):
        assert share.shape == (2,) and share.dtype == torch.float64 and share.device.type == "cpu"
    # One step a year: the state at the start of every step, X = ln(S / F), is known from the annual performances the
    # sampler draws from the same seed (X = 0 for the first step), so the path-steps can be counted outside it.
    perf = cev.sample_assets(x, n_obs, n, gen(4), steps_per_year=1).numpy()  # (3, 2, n, n_obs)
    start = np.concatenate([np.zeros((N_ASSETS, 2, n, 1)), log_moneyness(perf, rate - div)[..., :-1]], axis=3)
    outside = np.abs(start) > math.log(DOUBLE)
    capped = windowed_cev(np.exp(start), sigmas[:, None, None], betas[:, None, None]) >= LOCAL_VOL_CAP
    size = outside[:, 0].size
    assert size == N_ASSETS * n * n_obs
    for j in range(2):
        assert window[j].item() * size == pytest.approx(outside[:, j].sum(), abs=1.5)
        assert cap[j].item() * size == pytest.approx(capped[:, j].sum(), abs=1.5)
    below, above = (start[:, 0] < math.log(HALF)).mean(axis=(0, 1)), (start[:, 0] > math.log(DOUBLE)).mean(axis=(0, 1))
    assert below[0] == above[0] == 0.0 and 0.0 < below[1] < below[-1] < 1.0 and np.all(above[1:] > 0.0)
    assert capped[:, 0].sum() > (start[:, 0] < math.log(HALF)).sum() > 0  # this cap is reached before the lower edge: the two shares differ
    assert cap[1].item() == 0.0 < window[1].item()  # beta = 1: the volatility stays at sigma, the paths leave the window all the same

    for share in (cev.window_share, cev.cap_share):
        default = share(x, 2, 2_000, gen(4))
        assert 0.0 < default[0].item() < 1.0 and default.shape == (2,)
        assert share(x, 2, 2_001, gen(4), antithetic=False).shape == (2,)
    assert cev.cap_share(x, 2, 2_000, gen(4))[1].item() == 0.0
    corner = torch.as_tensor(rows(sigma=CEV.hi[CEV.column("sigma")], beta=CEV.lo[CEV.column("beta")]))
    assert cev.cap_share(corner, 5, 2_000, gen(5))[0].item() == 0.0 < cev.window_share(corner, 5, 2_000, gen(5))[0].item()


# Realised variance and covariance: the step sums


@pytest.mark.parametrize(("steps_per_year", "antithetic", "n_paths"), [(CEV_STEPS_PER_YEAR, True, 400), (5, False, 301)], ids=["default_steps_antithetic", "coarse_steps_independent"])
def test_realised_moments_are_the_step_sums_of_the_scheme_on_the_paths_of_the_sampler(steps_per_year, antithetic, n_paths):
    """Path by path against the scheme written out in this file, and on the paths `sample_assets` draws from the same generator state.

    Six points: the moderate point, the domain corner, a point where the cap binds, elasticity one,
    a reverse skew with negative correlation, one underlying.
    """
    n_obs, seed = 2, 91
    rate, div = np.array([0.02, 0.05, 0.0, -0.01, 0.03, 0.02]), np.array([0.025, 0.0, 0.03, 0.05, 0.0, 0.01])
    x = rows(sigma=[0.25, 0.45, CAP_POINT[0], 0.30, 0.30, 0.20], beta=[-0.5, -0.75, CAP_POINT[1], 1.0, 1.5, 0.4], rho=[0.5, 0.0, 0.3, 0.7, -0.3, 1.0], rate=rate, div=div)
    xt = torch.as_tensor(x)
    arguments = (xt, n_obs, n_paths)
    variance, covariance = cev.realised_moments(*arguments, gen(seed), antithetic, steps_per_year=steps_per_year)
    for part in (variance, covariance):
        assert part.shape == (6, n_paths) and part.dtype == torch.float64 and part.device.type == "cpu"
    expected_variance, expected_covariance, expected_state = scheme_step_sums(x, n_obs, n_paths, seed, steps_per_year, antithetic)
    np.testing.assert_allclose(variance.numpy(), expected_variance, rtol=1e-11)
    np.testing.assert_allclose(covariance.numpy(), expected_covariance, rtol=1e-9, atol=1e-15)  # the module takes the pairs from two sums: a difference
    assert expected_variance.min() > 0.0 and np.abs(expected_covariance[[0, 2, 3, 4, 5]]).min() > 0.0 and np.all(expected_covariance[4] < 0.0)

    generator = gen(seed)
    perf = cev.sample_assets(*arguments, generator, antithetic, steps_per_year=steps_per_year)
    final = np.log(perf[..., -1].numpy()) - ((rate - div) * n_obs)[:, None]
    np.testing.assert_allclose(final, expected_state, rtol=0.0, atol=1e-11)
    assert cev.cap_share(*arguments, gen(seed), steps_per_year, antithetic)[2].item() > 0.0

    # one recursion: asking for the sums leaves the performances and the random numbers as they are, bit for bit
    asked = gen(seed)
    again, _, sums = cev._paths(*arguments, asked, antithetic, steps_per_year, moments=True)
    assert torch.equal(again, perf) and torch.equal(sums[0], variance) and torch.equal(sums[1], covariance)
    assert torch.equal(torch.randn(4, generator=asked, dtype=torch.float64), torch.randn(4, generator=generator, dtype=torch.float64))
    assert cev._paths(*arguments, gen(seed), antithetic, steps_per_year)[2] is None
    # the sums of a point do not depend on the parameters of the other points of the batch (same shapes: same normals)
    bumped = cev.realised_moments(torch.as_tensor(rows(sigma=[0.25, 0.40, 0.30, 0.20, 0.35, 0.25], beta=[-0.5, 0.0, 1.0, -0.2, 0.5, 1.0], rho=[0.5, 0.9, 0.1, 0.4, 0.2, 0.6], rate=rate, div=div)), n_obs, n_paths, gen(seed), antithetic, steps_per_year=steps_per_year)
    assert torch.equal(bumped[0][0], variance[0]) and torch.equal(bumped[1][0], covariance[0]) and not torch.equal(bumped[0][1], variance[1])
    # the carry plays no part: the volatility reads the level relative to the forward
    sigma, beta, rho = CEV.columns(x, "sigma", "beta", "rho")
    carried = cev.realised_moments(torch.as_tensor(rows(sigma=sigma, beta=beta, rho=rho, rate=0.0, div=0.0)), n_obs, n_paths, gen(seed), antithetic, steps_per_year=steps_per_year)
    assert torch.equal(carried[0], variance) and torch.equal(carried[1], covariance)


def test_realised_moments_have_closed_forms_at_the_elasticity_one_and_at_the_ends_of_the_correlation_range():
    sigma, n_obs, n = 0.3, 4, 500
    betas, rhos = [1.0, 1.0, 1.0, -0.75, -0.75, -0.75, -0.75], np.array([0.6, -0.3, 0.0, 1.0, 0.0, 0.6, -0.3])
    variance, covariance = (part.numpy() for part in cev.realised_moments(torch.as_tensor(rows(sigma=sigma, beta=betas, rho=rhos)), n_obs, n, gen(9)))
    # elasticity one: the volatility is sigma at every step of every path: totals over the n_obs years, not per year
    np.testing.assert_allclose(variance[:3], sigma**2 * n_obs, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(covariance[:3], np.broadcast_to(rhos[:3, None] * sigma**2 * n_obs, (3, n)), rtol=1e-12, atol=0.0)
    # independent Brownian motions: no covariance at all, whatever the volatilities
    assert np.all(covariance[2] == 0.0) and np.all(covariance[4] == 0.0)
    # one underlying: the three volatilities never differ, the covariance is the variance though it moves from path to path
    np.testing.assert_allclose(covariance[3], variance[3], rtol=1e-12, atol=0.0)
    assert variance[3].max() > 2.0 * variance[3].min() > 0.0
    # in between the covariance is closer to zero than rho times the variance, path by path, and by much on average
    assert np.all(covariance[5] <= rhos[5] * variance[5] * (1.0 + 1e-12)) and np.all(covariance[5] > 0.0)
    assert np.all(covariance[6] >= rhos[6] * variance[6] * (1.0 + 1e-12)) and np.all(covariance[6] < 0.0)
    assert 0.5 < covariance[5].mean() / (rhos[5] * variance[5].mean()) < 0.95 and 0.5 < covariance[6].mean() / (rhos[6] * variance[6].mean()) < 0.95
    assert variance[5].mean() > 1.5 * sigma**2 * n_obs  # the skewed volatility carries more variance than sigma^2: the level of the forward is not the average

    # twice the years, about twice the totals; and the sums of the first years do not depend on the years that follow
    longer = cev.realised_moments(torch.as_tensor(rows(sigma=sigma, beta=betas, rho=rhos)), 2 * n_obs, n, gen(9))[0].numpy()
    np.testing.assert_allclose(longer[:3], 2.0 * variance[:3], rtol=1e-12, atol=0.0)
    assert np.all(longer[3:] > variance[3:])


def test_mean_realised_variance_is_the_log_contract_variance_of_the_scheme():
    """E[sum of sigma^2 dt] = -2 E[ln(S_T / F_T)], with no discretisation term: each step is log-normal given its starting volatility.

    The realised variance plus twice ln(S_T / F_T) is the sum of the Gaussian shocks, of mean zero, so its
    average over paths is noise. Checked at the moderate point and at the domain corner.
    """
    n_obs, n, carry = 3, 20_000, BASE["rate"] - BASE["div"]
    x = rows(sigma=[BASE["sigma"], CEV.hi[CEV.column("sigma")]], beta=[BASE["beta"], CEV.lo[CEV.column("beta")]], rho=[0.5, 0.2])
    variance = cev.realised_moments(torch.as_tensor(x), n_obs, n, gen(77))[0].numpy()
    final = log_moneyness(asset_paths(x, n_obs, n, 77), carry)[..., -1]
    for j in range(2):
        log_contract = -2.0 * final[:, j].mean(axis=0)
        mean, se = mc_estimate(variance[j] - log_contract, antithetic=True)
        assert se > 0.0 and abs(mean) <= N_SE * se, (j, mean, se)
        realised, realised_se = mc_estimate(variance[j], antithetic=True)
        assert se < 0.02 * realised and realised_se < 0.02 * realised
        assert realised / n_obs > 1.3 * x[j, CEV.column("sigma")] ** 2


# Dependence


def test_unit_correlation_gives_three_identical_assets():
    x = torch.as_tensor(rows(rho=[1.0, 0.5], beta=-1.0))
    perf = cev.sample_assets(x, 3, 2_000, gen(7))
    assert torch.equal(perf[0, 0], perf[1, 0]) and torch.equal(perf[1, 0], perf[2, 0])
    assert not torch.equal(perf[0, 1], perf[1, 1])
    worst = cev.sample_worst_of(x, 3, 2_000, gen(7))
    assert worst.shape == (2, 2_000, 3) and torch.equal(worst, perf.amin(dim=0))
    assert torch.equal(worst[0], perf[0, 0])


@pytest.mark.parametrize("rho", [0.0, 0.6, -0.2])
def test_annual_log_returns_are_correlated_at_rho_when_beta_is_one(rho):
    sigma, n_obs, n = 0.3, 3, 200_000
    # four steps a year: at beta = 1 every step is Gaussian, so the law of the annual log-returns is that of any step count
    perf = asset_paths(rows(sigma=sigma, rho=rho, beta=1.0), n_obs, n, 71, steps_per_year=4)[:, 0]  # (3, n, n_obs)
    inc = np.diff(np.log(perf), axis=-1, prepend=0.0)
    n_eff = n // 2  # antithetic pairs carry the same products
    tol = N_SE * (1.0 - rho**2) / np.sqrt(n_eff)  # asymptotic standard error of a correlation
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for i in range(n_obs):
            assert abs(np.corrcoef(inc[a, :, i], inc[b, :, i])[0, 1] - rho) <= tol
        assert abs(np.corrcoef(inc[a, :, 0], inc[b, :, 2])[0, 1]) <= N_SE / np.sqrt(n_eff)
    sd = inc.std(axis=1, ddof=1)
    assert np.all(np.abs(sd - sigma) <= N_SE * sigma / np.sqrt(2 * n_eff))


# Layout, random numbers, dtypes


def test_antithetic_halves_mirror_the_normals_and_carry_their_own_volatility():
    sigma, rate, div, n = 0.3, 0.02, 0.01, 4_000
    x = rows(sigma=sigma, rate=rate, div=div, beta=-1.0)
    # one step a year: on the first step every path reads the volatility at the forward, so the logs of a pair sum exactly
    logs = np.log(asset_paths(x, 2, n, 3, steps_per_year=1)[:, 0])  # (3, n, 2)
    pair_sum = logs[:, : n // 2] + logs[:, n // 2 :]
    np.testing.assert_allclose(pair_sum[:, :, 0], 2.0 * (rate - div) - sigma**2, rtol=0.0, atol=1e-12)
    # on the second step the two halves start from different levels, each with its own volatility: no such identity
    assert np.abs(pair_sum[:, :, 1] - 2.0 * (2.0 * (rate - div) - sigma**2)).max() > 1e-3

    xt = torch.as_tensor(x)
    with pytest.raises(ValueError, match="even number of paths"):
        cev.sample_assets(xt, 2, 33, gen(0))
    assert cev.sample_assets(xt, 2, 33, gen(0), antithetic=False).shape == (N_ASSETS, 1, 33, 2)
    assert cev.sample_worst_of(xt, 2, 33, gen(0), antithetic=False).shape == (1, 33, 2)
    with pytest.raises(ValueError, match="even number of paths"):
        cev.realised_moments(xt, 2, 33, gen(0))
    assert all(part.shape == (1, 33) for part in cev.realised_moments(xt, 2, 33, gen(0), antithetic=False))


def test_fixed_seed_and_shapes_give_common_random_numbers():
    x = torch.as_tensor(rows(sigma=[0.2, 0.4], beta=[-1.0, 0.5]))
    a = cev.sample_assets(x, 3, 64, gen(5))
    assert a.shape == (N_ASSETS, 2, 64, 3) and a.dtype == torch.float64
    assert torch.equal(a, cev.sample_assets(x, 3, 64, gen(5)))
    assert not torch.equal(a, cev.sample_assets(x, 3, 64, gen(6)))
    assert not torch.equal(a, cev.sample_assets(x, 3, 64, gen(5), steps_per_year=12))
    assert torch.equal(a, cev.sample_assets(x, 3, 64, gen(5), steps_per_year=CEV_STEPS_PER_YEAR))

    # the normals do not depend on the parameters: at beta = 1 two volatilities give the same Brownian paths
    rate, div, t = BASE["rate"], BASE["div"], np.arange(1.0, 4.0)
    w = []
    for sigma in (0.2, 0.35):
        logs = np.log(asset_paths(rows(sigma=sigma, beta=1.0), 3, 64, 5))
        w.append((logs - (rate - div - 0.5 * sigma**2) * t) / sigma)
    np.testing.assert_allclose(w[0], w[1], rtol=0.0, atol=1e-11)
    # ... and a point's paths do not depend on the other points of the batch: bumping one leaves the other untouched, either way
    second = cev.sample_assets(torch.as_tensor(rows(sigma=[0.2, 0.4], beta=[-1.0, 0.4])), 3, 64, gen(5))
    assert torch.equal(second[:, 0], a[:, 0]) and not torch.equal(second[:, 1], a[:, 1])
    first = cev.sample_assets(torch.as_tensor(rows(sigma=[0.25, 0.4], beta=[-1.0, 0.5])), 3, 64, gen(5))
    assert torch.equal(first[:, 1], a[:, 1]) and not torch.equal(first[:, 0], a[:, 0])


def test_scheme_settings_and_input_validation():
    x = rows(sigma=[0.2, 0.4])
    coarse = CEV.with_scheme(steps_per_year=4)
    assert dict(coarse.scheme) == {"kind": "log_euler", "steps_per_year": 4} and dict(CEV.scheme)["steps_per_year"] == CEV_STEPS_PER_YEAR
    xt = torch.as_tensor(x)
    assert torch.equal(coarse.sampler(xt, 2, 16, gen(1)), cev.sample_worst_of(xt, 2, 16, gen(1), steps_per_year=4))
    assert not torch.equal(coarse.sampler(xt, 2, 16, gen(1)), CEV.sampler(xt, 2, 16, gen(1)))
    legs = mc_legs(coarse, x, 64, 1)
    assert np.all(np.isfinite(legs["A"])) and np.all(legs["K"] >= 0)

    for sampler in (cev.sample_assets, cev.sample_worst_of, cev.realised_moments):  # the step sums take the arguments of the sampler
        with pytest.raises(TypeError):
            sampler(xt, 2, 16, gen(1), kind="log_euler")
        with pytest.raises(TypeError):
            sampler(xt, 2, 16, gen(1), True, 4)
        with pytest.raises(TypeError):
            sampler(xt, 2, 16, gen(1), steps_per_year=2.5)
        with pytest.raises(ValueError, match="at least 1"):
            sampler(xt, 2, 16, gen(1), steps_per_year=0)
        with pytest.raises(ValueError, match="rows must be"):
            sampler(xt[:, :6], 2, 16, gen(1))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_sampler_keeps_the_dtype_of_the_rows_on_the_cpu(dtype):
    x = design(CEV, 4, 3)
    xt = torch.as_tensor(x, dtype=dtype)
    perf = cev.sample_assets(xt, 2, 64, gen(0))
    assert perf.dtype == dtype and perf.shape == (N_ASSETS, 4, 64, 2) and bool(torch.isfinite(perf).all()) and bool((perf > 0).all())
    assert cev.sample_worst_of(xt, 2, 64, gen(0)).dtype == dtype
    variance, covariance = cev.realised_moments(xt, 2, 64, gen(0))
    assert variance.dtype == covariance.dtype == dtype and variance.shape == covariance.shape == (4, 64) and bool((variance > 0).all()) and bool(torch.isfinite(covariance).all())
    y, var = training_labels(CEV, x, 64, 1, dtype=dtype)
    assert y.shape == var.shape == (4, 2) and np.all(np.isfinite(y)) and np.all(var >= 0)


def test_single_precision_legs_follow_the_law_of_the_double_precision_ones():
    x = design(CEV, 4, 3)
    single = mc_legs(CEV, x, 20_000, 5, dtype=torch.float32)
    double = mc_legs(CEV, x, 20_000, 9_000)
    for leg in ("A", "K"):
        assert np.all(single[f"var_{leg}"] > 0)
        assert np.all(np.abs(single[leg] - double[leg]) <= N_SE * np.sqrt(single[f"var_{leg}"] + double[f"var_{leg}"])), leg


@needs_mps
def test_sampler_runs_in_float32_on_mps():
    x = design(CEV, 4, 3)
    xt = torch.as_tensor(x, dtype=torch.float32, device="mps")
    perf = cev.sample_assets(xt, 2, 64, gen(0, "mps"))
    assert perf.device.type == "mps" and perf.dtype == torch.float32 and perf.shape == (N_ASSETS, 4, 64, 2)
    assert bool(torch.isfinite(perf).all()) and torch.equal(cev.sample_worst_of(xt, 2, 64, gen(0, "mps")), perf.amin(dim=0))
    for share in (cev.cap_share(xt, 2, 64, gen(0, "mps")), cev.window_share(xt, 2, 64, gen(0, "mps"))):
        assert share.device.type == "cpu" and share.dtype == torch.float64 and share.shape == (4,) and bool(((share >= 0) & (share <= 1)).all())
    variance, covariance = cev.realised_moments(xt, 2, 64, gen(0, "mps"))  # the step sums stay on the device, in the dtype of the rows
    for part in (variance, covariance):
        assert part.device.type == "mps" and part.dtype == torch.float32 and part.shape == (4, 64) and bool(torch.isfinite(part).all())
    rho = xt[:, CEV.column("rho")][:, None]
    assert bool((variance > 0).all()) and bool((covariance <= rho * variance * (1.0 + 1e-5)).all())
    _, counts, sums = cev._paths(xt, 2, 64, gen(0, "mps"), True, CEV_STEPS_PER_YEAR, moments=True)
    assert torch.equal(_, perf) and torch.equal(sums[0], variance) and torch.equal(sums[1], covariance)

    # the local volatility on the device against the CPU, same float32 inputs: inside the window, beyond both edges, at both guards
    levels = np.array([1e-3, 0.3, HALF, 0.55, 0.8, 1.0, 1.5, 1.95, DOUBLE, 5.0])
    sig, bet = (np.array(v, dtype=np.float32)[:, None] for v in zip(CAP_POINT, FLOOR_POINT, (0.30, 0.5)))
    state = np.broadcast_to(np.log(levels).astype(np.float32), (N_ASSETS, 3, levels.size)).copy()
    vol = {device: cev._local_vol(torch.as_tensor(state, device=device), torch.as_tensor(sig, device=device), torch.as_tensor(bet, device=device) - 1.0).cpu().numpy() for device in ("cpu", "mps")}
    assert vol["mps"].dtype == np.float32 and vol["mps"].max() == np.float32(LOCAL_VOL_CAP) and vol["mps"].min() == np.float32(LOCAL_VOL_FLOOR)
    np.testing.assert_allclose(vol["mps"], vol["cpu"], rtol=1e-5)
    np.testing.assert_allclose(vol["mps"], np.broadcast_to(windowed_cev(levels, sig, bet), vol["mps"].shape), rtol=1e-5)

    got = mc_legs(CEV, x, 20_000, 5, device="mps", dtype=torch.float32)
    cpu = mc_legs(CEV, x, 20_000, 5)
    for leg in ("A", "K"):
        assert np.all(got[f"var_{leg}"] > 0)
        assert np.all(np.abs(got[leg] - cpu[leg]) <= N_SE * np.sqrt(got[f"var_{leg}"] + cpu[f"var_{leg}"])), leg
    y, var = training_labels(CEV, x, 64, 1, device="mps")
    assert y.shape == var.shape == (4, 2) and np.all(np.isfinite(y)) and np.all(var >= 0)


# Teacher


def _long_numbers(text: str) -> list[str]:
    """Numbers of four digits or more in a sentence (the rule of `long_numbers`)."""
    return [token for token in re.findall(r"\d[\d,.]*\d|\d", text) if len(re.sub(r"\D", "", token).lstrip("0")) >= 4]


def test_teacher_features_domain_and_hard_limits_follow_the_design():
    assert CEV is cev.TEACHER and CEV.name == "cev" and CEV.label
    assert CEV.names == ("sigma", "rho", "rate", "div", "barrier", "beta", "maturity")
    assert CEV.box_dict() == {"sigma": [0.10, 0.45], "rho": [0.0, 1.0], "rate": [-0.01, 0.05], "div": [0.0, 0.05], "barrier": [0.40, 0.80], "beta": [-0.75, 1.0], "maturity": [2, 8]}
    assert (cev.SIGMA_RANGE, cev.BETA_RANGE, cev.BS_BETA) == ((0.10, 0.45), (-0.75, 1.0), 1.0)
    d = CEV.as_dict()
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    unlimited = {name: [None, None] for name in ("rate", "div", "barrier", "beta", "maturity")}
    assert d["hard_limits"] == {"sigma": [LOCAL_VOL_FLOOR, LOCAL_VOL_CAP], "rho": list(CORRELATION_LIMITS), **unlimited}
    assert d["transforms"] == {**{name: "identity" for name in CEV.names}, "rho": "sqrt_one_minus"} and d["integer_features"] == ["maturity"]
    assert dict(CEV.scheme) == {"kind": "log_euler", "steps_per_year": CEV_STEPS_PER_YEAR} and CEV_STEPS_PER_YEAR == 48
    assert (LOCAL_VOL_FLOOR, LOCAL_VOL_CAP) == (0.02, 2.0)
    assert LOG_MONEYNESS_WINDOW == math.log(DOUBLE) == -math.log(HALF)
    assert CEV.sampler is cev.sample_worst_of and CEV.bs_limit is cev.bs_limit
    assert len(CEV.assumptions) == 6 and all(isinstance(a, str) and a for a in CEV.assumptions)
    assert not any(_long_numbers(a) for a in CEV.assumptions)
    text = " ".join(CEV.assumptions)
    assert "between 50% and 200% of the forward" in text and "[2%, 200%]" in text and f"{CEV_STEPS_PER_YEAR} steps per year" in text
    # what rho is, said once: the correlation of the Brownian motions, not the realised correlation, which the anchors solve it for
    about_rho = [a for a in CEV.assumptions if "rho" in a]
    assert about_rho == [CEV.assumptions[3]]
    assert all(words in about_rho[0] for words in ("correlation of their Brownian motions", "instantaneous correlation of the returns", "realised correlation over the life of a note", "lower than a positive rho below one when beta differs from 1", "solve rho"))
    assert "annual log-returns" not in text

    # training box: 5 % of each range per side, no limit reached; much wider, the floor of the local volatility stops sigma
    lo, hi = (dict(zip(CEV.names, v)) for v in CEV.box(0.05))
    assert (lo["sigma"], hi["sigma"]) == pytest.approx((0.0825, 0.4675)) and (lo["beta"], hi["beta"]) == pytest.approx((-0.8375, 1.0875))
    assert (lo["rho"], hi["rho"]) == pytest.approx((-0.05, 1.0))
    assert dict(zip(CEV.names, CEV.box(0.25)[0]))["sigma"] == LOCAL_VOL_FLOOR


def test_design_training_labels_and_the_generic_machinery_run_on_the_teacher():
    x = design(CEV, 64, 1, widen=0.05)
    assert x.shape == (64, CEV.dim) and CEV.contains(x, widen=0.05).all() and not CEV.contains(x).all()
    assert set(np.unique(x[:, -1])) <= set(range(2, 9)) and len(np.unique(x[:, -1])) > 1
    y, var = training_labels(CEV, x, 16, 0)
    assert y.shape == var.shape == (64, 2) and np.all(np.isfinite(y)) and np.all(var >= 0)
    rate, maturity = CEV.columns(x, "rate", "maturity")
    assert np.all((y[:, 0] > 0) & (y[:, 0] <= np.exp(np.maximum(-rate, 0.0) * maturity) + 1e-6))  # redemption leg: at most par, discounted (the rate can be negative)
    assert np.all(y[:, 1] >= 0) and y[:, 1].max() > 0.5
    again, _ = training_labels(CEV, x, 16, 0)
    assert np.array_equal(y, again)
    assert not np.array_equal(y, training_labels(CEV, x, 16, 1)[0])

    # the rest of the generic machinery: the network sees the seven columns, the diagnostics share the paths of the legs
    torch.manual_seed(0)
    model = TeacherMLP(CEV, y.mean(axis=0), y.std(axis=0), Architecture(width=8, depth=1))
    assert model.feature_names == CEV.names and model.scheme == dict(CEV.scheme)
    with torch.no_grad():
        z = model.normalise(torch.as_tensor(np.stack([CEV.lo, CEV.hi]), dtype=torch.float32)).numpy()
        out = model(torch.as_tensor(x, dtype=torch.float32))
    assert np.abs(z).max() == pytest.approx(1.0, abs=1e-6) and out.shape == (64, 2) and bool(torch.isfinite(out).all())
    points = rows(sigma=[0.25, 0.45], beta=[-0.5, -0.75], maturity=[5, 3])
    d = path_diagnostics(CEV, points, 4_000, 3, cdf_levels=[0.4, 0.6, 0.8])
    legs = mc_legs(CEV, points, 4_000, 3)
    assert all(np.array_equal(d[key], legs[key]) for key in LEG_KEYS)
    assert [p.size for p in d["end_probability"]] == [5, 3] and all(abs(p.sum() - 1.0) < 1e-12 for p in d["end_probability"])
    assert np.all((d["knock_in_probability"] > 0) & (d["knock_in_probability"] < 1)) and np.all(np.diff(d["cdf"], axis=1) >= 0)
    assert d["knock_in_probability"][1] > d["knock_in_probability"][0]
